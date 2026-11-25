from __future__ import annotations

import json

from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf, logger


@ModelBase.register("T5Gemma2ForConditionalGeneration")
@ModelBase.example("google/t5gemma-2-270m-270m")
class T5Gemma2Model(TextModel):
    model_arch = gguf.MODEL_ARCH.T5GEMMA2

    def __init__(self, dir_model: Path, *args, **kwargs):
        hparams: dict[str, Any] | None = kwargs.pop("hparams", None)
        if hparams is None:
            with open(dir_model / "config.json", "r", encoding="utf-8") as f:
                hparams = json.load(f)
        assert hparams is not None
        self.hparams_enc: dict[str, Any] = hparams["encoder"]["text_config"]
        self.hparams_dec: dict[str, Any] = hparams["decoder"]
        # block_count is the encoder layer count, the decoder count is stored separately
        hparams = {**hparams, "num_hidden_layers": self.hparams_enc["num_hidden_layers"]}
        super().__init__(dir_model, *args, hparams=hparams, **kwargs)

        enc, dec = self.hparams_enc, self.hparams_dec
        # the runtime shares these between the encoder and the decoder
        for key in ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                    "rms_norm_eps", "sliding_window", "query_pre_attn_scalar", "hidden_activation", "rope_parameters"):
            if enc.get(key) != dec.get(key):
                raise ValueError(f"encoder and decoder differ in {key!r}: {enc.get(key)!r} vs {dec.get(key)!r}")
        for key in ("attn_logit_softcapping", "final_logit_softcapping"):
            if enc.get(key) is not None or dec.get(key) is not None:
                raise ValueError(f"{key} is not supported")
        if enc.get("hidden_activation") != "gelu_pytorch_tanh":
            raise ValueError(f"unsupported activation {enc.get('hidden_activation')!r}")
        if dec["num_hidden_layers"] > enc["num_hidden_layers"]:
            raise ValueError("the decoder has more layers than the encoder")

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, _ = item
        # eoi_embedding is used for image tokens only; the decoder embeddings and the LM head are tied to the encoder embeddings
        if name in ("model.encoder.embed_tokens.eoi_embedding", "model.decoder.embed_tokens.weight", "lm_head.weight"):
            return None
        return super().filter_tensors(item)

    def set_vocab(self):
        # tokenizer.json with a SentencePiece-style BPE, the same format as Gemma 4
        vocab = gguf.LlamaHfVocab(self.dir_model)
        tokens: list[bytes] = []
        scores: list[float] = []
        toktypes: list[int] = []
        for text, score, toktype in vocab.all_tokens():
            tokens.append(text)
            scores.append(score)
            toktypes.append(toktype)

        vocab_size = self.hparams_enc["vocab_size"]
        if len(tokens) != vocab_size:
            raise ValueError(f"tokenizer has {len(tokens)} tokens, the model {vocab_size}")

        # tokenizer.json marks more special tokens (e.g. <start_of_turn>, the language tags) than the special tokens map
        with open(self.dir_model / "tokenizer.json", "r", encoding="utf-8") as f:
            tokenizer_json = json.load(f)
        for added in tokenizer_json.get("added_tokens", []):
            if added.get("special") and added["id"] < len(toktypes):
                toktypes[added["id"]] = gguf.TokenType.CONTROL
        unk_token = tokenizer_json.get("model", {}).get("unk_token")
        for added in tokenizer_json.get("added_tokens", []):
            if added["content"] == unk_token:
                toktypes[added["id"]] = gguf.TokenType.UNKNOWN

        self.gguf_writer.add_tokenizer_model("gemma4")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(self.dir_model, load_merges=True)
        # the encoder input starts with BOS and has no EOS added by the tokenizer
        special_vocab.add_special_token["bos"] = True
        special_vocab.add_special_token["eos"] = False
        special_vocab.add_to_gguf(self.gguf_writer)
        self.gguf_writer.add_add_space_prefix(False)

    @staticmethod
    def _swa_pattern(hparams: dict[str, Any]) -> list[bool]:
        n_layer = hparams["num_hidden_layers"]
        if (layer_types := hparams.get("layer_types")) is not None:
            return [t == "sliding_attention" for t in layer_types[:n_layer]]
        # Gemma 3 default: every n-th layer is full attention
        n = hparams.get("_sliding_window_pattern", hparams.get("sliding_window_pattern", 6))
        return [(il + 1) % n != 0 for il in range(n_layer)]

    def set_gguf_parameters(self):
        enc, dec = self.hparams_enc, self.hparams_dec
        head_dim = enc["head_dim"]

        self.gguf_writer.add_context_length(enc["max_position_embeddings"])
        self.gguf_writer.add_embedding_length(enc["hidden_size"])
        self.gguf_writer.add_feed_forward_length(enc["intermediate_size"])
        self.gguf_writer.add_block_count(enc["num_hidden_layers"])
        self.gguf_writer.add_decoder_block_count(dec["num_hidden_layers"])
        self.gguf_writer.add_head_count(enc["num_attention_heads"])
        self.gguf_writer.add_head_count_kv(enc["num_key_value_heads"])
        self.gguf_writer.add_key_length(head_dim)
        self.gguf_writer.add_value_length(head_dim)
        self.gguf_writer.add_layer_norm_rms_eps(enc["rms_norm_eps"])
        self.gguf_writer.add_decoder_start_token_id(self.hparams["decoder_start_token_id"])

        if (scalar := enc.get("query_pre_attn_scalar")) is not None and scalar != head_dim:
            self.gguf_writer.add_attention_scale(scalar ** -0.5)

        rope = enc.get("rope_parameters") or {}
        rope_full = rope.get("full_attention", {"rope_type": "default", "rope_theta": enc.get("rope_theta", 1000000.0)})
        rope_swa = rope.get("sliding_attention", {"rope_type": "default", "rope_theta": enc.get("rope_local_base_freq", 10000.0)})
        self.gguf_writer.add_rope_freq_base(rope_full["rope_theta"])
        if rope_full.get("rope_type", "default") == "linear":
            self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.LINEAR)
            self.gguf_writer.add_rope_scaling_factor(rope_full["factor"])
        elif rope_full.get("rope_type", "default") == "default":
            self.gguf_writer.add_rope_scaling_type(gguf.RopeScalingType.NONE)
        else:
            raise ValueError(f"unsupported RoPE type {rope_full.get('rope_type')!r} for full attention")
        if rope_swa.get("rope_type", "default") != "default":
            raise ValueError(f"unsupported RoPE type {rope_swa.get('rope_type')!r} for sliding attention")
        self.gguf_writer.add_rope_freq_base_swa(rope_swa["rope_theta"])

        self.gguf_writer.add_sliding_window(enc["sliding_window"])
        self.gguf_writer.add_sliding_window_pattern(self._swa_pattern(enc))
        self.gguf_writer.add_decoder_sliding_window_pattern(self._swa_pattern(dec))

        self.gguf_writer.add_file_type(self.ftype)
        logger.info(f"gguf: {enc['num_hidden_layers']} encoder and {dec['num_hidden_layers']} decoder layers")

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # Gemma RMS norms scale by (1 + w), stored here as one tensor (in F32 to keep the BF16 weights exact)
        if name.endswith("norm.weight"):
            data_torch = data_torch.to(torch.float32) + 1.0

        yield from super().modify_tensors(data_torch, name, bid)
