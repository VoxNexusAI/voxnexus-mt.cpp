#!/usr/bin/env python3
# Writes a tiny T5Gemma 2 checkpoint with random weights and a small tokenizer in the Hugging Face layout,
# for testing convert_hf_to_gguf.py and the voxnexus-mt library without a real model.
#
# usage: make-tiny-model.py OUT_DIR [--seed N]

from __future__ import annotations

import argparse
import json
import string
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors

SPECIALS = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"]
LANGUAGES = ["eng_Latn", "zho_Hans", "deu_Latn"]

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, FF = 64, 2, 1, 32, 128
ENC_LAYERS, DEC_LAYERS = 2, 2


def make_tokenizer(out: Path) -> int:
    vocab: dict[str, int] = {}
    for t in SPECIALS:
        vocab[t] = len(vocab)
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = len(vocab)
    for c in "\u2581" + string.ascii_letters + string.digits + ".,?!'-":
        vocab.setdefault(c, len(vocab))
    merges = [("\u2581", "t"), ("h", "e"), ("\u2581t", "he"), ("\u2581", "a")]
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>", byte_fallback=True, fuse_unk=True))
    tok.normalizer = normalizers.Replace(" ", "\u2581")
    tok.pre_tokenizer = pre_tokenizers.Split(" ", behavior="merged_with_previous")
    tok.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse()])
    tags = [f"<{kind}={lang}>" for kind in ("src", "tgt") for lang in LANGUAGES]
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIALS + tags])
    tok.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", vocab["<bos>"])])
    tok.save(str(out / "tokenizer.json"))

    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>", "eos_token": "<eos>", "unk_token": "<unk>", "pad_token": "<pad>", "mask_token": "<mask>",
        "additional_special_tokens": tags,
        "add_bos_token": True, "add_eos_token": False, "clean_up_tokenization_spaces": False,
    }
    (out / "tokenizer_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return tok.get_vocab_size(with_added_tokens=True)


def text_config(n_layer: int, layer_types: list[str], vocab_size: int, model_type: str) -> dict:
    return {
        "model_type": model_type, "hidden_size": HIDDEN, "intermediate_size": FF, "num_hidden_layers": n_layer,
        "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "query_pre_attn_scalar": HEAD_DIM,
        "hidden_activation": "gelu_pytorch_tanh", "rms_norm_eps": 1e-6, "max_position_embeddings": 1024,
        "sliding_window": 16, "layer_types": layer_types, "vocab_size": vocab_size,
        "attn_logit_softcapping": None, "final_logit_softcapping": None, "tie_word_embeddings": True,
        "rope_parameters": {
            "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1000000},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000},
        },
        "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    n_vocab = make_tokenizer(out)
    enc = text_config(ENC_LAYERS, ["sliding_attention", "full_attention"], n_vocab, "t5gemma2_text")
    dec = text_config(DEC_LAYERS, ["sliding_attention", "full_attention"], n_vocab, "t5gemma2_decoder")
    config = {
        "architectures": ["T5Gemma2ForConditionalGeneration"], "model_type": "t5gemma2", "is_encoder_decoder": True,
        "encoder": {"model_type": "t5gemma2_encoder", "text_config": enc}, "decoder": dec,
        "decoder_start_token_id": 2, "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0,
        "tie_word_embeddings": True, "vocab_size": n_vocab, "dtype": "float32",
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    rng = np.random.default_rng(args.seed)

    def mat(rows: int, cols: int) -> np.ndarray:
        return (rng.standard_normal((rows, cols)) * 0.1).astype(np.float32)

    def vec(n: int) -> np.ndarray:
        return (rng.standard_normal(n) * 0.1).astype(np.float32)

    t: dict[str, np.ndarray] = {"model.encoder.embed_tokens.weight": mat(n_vocab, HIDDEN)}
    for side, n_layer in (("encoder", ENC_LAYERS), ("decoder", DEC_LAYERS)):
        for il in range(n_layer):
            p = f"model.{side}.layers.{il}."
            for norm in ("pre_self_attn_layernorm", "post_self_attn_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                t[p + norm + ".weight"] = vec(HIDDEN)
            t[p + "self_attn.q_proj.weight"] = mat(HEADS * HEAD_DIM, HIDDEN)
            t[p + "self_attn.k_proj.weight"] = mat(KV_HEADS * HEAD_DIM, HIDDEN)
            t[p + "self_attn.v_proj.weight"] = mat(KV_HEADS * HEAD_DIM, HIDDEN)
            t[p + "self_attn.o_proj.weight"] = mat(HIDDEN, HEADS * HEAD_DIM)
            t[p + "self_attn.q_norm.weight"] = vec(HEAD_DIM)
            t[p + "self_attn.k_norm.weight"] = vec(HEAD_DIM)
            t[p + "mlp.gate_proj.weight"] = mat(FF, HIDDEN)
            t[p + "mlp.up_proj.weight"] = mat(FF, HIDDEN)
            t[p + "mlp.down_proj.weight"] = mat(HIDDEN, FF)
        t[f"model.{side}.norm.weight"] = vec(HIDDEN)
    save_file(t, str(out / "model.safetensors"), metadata={"format": "pt"})
    print(f"wrote {out} ({n_vocab} tokens, {len(t)} tensors)")


if __name__ == "__main__":
    main()
