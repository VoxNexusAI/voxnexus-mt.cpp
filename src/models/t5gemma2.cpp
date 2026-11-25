#include "models.h"
#include "llama-impl.h"

// T5Gemma 2: Gemma 3 style encoder-decoder, the decoder merges self- and cross-attention in one softmax
// ref: transformers/models/t5gemma2/modeling_t5gemma2.py

namespace {

// bidirectional encoder mask, the sliding window of HF covers q - k in [-n_swa/2, (n_swa + 1)/2)
class llm_graph_input_t5gemma2_enc_mask : public llm_graph_input_i {
public:
    explicit llm_graph_input_t5gemma2_enc_mask(uint32_t n_swa) : n_swa(n_swa) {}

    void set_input(const llama_ubatch * ubatch) override {
        fill(mask, ubatch, false);
        fill(mask_swa, ubatch, true);
    }

    ggml_tensor * mask     = nullptr; // [n_tokens, n_tokens]
    ggml_tensor * mask_swa = nullptr; // [n_tokens, n_tokens]

    const uint32_t n_swa;

private:
    void fill(ggml_tensor * dst, const llama_ubatch * ubatch, bool swa) const {
        if (!dst || !dst->buffer) {
            return;
        }
        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        const int64_t n_tokens = ubatch->n_tokens;
        const llama_pos left  = (llama_pos) (n_swa + 1)/2;
        const llama_pos right = (llama_pos) n_swa/2;

        auto fill_data = [&](auto * data) {
            using T = std::remove_reference_t<decltype(*data)>;
            for (int64_t iq = 0; iq < n_tokens; ++iq) {
                for (int64_t ik = 0; ik < n_tokens; ++ik) {
                    const llama_pos d = ubatch->pos[iq] - ubatch->pos[ik];
                    const bool visible = ubatch->seq_id[iq][0] == ubatch->seq_id[ik][0] && (!swa || (d < left && -d <= right));
                    data[iq*n_tokens + ik] = llama_cast<T>(visible ? 0.0f : -INFINITY);
                }
            }
        };

        if (dst->type == GGML_TYPE_F16) {
            fill_data((ggml_fp16_t *) dst->data);
        } else {
            fill_data((float *) dst->data);
        }
    }
};

// the decoder attends to every encoder token of its own sequence
class llm_graph_input_t5gemma2_cross_mask : public llm_graph_input_i {
public:
    explicit llm_graph_input_t5gemma2_cross_mask(const llama_cross * cross) : cross(cross) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ggml_backend_buffer_is_host(mask->buffer));
        GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");

        const int64_t n_enc    = mask->ne[0];
        const int64_t n_tokens = ubatch->n_tokens;

        auto fill_data = [&](auto * data) {
            using T = std::remove_reference_t<decltype(*data)>;
            for (int64_t i = 0; i < n_tokens; ++i) {
                for (int64_t j = 0; j < n_enc; ++j) {
                    bool visible = false;
                    for (int s = 0; s < ubatch->n_seq_id[i] && j < (int64_t) cross->seq_ids_enc.size(); ++s) {
                        visible |= cross->seq_ids_enc[j].count(ubatch->seq_id[i][s]) > 0;
                    }
                    data[i*n_enc + j] = llama_cast<T>(visible ? 0.0f : -INFINITY);
                }
            }
        };

        if (mask->type == GGML_TYPE_F16) {
            fill_data((ggml_fp16_t *) mask->data);
        } else {
            fill_data((float *) mask->data);
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return mask->ne[0] == n_enc && mask->ne[1] == params.ubatch.n_tokens && (int64_t) cross->n_enc == n_enc;
    }

    ggml_tensor * mask = nullptr; // [n_enc, n_tokens]

    int64_t n_enc = 0;

    const llama_cross * cross;
};

} // namespace

void llama_model_t5gemma2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_DECODER_BLOCK_COUNT,         hparams.dec_n_layer);

    uint32_t dec_start_token_id = 0;
    ml.get_key(LLM_KV_DECODER_START_TOKEN_ID, dec_start_token_id);
    hparams.dec_start_token_id = dec_start_token_id;

    // the decoder keys/values of the encoder output are computed once per encode
    hparams.dec_cross_kv = true;

    if (hparams.dec_n_layer == 0 || hparams.dec_n_layer > hparams.n_layer()) {
        throw std::runtime_error(format("t5gemma2: invalid decoder layer count %u (encoder has %u)", hparams.dec_n_layer, hparams.n_layer()));
    }

    // defaults of the HF config, used when the GGUF does not store them
    hparams.n_swa = 512;
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false);

    if (!ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false)) {
        hparams.rope_freq_base_train = 1000000.0f;
    }
    float rope_scale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, rope_scale, false)) {
        // full attention layers use linear RoPE scaling with factor 8
        rope_scale = 8.0f;
        hparams.rope_scaling_type_train = LLAMA_ROPE_SCALING_TYPE_LINEAR;
    }
    hparams.rope_freq_scale_train = rope_scale > 0.0f ? 1.0f/rope_scale : 1.0f;

    hparams.rope_freq_base_train_swa = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);
    hparams.rope_freq_scale_train_swa = 1.0f;

    // query_pre_attn_scalar == head_dim
    hparams.f_attention_scale = 1.0f/std::sqrt((float) hparams.n_embd_head_k());
    ml.get_key(LLM_KV_ATTENTION_SCALE, hparams.f_attention_scale, false);

    // HF multiplies by the scale buffer cast to the weight dtype (BF16 for the released checkpoints)
    embd_scale = ggml_bf16_to_fp32(ggml_fp32_to_bf16(std::sqrt((float) hparams.n_embd)));

    std::array<uint32_t, LLAMA_MAX_LAYERS> is_swa_arr = {};
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, is_swa_arr);
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        is_swa_enc[il] = is_swa_arr[il] != 0;
    }

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    std::fill(hparams.is_swa_impl.begin(), hparams.is_swa_impl.end(), 0);
    ml.get_arr(LLM_KV_DECODER_ATTENTION_SLIDING_WINDOW_PATTERN, is_swa_arr);
    for (uint32_t il = 0; il < hparams.dec_n_layer; ++il) {
        hparams.is_swa_impl[il] = is_swa_arr[il];
    }
    if (!hparams.is_swa_any()) {
        hparams.swa_type = LLAMA_SWA_TYPE_NONE;
    }

    switch (hparams.n_layer()) {
        case 12: type = hparams.n_embd == 1152 ? LLM_TYPE_0_6B : LLM_TYPE_UNKNOWN; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_t5gemma2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_q   = n_embd_head_k * n_head;
    const int     dec_n_layer = hparams.dec_n_layer;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm_enc = create_tensor(tn(LLM_TENSOR_ENC_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output_norm     = create_tensor(tn(LLM_TENSOR_DEC_OUTPUT_NORM, "weight"), {n_embd}, 0);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == nullptr) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    // the tied output has an odd row count, a padded copy lets the CPU use its tiled kernels
    pad_output = true;

    layers_enc.resize(n_layer);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        auto & enc   = layers_enc[i];

        layer.attn_norm_enc = create_tensor(tn(LLM_TENSOR_ENC_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.wq_enc        = create_tensor(tn(LLM_TENSOR_ENC_ATTN_Q,         "weight", i), {n_embd, n_embd_q}, 0);
        layer.wk_enc        = create_tensor(tn(LLM_TENSOR_ENC_ATTN_K,         "weight", i), {n_embd, n_embd_k_gqa}, 0);
        layer.wv_enc        = create_tensor(tn(LLM_TENSOR_ENC_ATTN_V,         "weight", i), {n_embd, n_embd_v_gqa}, 0);
        layer.wo_enc        = create_tensor(tn(LLM_TENSOR_ENC_ATTN_OUT,       "weight", i), {n_embd_q, n_embd}, 0);
        enc.attn_q_norm     = create_tensor(tn(LLM_TENSOR_ENC_ATTN_Q_NORM,    "weight", i), {n_embd_head_k}, 0);
        enc.attn_k_norm     = create_tensor(tn(LLM_TENSOR_ENC_ATTN_K_NORM,    "weight", i), {n_embd_head_k}, 0);
        enc.attn_post_norm  = create_tensor(tn(LLM_TENSOR_ENC_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_norm_enc  = create_tensor(tn(LLM_TENSOR_ENC_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_gate_enc  = create_tensor(tn(LLM_TENSOR_ENC_FFN_GATE,      "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_up_enc    = create_tensor(tn(LLM_TENSOR_ENC_FFN_UP,        "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down_enc  = create_tensor(tn(LLM_TENSOR_ENC_FFN_DOWN,      "weight", i), {n_ff, n_embd}, 0);
        enc.ffn_post_norm   = create_tensor(tn(LLM_TENSOR_ENC_FFN_POST_NORM, "weight", i), {n_embd}, 0);
    }

    for (int i = 0; i < dec_n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_DEC_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.wq             = create_tensor(tn(LLM_TENSOR_DEC_ATTN_Q,         "weight", i), {n_embd, n_embd_q}, 0);
        layer.wk             = create_tensor(tn(LLM_TENSOR_DEC_ATTN_K,         "weight", i), {n_embd, n_embd_k_gqa}, 0);
        layer.wv             = create_tensor(tn(LLM_TENSOR_DEC_ATTN_V,         "weight", i), {n_embd, n_embd_v_gqa}, 0);
        layer.wo             = create_tensor(tn(LLM_TENSOR_DEC_ATTN_OUT,       "weight", i), {n_embd_q, n_embd}, 0);
        layer.attn_q_norm    = create_tensor(tn(LLM_TENSOR_DEC_ATTN_Q_NORM,    "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm    = create_tensor(tn(LLM_TENSOR_DEC_ATTN_K_NORM,    "weight", i), {n_embd_head_k}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_DEC_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        layer.ffn_norm       = create_tensor(tn(LLM_TENSOR_DEC_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_gate       = create_tensor(tn(LLM_TENSOR_DEC_FFN_GATE,      "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_up         = create_tensor(tn(LLM_TENSOR_DEC_FFN_UP,        "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down       = create_tensor(tn(LLM_TENSOR_DEC_FFN_DOWN,      "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_post_norm  = create_tensor(tn(LLM_TENSOR_DEC_FFN_POST_NORM, "weight", i), {n_embd}, 0);
    }
}

template <>
llama_model_t5gemma2::graph<true>::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & m = static_cast<const llama_model_t5gemma2 &>(model);

    const int64_t n_embd_head = hparams.n_embd_head_k();

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    inpL = ggml_scale(ctx0, inpL, m.embd_scale);
    cb(inpL, "inp_scaled", -1);

    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_mask = static_cast<llm_graph_input_t5gemma2_enc_mask *>(
            res->add_input(std::make_unique<llm_graph_input_t5gemma2_enc_mask>(hparams.n_swa)));
    {
        // flash attention requires an f16 mask
        const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

        inp_mask->mask     = ggml_new_tensor_4d(ctx0, type_mask, n_tokens, n_tokens, 1, 1);
        inp_mask->mask_swa = ggml_new_tensor_4d(ctx0, type_mask, n_tokens, n_tokens, 1, 1);
        ggml_set_input(inp_mask->mask);
        ggml_set_input(inp_mask->mask_swa);
    }

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const auto & enc   = m.layers_enc[il];

        // not build_rope: hparams.is_swa() has the decoder layer types, and the encoder has no KV cache to shift
        const bool  is_swa       = m.is_swa_enc[il];
        const float freq_base_l  = is_swa ? hparams.rope_freq_base_train_swa  : freq_base;
        const float freq_scale_l = is_swa ? hparams.rope_freq_scale_train_swa : freq_scale;

        ggml_tensor * residual = inpL;

        ggml_tensor * cur = build_norm(inpL, layer.attn_norm_enc, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_tensor * Qcur = build_lora_mm(layer.wq_enc, cur);
        ggml_tensor * Kcur = build_lora_mm(layer.wk_enc, cur);
        ggml_tensor * Vcur = build_lora_mm(layer.wv_enc, cur);

        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

        Qcur = build_norm(Qcur, enc.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        Kcur = build_norm(Kcur, enc.attn_k_norm, nullptr, LLM_NORM_RMS, il);

        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);
        Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                ext_factor, attn_factor, beta_fast, beta_slow);

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        ggml_build_forward_expand(gf, Qcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, Vcur);

        cur = build_attn_mha(Qcur, Kcur, Vcur, nullptr, is_swa ? inp_mask->mask_swa : inp_mask->mask,
                nullptr, nullptr, nullptr, 0, hparams.f_attention_scale, il);
        cur = build_lora_mm(layer.wo_enc, cur);
        cur = build_norm(cur, enc.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cur = ggml_add(ctx0, cur, residual);
        cb(cur, "attn_out", il);

        residual = cur;

        cur = build_norm(cur, layer.ffn_norm_enc, nullptr, LLM_NORM_RMS, il);
        cur = build_ffn(cur,
                layer.ffn_up_enc,   nullptr, nullptr,
                layer.ffn_gate_enc, nullptr, nullptr,
                layer.ffn_down_enc, nullptr, nullptr,
                nullptr,
                LLM_FFN_GELU, LLM_FFN_PAR, il);
        cur = build_norm(cur, enc.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        cur = ggml_add(ctx0, cur, residual);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // keys/values of the decoder layers on the encoder output: the same projections and K norm, without RoPE
    for (int il = 0; il < (int) cross->k.size(); ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * Kenc = build_lora_mm(layer.wk, cur);
        ggml_tensor * Venc = build_lora_mm(layer.wv, cur);

        Kenc = ggml_reshape_3d(ctx0, Kenc, n_embd_head, n_head_kv, n_tokens);
        Kenc = build_norm(Kenc, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        Kenc = ggml_reshape_2d(ctx0, Kenc, n_embd_head*n_head_kv, n_tokens);

        ggml_tensor * k_dst = ggml_view_2d(ctx0, cross->k[il], cross->k[il]->ne[0], n_tokens, cross->k[il]->nb[1], 0);
        ggml_tensor * v_dst = ggml_view_2d(ctx0, cross->v[il], cross->v[il]->ne[0], n_tokens, cross->v[il]->nb[1], 0);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, Kenc, k_dst));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, Venc, v_dst));
    }
}

template <>
llama_model_t5gemma2::graph<false>::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & m = static_cast<const llama_model_t5gemma2 &>(model);

    const int64_t n_embd_head = hparams.n_embd_head_k();

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    inpL = ggml_scale(ctx0, inpL, m.embd_scale);
    cb(inpL, "inp_scaled", -1);

    ggml_tensor * inp_pos = build_inp_pos();

    // without the keys/values kept by the context, they are computed from the encoder output at every step
    const bool cross_kv = !cross->k.empty();

    ggml_tensor * embd_enc = cross_kv ? nullptr : build_inp_cross_embd();

    // the encoder reads at most n_ubatch tokens (see llama_context::encode)
    const int64_t n_enc = embd_enc ? embd_enc->ne[1] :
        (!cross->v_embd.empty() ? cross->n_enc : std::min(hparams.n_ctx_train, cparams.n_ubatch));

    auto * inp_attn  = build_attn_inp_kv_iswa();

    auto * inp_cross = static_cast<llm_graph_input_t5gemma2_cross_mask *>(
            res->add_input(std::make_unique<llm_graph_input_t5gemma2_cross_mask>(cross)));
    inp_cross->n_enc = n_enc;
    inp_cross->mask = ggml_new_tensor_4d(ctx0, cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp_cross->mask);

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const int dec_n_layer = hparams.dec_n_layer;

    for (int il = 0; il < dec_n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * residual = inpL;

        ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_tensor * Qcur = build_lora_mm(layer.wq, cur);
        ggml_tensor * Kcur = build_lora_mm(layer.wk, cur);
        ggml_tensor * Vcur = build_lora_mm(layer.wv, cur);

        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

        Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);

        Qcur = build_rope(Qcur, inp_pos, il);
        Kcur = build_rope(Kcur, inp_pos, il);

        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        // cross-attention keys/values: the same projections and K norm on the encoder output, without RoPE
        ggml_tensor * Kenc;
        ggml_tensor * Venc;
        if (cross_kv) {
            Kenc = ggml_view_3d(ctx0, cross->k[il], n_embd_head, n_head_kv, n_enc,
                    ggml_row_size(cross->k[il]->type, n_embd_head), cross->k[il]->nb[1], 0);
            Venc = ggml_view_3d(ctx0, cross->v[il], n_embd_head, n_head_kv, n_enc,
                    ggml_row_size(cross->v[il]->type, n_embd_head), cross->v[il]->nb[1], 0);
        } else {
            Kenc = build_lora_mm(layer.wk, embd_enc);
            Venc = build_lora_mm(layer.wv, embd_enc);

            Kenc = ggml_reshape_3d(ctx0, Kenc, n_embd_head, n_head_kv, n_enc);
            Venc = ggml_reshape_3d(ctx0, Venc, n_embd_head, n_head_kv, n_enc);

            Kenc = build_norm(Kenc, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        }
        cb(Kenc, "Kenc", il);

        cur = build_attn_merged(inp_attn, layer.wo, nullptr, nullptr,
                Qcur, Kcur, Vcur, Kenc, Venc, inp_cross->mask, hparams.f_attention_scale, il);
        cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);

        if (il == dec_n_layer - 1 && inp_out_ids) {
            cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
            residual = ggml_get_rows(ctx0, residual, inp_out_ids);
        }

        cur = ggml_add(ctx0, cur, residual);
        cb(cur, "attn_out", il);

        residual = cur;

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cur = build_ffn(cur,
                layer.ffn_up,   nullptr, nullptr,
                layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr,
                nullptr,
                LLM_FFN_GELU, LLM_FFN_PAR, il);
        cur = build_norm(cur, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        cur = ggml_add(ctx0, cur, residual);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.output_pad && loras->empty()) {
        cur = build_lora_mm(model.output_pad, cur);
        cur = ggml_view_2d(ctx0, cur, model.output->ne[1], cur->ne[1], cur->nb[1], 0);
        if (cur->ne[1] > 1) {
            cur = ggml_cont(ctx0, cur);
        }
    } else {
        cur = build_lora_mm(model.output, cur, model.output_s);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_t5gemma2::build_arch_graph(const llm_graph_params & params) const {
    switch (params.gtype) {
        case LLM_GRAPH_TYPE_ENCODER:
            return std::make_unique<graph<true>>(params);
        case LLM_GRAPH_TYPE_DEFAULT:
        case LLM_GRAPH_TYPE_DECODER:
            return std::make_unique<graph<false>>(params);
        default:
            GGML_ABORT("invalid graph type");
    };
}
