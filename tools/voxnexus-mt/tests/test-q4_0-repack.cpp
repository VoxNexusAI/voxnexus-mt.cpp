// MUL_MAT with a Q4_0 weight in a CPU buffer type that repacks it (ggml-cpu/repack.cpp) against the plain CPU kernel
// prints a checksum of the repacked results, which is the same for every CPU variant of one architecture family

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static bool supports_mul_mat(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft, int n_in, int n_out) {
    ggml_init_params params = { ggml_tensor_overhead()*4, nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, n_in, n_out);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_in, 4);

    // an empty buffer of the type lets the device check the weight
    w->buffer = ggml_backend_buft_alloc_buffer(buft, 0);
    const bool ok = ggml_backend_dev_supports_op(dev, ggml_mul_mat(ctx, w, x));
    ggml_backend_buffer_free(w->buffer);

    ggml_free(ctx);
    return ok;
}

static std::vector<float> mul_mat(ggml_backend_t backend, ggml_backend_buffer_type_t buft, const std::vector<uint8_t> & w_data,
                                  const std::vector<float> & x_data, int n_in, int n_out, int n_vec) {
    ggml_init_params params_w = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(params_w);
    ggml_tensor * w = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_0, n_in, n_out);
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
    ggml_backend_tensor_set(w, w_data.data(), 0, w_data.size());

    ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_in, n_vec);
    ggml_tensor * out = ggml_mul_mat(ctx, w, x);
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    ggml_gallocr_alloc_graph(galloc, gf);
    ggml_backend_tensor_set(x, x_data.data(), 0, sizeof(float)*n_in*n_vec);
    ggml_backend_graph_compute(backend, gf);

    std::vector<float> res((size_t) n_out*n_vec);
    ggml_backend_tensor_get(out, res.data(), 0, sizeof(float)*res.size());

    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return res;
}

int main() {
    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) {
        fprintf(stderr, "no CPU device\n");
        return 1;
    }
    ggml_backend_t     backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_reg_t reg     = ggml_backend_dev_backend_reg(dev);

    // the CPU backend can be a loaded module, its functions are found by name
    auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_n_threads) {
        set_n_threads(backend, 1);
    }

    auto get_extra_bufts = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t * extra = get_extra_bufts ? get_extra_bufts(dev) : nullptr;

    // 20 blocks per row, then 19 (kernels that take several blocks per pass have a rest) and 1
    // the row counts cover a multiple of 8, a multiple of 4 only and one that no layout takes
    // 1 input vector: the single-vector kernel, 7: one pass of the batched kernel and 3 single vectors
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    int n_fail   = 0;
    int n_tested = 0;

    for (int n_in : { 640, 608, 32 }) {
        for (int n_out : { 64, 44, 30 }) {
            std::vector<float> w_f32((size_t) n_in*n_out);
            for (auto & v : w_f32) {
                v = 0.05f*dist(rng);
            }
            std::vector<uint8_t> w_data(ggml_row_size(GGML_TYPE_Q4_0, n_in)*n_out);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, w_f32.data(), w_data.data(), 0, n_out, n_in, nullptr);

            for (int n_vec : { 1, 7 }) {
                std::vector<float> x_data((size_t) n_in*n_vec);
                for (auto & v : x_data) {
                    v = dist(rng);
                }

                const std::vector<float> ref = mul_mat(backend, ggml_backend_dev_buffer_type(dev), w_data, x_data, n_in, n_out, n_vec);

                float ref_max = 0.0f;
                for (float v : ref) {
                    ref_max = std::max(ref_max, std::fabs(v));
                }

                for (ggml_backend_buffer_type_t * buft = extra; buft && *buft; buft++) {
                    if (!supports_mul_mat(dev, *buft, n_in, n_out)) {
                        continue;
                    }

                    const std::vector<float> res = mul_mat(backend, *buft, w_data, x_data, n_in, n_out, n_vec);

                    float    err_max = 0.0f;
                    uint64_t hash    = 1469598103934665603ULL;
                    for (size_t i = 0; i < res.size(); i++) {
                        err_max = std::max(err_max, std::fabs(res[i] - ref[i]));
                        uint32_t bits;
                        memcpy(&bits, &res[i], sizeof(bits));
                        hash = (hash ^ bits)*1099511628211ULL;
                    }

                    // the kernels add the blocks in a different order, the inputs are quantized to 8 bits either way
                    const bool ok = err_max <= 1e-4f*ref_max;
                    printf("%s: %d columns, %d rows, %d vectors: max |ref| %.4f, max error %.3g, checksum %016" PRIx64 " %s\n",
                           ggml_backend_buft_name(*buft), n_in, n_out, n_vec, (double) ref_max, (double) err_max, hash, ok ? "ok" : "FAILED");
                    n_fail += !ok;
                    n_tested++;
                }
            }
        }
    }

    if (n_tested == 0) {
        printf("no CPU buffer type repacks Q4_0 here, nothing to compare\n");
    }

    ggml_backend_free(backend);
    return n_fail == 0 ? 0 : 1;
}
