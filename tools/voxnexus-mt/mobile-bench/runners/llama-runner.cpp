// benchmark runner for decoder-only GGUF models on llama.cpp: greedy decoding of fixed prompts, one JSON row per call
// usage: llama-runner MODEL CASE_JSON CPU MODE ROUNDS THREADS [COOL_WAIT_S]

#include "telemetry.hpp"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"

#include <cstdio>
#include <iostream>

// KV cache size of every decoder-only model: the longest prompt plus the generation limit
static const int BENCH_N_CTX   = 1024;
static const int BENCH_N_BATCH = 512;

#if defined(BENCH_OLD_BATCH_API)
// llama.cpp trees from before llama_batch_ext (e.g. the June 2026 tree of the STQ1_0 pull request)
using bench_batch = llama_batch;
static bench_batch * batch_init(llama_context *) {
    return new llama_batch(llama_batch_init(BENCH_N_BATCH, 0, 1));
}
static void batch_free(bench_batch * b) {
    llama_batch_free(*b);
    delete b;
}
static void batch_set(bench_batch * b, const llama_token * t, int n, int offset) {
    b->n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b->token[i]     = t[i];
        b->pos[i]       = offset + i;
        b->n_seq_id[i]  = 1;
        b->seq_id[i][0] = 0;
        b->logits[i]    = i == n - 1;
    }
}
static int batch_run(llama_context * ctx, bench_batch * b) {
    return llama_decode(ctx, *b);
}
static llama_sampler * penalties(const llama_vocab *, int last_n, float penalty) {
    return llama_sampler_init_penalties(last_n, penalty, 0.0f, 0.0f);
}
#else
using bench_batch = llama_batch_ext;
static bench_batch * batch_init(llama_context * ctx) {
    return llama_batch_ext_init(ctx);
}
static void batch_free(bench_batch * b) {
    llama_batch_ext_free(b);
}
static void batch_set(bench_batch * b, const llama_token * t, int n, int offset) {
    llama_batch_ext_clear(b);
    for (int i = 0; i < n; ++i) {
        const int       j   = llama_batch_ext_add_token(b, 0, t[i]);
        const llama_pos pos = offset + i;
        if (j < 0 || !llama_batch_ext_set_pos(b, j, &pos) || !llama_batch_ext_set_output_logits(b, j, i == n - 1)) {
            throw std::runtime_error("batch construction failed");
        }
    }
}
static int batch_run(llama_context * ctx, bench_batch * b) {
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
}
static llama_sampler * penalties(const llama_vocab * vocab, int last_n, float penalty) {
    return llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), last_n, penalty, 0.0f, 0.0f);
}
#endif

struct deadline {
    bench_clock::time_point start;
    int                     timeout_ms;
};

static void log_warnings(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static std::string token_piece(const llama_vocab * vocab, llama_token token) {
    std::vector<char> buf(256);
    int n = llama_token_to_piece(vocab, token, buf.data(), (int) buf.size(), 0, true);
    if (n < 0) {
        buf.resize(-n);
        n = llama_token_to_piece(vocab, token, buf.data(), (int) buf.size(), 0, true);
        if (n < 0) {
            throw std::runtime_error("token piece overflow");
        }
    }
    return std::string(buf.data(), n);
}

int main(int argc, char ** argv) {
    try {
        const runner_args a = parse_runner_args(argc, argv);
        if (!bind_core(a.core, a.core_last, true)) {
            throw std::runtime_error("cannot bind to CPU " + std::to_string(a.core) + "-" + std::to_string(a.core_last));
        }
        json cases = read_cases(a.cases_path);

        llama_log_set(log_warnings, nullptr);
        ggml_log_set(log_warnings, nullptr);
        ggml_backend_load_all();
        llama_backend_init();

        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        // fallback for devices without memory for the repacked weights, recorded in the load row
        if (const char * v = getenv("MT_BENCH_NO_REPACK")) {
            mp.use_extra_bufts = std::string(v) != "1";
        }

        memory_sampler loading;
        if (a.memory) {
            loading.start();
        }
        const auto t_load = bench_clock::now();
        llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
        if (!model) {
            throw std::runtime_error("model load failed");
        }
        if (llama_model_has_encoder(model)) {
            throw std::runtime_error("encoder-decoder models are not supported by this runner");
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = BENCH_N_CTX;
        cp.n_batch         = BENCH_N_BATCH;
        cp.n_ubatch        = BENCH_N_BATCH;
        cp.n_seq_max       = 1;
        cp.n_threads       = a.threads;
        cp.n_threads_batch = a.threads;
        cp.no_perf         = true;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            throw std::runtime_error("context creation failed");
        }

        // a persistent threadpool with poll = 0, as in the voxnexus-mt library
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev) {
            throw std::runtime_error("CPU backend missing");
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto tp_new  = (decltype(ggml_threadpool_new) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
        auto tp_free = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
        if (!tp_new || !tp_free) {
            throw std::runtime_error("threadpool API missing");
        }
        ggml_threadpool_params tpp = ggml_threadpool_params_default(a.threads);
        tpp.poll = 0;
        ggml_threadpool * pool = tp_new(&tpp);
        if (!pool) {
            throw std::runtime_error("threadpool creation failed");
        }
        // ggml binds the creating thread to the threadpool mask, bind again
        if (!bind_core(a.core, a.core_last, true)) {
            throw std::runtime_error("cannot bind to CPU " + std::to_string(a.core) + "-" + std::to_string(a.core_last));
        }
        llama_attach_threadpool(ctx, pool, nullptr);

        json load = { { "kind", "load" }, { "schema", BENCH_SCHEMA_VERSION }, { "runner", "llama" }, { "load_ms", ms_since(t_load) },
                      { "threads", { a.threads, a.threads } }, { "poll", 0 }, { "context", BENCH_N_CTX }, { "vocab", llama_vocab_n_tokens(vocab) },
                      { "backend", ggml_backend_reg_name(reg) }, { "extra_bufts", mp.use_extra_bufts }, { "system_info", llama_print_system_info() } };
        Dl_info info{};
        if (dladdr((void *) tp_new, &info) && info.dli_fname) {
            const std::string path = info.dli_fname;
            load["cpu_backend_library"] = path.substr(path.find_last_of('/') + 1);
        }
        if (a.memory) {
            load["memory"] = loading.result();
        }
        std::cout << load.dump() << std::endl;

        const float penalty = cases[0].value("repetition_penalty", 1.0f);
        llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
        if (penalty != 1.0f) {
            llama_sampler_chain_add(sampler, penalties(vocab, BENCH_N_CTX, penalty));
        }
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
        bench_batch * batch = batch_init(ctx);

        for (const auto & c : cases) {
            if (c.value("repetition_penalty", 1.0f) != penalty) {
                throw std::runtime_error("all cases of one process must use the same repetition penalty");
            }
            const std::string prompt     = c.at("prompt");
            const bool        special    = c.value("add_special", false);
            // the ids of the model's chat template are used as they are when the GGUF tokenizer differs (see the case file)
            const bool        use_ids    = c.value("use_input_ids", false);
            const int         timeout_ms = request_timeout_ms(c);
            std::vector<int>  previous;
            for (int run = 0; run < a.warmups + a.rounds; ++run) {
                stream_wait_go(a, run);
                const run_context rc = begin_call(a, run);
                memory_sampler mem;
                if (a.memory && !rc.warmup) {
                    mem.start();
                }

                const bool live = stream_enabled() && !rc.warmup;
                if (live) {
                    stream_start(run);
                }
                const auto start = bench_clock::now();
                deadline dl{ start, timeout_ms };
                llama_set_abort_callback(ctx, [](void * p) {
                    const auto & d = *(deadline *) p;
                    return ms_since(d.start) > d.timeout_ms;
                }, &dl);
                llama_memory_clear(llama_get_memory(ctx), true);
                llama_sampler_reset(sampler);

                std::vector<llama_token> tokens;
                if (use_ids) {
                    tokens = c.at("input_ids").get<std::vector<llama_token>>();
                } else {
                    const int n = -llama_tokenize(vocab, prompt.data(), (int) prompt.size(), nullptr, 0, special, true);
                    if (n < 1) {
                        throw std::runtime_error("tokenization failed");
                    }
                    tokens.resize(n);
                    llama_tokenize(vocab, prompt.data(), (int) prompt.size(), tokens.data(), n, special, true);
                    if (c.contains("input_ids") && tokens != c["input_ids"].get<std::vector<llama_token>>()) {
                        throw std::runtime_error("the GGUF tokenizer does not reproduce the input_ids of the case");
                    }
                }
                const int count = (int) tokens.size();
                if (count + BENCH_MAX_OUTPUT_TOKENS > BENCH_N_CTX) {
                    throw std::runtime_error("prompt too long for the context");
                }
                if (penalty != 1.0f) {
                    for (llama_token t : tokens) {
                        llama_sampler_accept(sampler, t);
                    }
                }
                const double t_tokenize = ms_since(start);

                const auto t_prefill = bench_clock::now();
                for (int off = 0; off < count; off += BENCH_N_BATCH) {
                    const int n = std::min(BENCH_N_BATCH, count - off);
                    batch_set(batch, tokens.data() + off, n, off);
                    if (batch_run(ctx, batch) != 0) {
                        throw std::runtime_error("prefill failed or timed out");
                    }
                }
                const double prefill_ms = ms_since(t_prefill);

                std::vector<llama_token> stop;
                if (c.contains("eos_token_ids")) {
                    stop = c["eos_token_ids"].get<std::vector<llama_token>>();
                }
                double ttft = 0, visible = 0, decode_ms = 0;
                int    steps = 0;
                bool   eos   = false;
                std::vector<int> ids;
                std::string text;
                while ((int) ids.size() < BENCH_MAX_OUTPUT_TOKENS) {
                    const llama_token token = llama_sampler_sample(sampler, ctx, -1);
                    if (ttft == 0) {
                        ttft = ms_since(start);
                    }
                    const bool end = stop.empty() ? llama_vocab_is_eog(vocab, token) : std::find(stop.begin(), stop.end(), token) != stop.end();
                    if (end) {
                        eos = true;
                        break;
                    }
                    ids.push_back(token);
                    const std::string piece = token_piece(vocab, token);
                    text += piece;
                    if (live) {
                        stream_piece(run, ms_since(start), piece);
                    }
                    if (visible == 0 && utf8_prefix(text) > 0) {
                        visible = ms_since(start);
                    }
                    if (ms_since(start) > timeout_ms) {
                        throw std::runtime_error("request timeout");
                    }
                    batch_set(batch, &token, 1, count + (int) ids.size() - 1);
                    const auto t_step = bench_clock::now();
                    if (batch_run(ctx, batch) != 0) {
                        throw std::runtime_error("decode failed or timed out");
                    }
                    decode_ms += ms_since(t_step);
                    ++steps;
                }
                const double wall = ms_since(start);
                llama_set_abort_callback(ctx, nullptr, nullptr);
                if (a.memory && !rc.warmup) {
                    mem.stop();
                }

                json row = run_row(c, rc, timeout_ms);
                row["wall_ms"]         = wall;
                row["ttft_ms"]         = ttft;
                row["visible_ttft_ms"] = visible;
                row["tokenize_ms"]     = t_tokenize;
                row["prefill_ms"]      = prefill_ms;
                row["decode_ms"]       = decode_ms;
                row["decode_steps"]    = steps;
                row["decode_tps"]      = decode_ms > 0 ? 1000.0*steps/decode_ms : 0.0;
                row["input_tokens"]    = count;
                row["output_tokens"]   = ids.size();
                row["token_ids"]       = ids;
                row["text_hex"]        = hex_text(text);
                row["status"]          = run_status(eos, text);
                row["deterministic"]   = run == 0 || previous == ids;
                if (a.memory && !rc.warmup) {
                    row["memory"]             = mem.result();
                    row["memory_samples"]     = row["memory"]["samples"];
                    row["memory_read_errors"] = row["memory"]["read_errors"];
                }
                previous = ids;
                std::cout << row.dump() << std::endl;
            }
        }
        batch_free(batch);
        llama_sampler_free(sampler);
        llama_detach_threadpool(ctx);
        tp_free(pool);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    } catch (const std::invalid_argument & e) {
        std::cerr << e.what() << std::endl;
        return 2;
    } catch (const std::exception & e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
