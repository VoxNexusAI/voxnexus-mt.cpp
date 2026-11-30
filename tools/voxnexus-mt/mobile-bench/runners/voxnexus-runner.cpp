// benchmark runner for voxnexus-mt through its public C API, same rows as llama-runner
// usage: voxnexus-runner MODEL CASE_JSON CPU MODE ROUNDS THREADS [COOL_WAIT_S]
// a case needs id, text, source and target (language codes such as "en" and "zh")

#include "telemetry.hpp"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "voxnexus-mt.h"

#include <condition_variable>
#include <iostream>
#include <mutex>

// cancels the running call when the request deadline passes
struct watchdog {
    voxnexus_mt_context *   ctx;
    std::mutex              m;
    std::condition_variable cv;
    bool                    done = false;
    std::thread             worker;

    watchdog(voxnexus_mt_context * c, int timeout_ms) : ctx(c) {
        worker = std::thread([this, timeout_ms] {
            std::unique_lock<std::mutex> lock(m);
            if (!cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this] { return done; })) {
                voxnexus_mt_cancel(ctx);
            }
        });
    }
    ~watchdog() {
        {
            std::lock_guard<std::mutex> lock(m);
            done = true;
        }
        cv.notify_all();
        worker.join();
    }
};

// MT_BENCH_STREAM=1: writes each new part of the partial translation as a token row, or the whole partial translation
// (replace) when it does not extend the previous one
struct live_view {
    int                     run;
    bench_clock::time_point start;
    std::string             shown;

    static bool on_text(const char * text, void * user_data) {
        auto &            v   = *(live_view *) user_data;
        const std::string all = text ? text : "";
        if (all.compare(0, v.shown.size(), v.shown) == 0) {
            if (all.size() > v.shown.size()) {
                stream_piece(v.run, ms_since(v.start), all.substr(v.shown.size()));
            }
        } else {
            stream_piece(v.run, ms_since(v.start), all, true);
        }
        v.shown = all;
        return true;
    }
};

int main(int argc, char ** argv) {
    try {
        const runner_args a = parse_runner_args(argc, argv);
        if (!bind_core(a.core, a.core_last, true)) {
            throw std::runtime_error("cannot bind to CPU " + std::to_string(a.core) + "-" + std::to_string(a.core_last));
        }
        json cases = read_cases(a.cases_path);

        voxnexus_mt_params p = voxnexus_mt_default_params();
        p.n_threads         = a.threads;
        p.n_threads_batch   = a.threads;
        p.n_gpu_layers      = 0;
        p.max_output_tokens = BENCH_MAX_OUTPUT_TOKENS;
        p.poll              = 0;
        if (cases[0].contains("repetition_penalty")) {
            p.repetition_penalty = cases[0]["repetition_penalty"].get<float>();
        }

        memory_sampler loading;
        if (a.memory) {
            loading.start();
        }
        const auto t_load = bench_clock::now();
        voxnexus_mt_context * ctx = nullptr;
        if (voxnexus_mt_init(a.model.c_str(), &p, &ctx) != VOXNEXUS_MT_OK) {
            throw std::runtime_error(std::string("model load failed: ") + voxnexus_mt_last_error());
        }
        // ggml binds the thread that creates a threadpool to its mask, bind again
        if (!bind_core(a.core, a.core_last, true)) {
            throw std::runtime_error("cannot bind to CPU " + std::to_string(a.core) + "-" + std::to_string(a.core_last));
        }

        json load = { { "kind", "load" }, { "schema", BENCH_SCHEMA_VERSION }, { "runner", "voxnexus-mt" }, { "version", voxnexus_mt_version() },
                      { "load_ms", ms_since(t_load) }, { "threads", { a.threads, a.threads } }, { "poll", 0 },
                      { "context", p.max_input_tokens + p.max_output_tokens }, { "repetition_penalty", p.repetition_penalty },
                      { "system_info", llama_print_system_info() } };
        if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            load["backend"] = ggml_backend_reg_name(reg);
            Dl_info info{};
            void * fn = ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
            if (fn && dladdr(fn, &info) && info.dli_fname) {
                const std::string path = info.dli_fname;
                load["cpu_backend_library"] = path.substr(path.find_last_of('/') + 1);
            }
        }
        if (a.memory) {
            load["memory"] = loading.result();
        }
        std::cout << load.dump() << std::endl;

        for (const auto & c : cases) {
            const std::string text   = c.at("text");
            const std::string source = c.at("source");
            const std::string target = c.at("target");
            const int timeout_ms     = request_timeout_ms(c);
            std::string previous;
            for (int run = 0; run < a.warmups + a.rounds; ++run) {
                stream_wait_go(a, run);
                const run_context rc = begin_call(a, run);
                memory_sampler mem;
                if (a.memory && !rc.warmup) {
                    mem.start();
                }

                voxnexus_mt_result res{};
                const bool live = stream_enabled() && !rc.warmup;
                if (live) {
                    stream_start(run);
                }
                const auto start = bench_clock::now();
                voxnexus_mt_status st;
                {
                    watchdog wd(ctx, timeout_ms);
                    if (live) {
                        // the library reports the translation so far; the new part is written as one piece
                        live_view view{ run, start, {} };
                        st = voxnexus_mt_translate_stream(ctx, text.c_str(), source.c_str(), target.c_str(), live_view::on_text, &view, &res);
                    } else {
                        st = voxnexus_mt_translate(ctx, text.c_str(), source.c_str(), target.c_str(), &res);
                    }
                }
                const double wall = ms_since(start);
                if (a.memory && !rc.warmup) {
                    mem.stop();
                }
                if (st == VOXNEXUS_MT_ERROR_CANCELLED) {
                    throw std::runtime_error("request timeout");
                }
                if (st != VOXNEXUS_MT_OK) {
                    throw std::runtime_error(std::string("translation failed: ") + voxnexus_mt_last_error());
                }
                const std::string out = res.text ? res.text : "";
                // the decoder steps include the one that produces the end-of-sequence token
                const int steps = res.n_output_tokens + (res.truncated ? 0 : 1);

                json row = run_row(c, rc, timeout_ms);
                row["wall_ms"]         = wall;
                row["ttft_ms"]         = res.t_first_token_ms;
                row["visible_ttft_ms"] = nullptr;
                row["tokenize_ms"]     = nullptr;
                row["prefill_ms"]      = res.t_encode_ms;
                row["decode_ms"]       = res.t_decode_ms;
                row["decode_steps"]    = steps;
                row["decode_tps"]      = res.t_decode_ms > 0 ? 1000.0*steps/res.t_decode_ms : 0.0;
                row["library_total_ms"] = res.t_total_ms;
                row["input_tokens"]    = res.n_input_tokens;
                row["output_tokens"]   = res.n_output_tokens;
                row["text_hex"]        = hex_text(out);
                row["status"]          = run_status(!res.truncated, out);
                row["deterministic"]   = run == 0 || previous == out;
                if (a.memory && !rc.warmup) {
                    row["memory"]             = mem.result();
                    row["memory_samples"]     = row["memory"]["samples"];
                    row["memory_read_errors"] = row["memory"]["read_errors"];
                }
                previous = out;
                voxnexus_mt_result_free(&res);
                std::cout << row.dump() << std::endl;
            }
        }
        voxnexus_mt_free(ctx);
    } catch (const std::invalid_argument & e) {
        std::cerr << e.what() << std::endl;
        return 2;
    } catch (const std::exception & e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
