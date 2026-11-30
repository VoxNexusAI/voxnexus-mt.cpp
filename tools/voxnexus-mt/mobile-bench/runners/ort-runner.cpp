// benchmark runner for NLLB-200 on ONNX Runtime (CPU), same rows as llama-runner
// usage: ort-runner MODEL_DIR CASE_JSON CPU MODE ROUNDS THREADS [COOL_WAIT_S]
// MODEL_DIR holds encoder_model.onnx, decoder_model_merged.onnx (with past key/values), sentencepiece.bpe.model and
// vocab.json (Hugging Face token id -> piece); a case needs id, text, source, target and input_tokens

#include "telemetry.hpp"

#include "onnxruntime_cxx_api.h"
#include "sentencepiece_processor.h"

#include <array>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <tuple>
#include <unordered_map>

// </s> ends the output and is also the decoder start token of NLLB
static const int64_t NLLB_EOS = 2;

struct io_names {
    std::vector<std::string>  names;
    std::vector<const char *> ptrs;

    void set(std::vector<std::string> n) {
        names = std::move(n);
        ptrs.clear();
        for (const auto & s : names) {
            ptrs.push_back(s.c_str());
        }
    }
    int find(const std::string & n) const {
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == n) {
                return (int) i;
            }
        }
        return -1;
    }
};

static std::vector<std::string> input_names(Ort::Session & s) {
    Ort::AllocatorWithDefaultOptions a;
    std::vector<std::string> out;
    for (size_t i = 0; i < s.GetInputCount(); ++i) {
        out.push_back(s.GetInputNameAllocated(i, a).get());
    }
    return out;
}

static std::vector<std::string> output_names(Ort::Session & s) {
    Ort::AllocatorWithDefaultOptions a;
    std::vector<std::string> out;
    for (size_t i = 0; i < s.GetOutputCount(); ++i) {
        out.push_back(s.GetOutputNameAllocated(i, a).get());
    }
    return out;
}

// first index of the largest logit of the last position, as in greedy search
static int64_t argmax_last(const Ort::Value & logits) {
    const auto    shape = logits.GetTensorTypeAndShapeInfo().GetShape();
    const int64_t seq   = shape.at(1);
    const int64_t n     = shape.at(2);
    const float * row   = logits.GetTensorData<float>() + (seq - 1)*n;
    int64_t best = 0;
    for (int64_t i = 1; i < n; ++i) {
        if (row[i] > row[best]) {
            best = i;
        }
    }
    return best;
}

// ends the process with an error row when the request deadline passes (a running Session::Run cannot be aborted)
struct deadline_guard {
    std::mutex              m;
    std::condition_variable cv;
    bool                    done = false;
    std::thread             worker;

    deadline_guard(const json & c, int timeout_ms) {
        const std::string id = c.at("id");
        worker = std::thread([this, id, timeout_ms] {
            std::unique_lock<std::mutex> lock(m);
            if (!cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [this] { return done; })) {
                std::cout << json{ { "kind", "error" }, { "case_id", id }, { "status", "timeout" } }.dump() << std::endl;
                std::_Exit(124);
            }
        });
    }
    ~deadline_guard() {
        {
            std::lock_guard<std::mutex> lock(m);
            done = true;
        }
        cv.notify_all();
        worker.join();
    }
};

int main(int argc, char ** argv) {
    try {
        const runner_args a = parse_runner_args(argc, argv);
        if (!bind_core(a.core, a.core_last, true)) {
            throw std::runtime_error("cannot bind to CPU " + std::to_string(a.core) + "-" + std::to_string(a.core_last));
        }
        json cases = read_cases(a.cases_path);
        const std::string dir = a.model;

        memory_sampler loading;
        if (a.memory) {
            loading.start();
        }
        const auto t_load = bench_clock::now();
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ort-runner");
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(a.threads);
        so.SetInterOpNumThreads(1);
        so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        // idle threads sleep, like poll = 0 in ggml
        so.AddConfigEntry("session.intra_op.allow_spinning", "0");
        so.AddConfigEntry("session.inter_op.allow_spinning", "0");
        Ort::Session enc(env, (dir + "/encoder_model.onnx").c_str(), so);
        Ort::Session dec(env, (dir + "/decoder_model_merged.onnx").c_str(), so);
        sentencepiece::SentencePieceProcessor sp;
        if (!sp.Load(dir + "/sentencepiece.bpe.model").ok()) {
            throw std::runtime_error("cannot load the SentencePiece model");
        }
        std::vector<std::string> vocab;
        {
            std::ifstream v(dir + "/vocab.json");
            vocab = json::parse(v).get<std::vector<std::string>>();
        }
        std::unordered_map<std::string, int64_t> piece_id;
        for (size_t i = 0; i < vocab.size(); ++i) {
            piece_id.emplace(vocab[i], (int64_t) i);
        }
        if (!bind_core(a.core, a.core_last, true)) {
            throw std::runtime_error("cannot bind to CPU " + std::to_string(a.core) + "-" + std::to_string(a.core_last));
        }

        io_names enc_in, enc_out, dec_in, dec_out;
        enc_in.set(input_names(enc));
        enc_out.set(output_names(enc));
        dec_in.set(input_names(dec));
        dec_out.set(output_names(dec));
        // past_key_values.N.X.Y takes present.N.X.Y of the previous step; the cross-attention (encoder) key/values come
        // from the first step only, because the cached branch of the merged decoder outputs placeholders for them
        std::vector<std::tuple<int, int, bool>> carry;
        std::vector<int> pasts;
        for (size_t i = 0; i < dec_in.names.size(); ++i) {
            const std::string & n = dec_in.names[i];
            if (n.rfind("past_key_values.", 0) != 0) {
                continue;
            }
            pasts.push_back((int) i);
            const int o = dec_out.find("present." + n.substr(16));
            if (o < 0) {
                throw std::runtime_error("no present output for " + n);
            }
            carry.emplace_back((int) i, o, n.find(".encoder.") != std::string::npos);
        }
        const int i_ids    = dec_in.find("input_ids");
        const int i_mask   = dec_in.find("encoder_attention_mask");
        const int i_hidden = dec_in.find("encoder_hidden_states");
        const int i_branch = dec_in.find("use_cache_branch");
        const int o_logits = dec_out.find("logits");
        if (i_ids < 0 || i_mask < 0 || i_hidden < 0 || i_branch < 0 || o_logits < 0 || pasts.empty()) {
            throw std::runtime_error("unexpected decoder signature");
        }
        // an empty past has the shape [batch, heads, 0, head_dim]
        const auto past_dims = dec.GetInputTypeInfo(pasts[0]).GetTensorTypeAndShapeInfo().GetShape();
        if (past_dims.size() != 4 || past_dims[1] <= 0 || past_dims[3] <= 0) {
            throw std::runtime_error("past key/value shape is not static");
        }

        json load = { { "kind", "load" }, { "schema", BENCH_SCHEMA_VERSION }, { "runner", "onnxruntime" }, { "load_ms", ms_since(t_load) },
                      { "threads", { a.threads, a.threads } }, { "poll", 0 }, { "backend", std::string("ONNXRuntime/CPU ") + Ort::GetVersionString() },
                      { "vocab", vocab.size() }, { "decoder_layers", pasts.size()/4 }, { "heads", past_dims[1] }, { "head_dim", past_dims[3] } };
        if (a.memory) {
            load["memory"] = loading.result();
        }
        std::cout << load.dump() << std::endl;

        auto cpu_mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::AllocatorWithDefaultOptions alloc;
        for (const auto & c : cases) {
            const int         timeout_ms = request_timeout_ms(c);
            const std::string target     = c.at("target");
            std::vector<int64_t> previous;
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
                std::vector<int64_t>     ids;
                std::vector<std::string> pieces, out_pieces;
                double t_tokenize = 0, prefill_ms = 0, decode_ms = 0, ttft = 0, visible = 0;
                int    steps = 0;
                bool   eos   = false;
                {
                    deadline_guard guard(c, timeout_ms);
                    std::vector<int> piece_ids;
                    if (!sp.Encode(c.at("text").get<std::string>(), &piece_ids).ok()) {
                        throw std::runtime_error("SentencePiece encoding failed");
                    }
                    pieces.push_back(c.at("source").get<std::string>());
                    for (int id : piece_ids) {
                        pieces.push_back(sp.IdToPiece(id));
                    }
                    pieces.push_back("</s>");
                    if (pieces != c.at("input_tokens").get<std::vector<std::string>>()) {
                        throw std::runtime_error("SentencePiece does not reproduce the input_tokens of the case");
                    }
                    std::vector<int64_t> src;
                    for (const auto & p : pieces) {
                        const auto f = piece_id.find(p);
                        src.push_back(f == piece_id.end() ? piece_id.at("<unk>") : f->second);
                    }
                    const int64_t target_id = piece_id.at(target);
                    t_tokenize = ms_since(start);

                    const auto t_prefill = bench_clock::now();
                    const int64_t n = (int64_t) src.size();
                    std::vector<int64_t> mask(n, 1);
                    const std::array<int64_t, 2> src_shape{ 1, n };
                    std::vector<Ort::Value> ein;
                    for (const auto & name : enc_in.names) {
                        if (name == "input_ids") {
                            ein.push_back(Ort::Value::CreateTensor<int64_t>(cpu_mem, src.data(), src.size(), src_shape.data(), 2));
                        } else if (name == "attention_mask") {
                            ein.push_back(Ort::Value::CreateTensor<int64_t>(cpu_mem, mask.data(), mask.size(), src_shape.data(), 2));
                        } else {
                            throw std::runtime_error("unexpected encoder input " + name);
                        }
                    }
                    auto eout = enc.Run(Ort::RunOptions{ nullptr }, enc_in.ptrs.data(), ein.data(), ein.size(), enc_out.ptrs.data(), 1);

                    // first decoder step: [</s>, target language] with empty caches
                    std::vector<int64_t>   step_ids{ NLLB_EOS, target_id };
                    std::array<int64_t, 2> step_shape{ 1, 2 };
                    bool branch = false;
                    const std::array<int64_t, 1> one{ 1 };
                    const std::array<int64_t, 4> empty_dims{ 1, past_dims[1], 0, past_dims[3] };
                    std::vector<Ort::Value> din;
                    for (size_t i = 0; i < dec_in.names.size(); ++i) {
                        if ((int) i == i_ids) {
                            din.push_back(Ort::Value::CreateTensor<int64_t>(cpu_mem, step_ids.data(), step_ids.size(), step_shape.data(), 2));
                        } else if ((int) i == i_mask) {
                            din.push_back(Ort::Value::CreateTensor<int64_t>(cpu_mem, mask.data(), mask.size(), src_shape.data(), 2));
                        } else if ((int) i == i_hidden) {
                            din.push_back(std::move(eout[0]));
                        } else if ((int) i == i_branch) {
                            din.push_back(Ort::Value::CreateTensor<bool>(cpu_mem, &branch, 1, one.data(), 1));
                        } else {
                            din.push_back(Ort::Value::CreateTensor<float>(alloc, empty_dims.data(), 4));
                        }
                    }
                    auto dout = dec.Run(Ort::RunOptions{ nullptr }, dec_in.ptrs.data(), din.data(), din.size(), dec_out.ptrs.data(), dec_out.ptrs.size());
                    prefill_ms = ms_since(t_prefill);

                    std::vector<std::string> partial;
                    bool first_step = true;
                    while ((int) ids.size() < BENCH_MAX_OUTPUT_TOKENS) {
                        const int64_t token = argmax_last(dout[o_logits]);
                        if (ttft == 0) {
                            ttft = ms_since(start);
                        }
                        if (token == NLLB_EOS) {
                            eos = true;
                            break;
                        }
                        ids.push_back(token);
                        const std::string & piece = vocab.at(token);
                        out_pieces.push_back(piece);
                        // the raw SentencePiece piece (word boundary U+2581); the run row has the decoded text
                        if (live) {
                            stream_piece(run, ms_since(start), piece);
                        }
                        // decodes the output so far only until it has visible text (the final text is decoded once below)
                        if (visible == 0 && piece != "</s>" && piece != "<s>" && piece != target) {
                            partial.push_back(piece);
                            std::string current;
                            if (!sp.Decode(partial, &current).ok()) {
                                throw std::runtime_error("SentencePiece decoding failed");
                            }
                            if (visible == 0 && !current.empty() && utf8_prefix(current) > 0) {
                                visible = ms_since(start);
                            }
                        }
                        // next step: the new token with the caches of the previous step
                        step_ids.assign(1, token);
                        step_shape = { 1, 1 };
                        branch     = true;
                        din[i_ids] = Ort::Value::CreateTensor<int64_t>(cpu_mem, step_ids.data(), 1, step_shape.data(), 2);
                        for (const auto & [i, o, cross] : carry) {
                            if (first_step || !cross) {
                                din[i] = std::move(dout[o]);
                            }
                        }
                        first_step = false;
                        const auto t_step = bench_clock::now();
                        dout = dec.Run(Ort::RunOptions{ nullptr }, dec_in.ptrs.data(), din.data(), din.size(), dec_out.ptrs.data(), dec_out.ptrs.size());
                        decode_ms += ms_since(t_step);
                        ++steps;
                    }
                }
                std::vector<std::string> shown;
                for (const auto & p : out_pieces) {
                    if (p != "</s>" && p != "<s>" && p != target) {
                        shown.push_back(p);
                    }
                }
                std::string text;
                if (!sp.Decode(shown, &text).ok()) {
                    throw std::runtime_error("SentencePiece decoding failed");
                }
                const double wall = ms_since(start);
                if (a.memory && !rc.warmup) {
                    mem.stop();
                }

                json row = run_row(c, rc, timeout_ms);
                row["wall_ms"]             = wall;
                row["ttft_ms"]             = ttft;
                row["visible_ttft_ms"]     = visible;
                row["tokenize_ms"]         = t_tokenize;
                row["prefill_ms"]          = prefill_ms;
                row["decode_ms"]           = decode_ms;
                row["decode_steps"]        = steps;
                row["decode_tps"]          = decode_ms > 0 ? 1000.0*steps/decode_ms : 0.0;
                row["input_tokens"]        = pieces.size();
                row["output_tokens"]       = ids.size();
                row["token_ids"]           = ids;
                row["output_token_pieces"] = out_pieces;
                row["text_hex"]            = hex_text(text);
                row["status"]              = run_status(eos, text);
                row["deterministic"]       = run == 0 || ids == previous;
                if (a.memory && !rc.warmup) {
                    row["memory"]             = mem.result();
                    row["memory_samples"]     = row["memory"]["samples"];
                    row["memory_read_errors"] = row["memory"]["read_errors"];
                }
                previous = ids;
                std::cout << row.dump() << std::endl;
            }
        }
    } catch (const std::invalid_argument & e) {
        std::cerr << e.what() << std::endl;
        return 2;
    } catch (const std::exception & e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
