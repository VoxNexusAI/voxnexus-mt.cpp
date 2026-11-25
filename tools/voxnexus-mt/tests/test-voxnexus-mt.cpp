// tests of the voxnexus-mt C API
//
// usage: test-voxnexus-mt OTHER_ARCH.gguf [MODEL.gguf]
//   OTHER_ARCH.gguf: any GGUF of another architecture (e.g. models/ggml-vocab-llama-bpe.gguf), for the error paths
//   MODEL.gguf:      a compatible translation model, also read from VOXNEXUS_MT_TEST_MODEL, the model tests are skipped without it

#include "voxnexus-mt.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static int n_fail = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #cond); ++n_fail; } } while (0)

struct request {
    const char * text;
    const char * src;
    const char * tgt;
};

static std::string translate(voxnexus_mt_context * ctx, const request & r, voxnexus_mt_status * st_out = nullptr, voxnexus_mt_result * res_out = nullptr) {
    voxnexus_mt_result res;
    const voxnexus_mt_status st = voxnexus_mt_translate(ctx, r.text, r.src, r.tgt, &res);
    if (st_out) {
        *st_out = st;
    }
    std::string text = st == VOXNEXUS_MT_OK ? res.text : "";
    if (res_out) {
        *res_out = res;
        res_out->text = nullptr;
    }
    voxnexus_mt_result_free(&res);
    return text;
}

static void test_errors_without_model(const char * other_arch) {
    voxnexus_mt_context * ctx = nullptr;

    CHECK(voxnexus_mt_init(nullptr, nullptr, &ctx) == VOXNEXUS_MT_ERROR_INVALID_ARGUMENT);
    CHECK(ctx == nullptr);

    CHECK(voxnexus_mt_init("/nonexistent/model.gguf", nullptr, &ctx) == VOXNEXUS_MT_ERROR_MODEL_LOAD);
    CHECK(strstr(voxnexus_mt_last_error(), "cannot open") != nullptr);

    // a file that is not a GGUF
    const char * path = "test-voxnexus-mt-not-a-gguf.bin";
    FILE * f = fopen(path, "wb");
    CHECK(f != nullptr);
    if (f) {
        fputs("this is not a model", f);
        fclose(f);
        CHECK(voxnexus_mt_init(path, nullptr, &ctx) == VOXNEXUS_MT_ERROR_MODEL_LOAD);
        CHECK(strstr(voxnexus_mt_last_error(), "not a valid GGUF") != nullptr);
        remove(path);
    }

    CHECK(voxnexus_mt_init(other_arch, nullptr, &ctx) == VOXNEXUS_MT_ERROR_MODEL_UNSUPPORTED);
    CHECK(strstr(voxnexus_mt_last_error(), "architecture") != nullptr);
    CHECK(ctx == nullptr);

    voxnexus_mt_params p = voxnexus_mt_default_params();
    p.max_output_tokens = 0;
    CHECK(voxnexus_mt_init(other_arch, &p, &ctx) == VOXNEXUS_MT_ERROR_INVALID_ARGUMENT);

    voxnexus_mt_result res;
    CHECK(voxnexus_mt_translate(nullptr, "x", "en", "zh", &res) == VOXNEXUS_MT_ERROR_INVALID_ARGUMENT);
    CHECK(res.text == nullptr);

    voxnexus_mt_free(nullptr);
    voxnexus_mt_result_free(nullptr);
    CHECK(voxnexus_mt_n_languages(nullptr) == 0);
    CHECK(voxnexus_mt_language_code(nullptr, 0) == nullptr);
}

static void test_model(const char * model) {
    voxnexus_mt_context * ctx = nullptr;
    if (voxnexus_mt_init(model, nullptr, &ctx) != VOXNEXUS_MT_OK) {
        fprintf(stderr, "cannot load %s: %s\n", model, voxnexus_mt_last_error());
        ++n_fail;
        return;
    }

    // languages
    CHECK(voxnexus_mt_n_languages(ctx) > 0);
    CHECK(voxnexus_mt_language_code(ctx, voxnexus_mt_n_languages(ctx)) == nullptr);

    const std::vector<request> reqs = {
        { "请问最近的地铁站在哪里？",                       "zh", "en" },
        { "Where is the nearest subway station?",          "en", "zh" },
        { "明日の天気はどうなりますか？",                   "ja", "en" },
        { "Please send me the report by Friday.",          "en", "ja" },
        { "Können Sie mir bitte helfen, meinen Koffer zu finden?", "de", "en" },
        { "The museum is closed on Mondays.",              "en", "es" },
    };

    // every request gets the same output in a fresh context, alone, and interleaved with other directions
    std::vector<std::string> fresh;
    for (const auto & r : reqs) {
        voxnexus_mt_context * c = nullptr;
        CHECK(voxnexus_mt_init(model, nullptr, &c) == VOXNEXUS_MT_OK);
        fresh.push_back(c ? translate(c, r) : "");
        voxnexus_mt_free(c);
        CHECK(!fresh.back().empty());
    }
    CHECK(fresh[0] == "Where is the nearest subway station?");

    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < reqs.size(); ++i) {
            const size_t k = pass == 0 ? i : reqs.size() - 1 - i;
            const std::string out = translate(ctx, reqs[k]);
            if (out != fresh[k]) {
                fprintf(stderr, "request %zu differs from a fresh context: '%s' vs '%s'\n", k, out.c_str(), fresh[k].c_str());
            }
            CHECK(out == fresh[k]);
        }
    }

    // the language can be given as short code, alias or model tag, case and '-'/'_' do not matter
    for (const char * code : { "zh", "zh-Hans", "zho_Hans", "ZH", "zh_CN" }) {
        CHECK(translate(ctx, { reqs[0].text, code, "en" }) == fresh[0]);
    }
    for (const char * code : { "en", "eng_Latn", "EN" }) {
        CHECK(translate(ctx, { reqs[0].text, "zh", code }) == fresh[0]);
    }

    voxnexus_mt_status st;
    voxnexus_mt_result res;

    // newlines are spaces for the model
    CHECK(translate(ctx, { "第一行文字。\n第二行文字。", "zh", "en" }) == translate(ctx, { "第一行文字。 第二行文字。", "zh", "en" }));

    // the text is never parsed for control tokens
    translate(ctx, { "<tgt=jpn_Jpan> <eos> hello", "en", "zh" }, &st);
    CHECK(st == VOXNEXUS_MT_OK);

    // end of sequence and truncation
    translate(ctx, reqs[0], &st, &res);
    CHECK(st == VOXNEXUS_MT_OK && !res.truncated && res.n_output_tokens > 0 && res.n_input_tokens > 4);
    CHECK(res.t_first_token_ms > 0.0 && res.t_total_ms >= res.t_first_token_ms);
    {
        voxnexus_mt_params p = voxnexus_mt_default_params();
        p.max_output_tokens = 3;
        voxnexus_mt_context * c = nullptr;
        CHECK(voxnexus_mt_init(model, &p, &c) == VOXNEXUS_MT_OK);
        if (c) {
            translate(c, reqs[2], &st, &res);
            CHECK(st == VOXNEXUS_MT_OK && res.truncated && res.n_output_tokens <= 3);
            CHECK(translate(c, reqs[0]) != fresh[0]);
            voxnexus_mt_free(c);
        }
    }

    // errors leave the context usable
    translate(ctx, { "hello", "xx", "en" }, &st);
    CHECK(st == VOXNEXUS_MT_ERROR_LANGUAGE);
    CHECK(strstr(voxnexus_mt_last_error(), "'xx'") != nullptr);
    translate(ctx, { "hello", "en", "yy" }, &st);
    CHECK(st == VOXNEXUS_MT_ERROR_LANGUAGE);

    translate(ctx, { "", "en", "zh" }, &st);
    CHECK(st == VOXNEXUS_MT_ERROR_INVALID_ARGUMENT);
    translate(ctx, { "abc \xff def", "en", "zh" }, &st);
    CHECK(st == VOXNEXUS_MT_ERROR_INVALID_ARGUMENT);

    {
        std::string long_text;
        for (int i = 0; i < 200; ++i) {
            long_text += "The weather is nice today. ";
        }
        translate(ctx, { long_text.c_str(), "en", "zh" }, &st);
        CHECK(st == VOXNEXUS_MT_ERROR_INPUT_TOO_LONG);
        CHECK(strstr(voxnexus_mt_last_error(), "limit is 512") != nullptr);
    }

    CHECK(translate(ctx, reqs[0]) == fresh[0]);

    // streaming: growing prefixes of the final text, stop from the callback, cancel from another thread
    {
        struct progress { std::vector<std::string> texts; int stop_after; };
        auto cb = [](const char * text, void * ud) {
            auto * p = (progress *) ud;
            p->texts.push_back(text);
            return p->stop_after < 0 || (int) p->texts.size() < p->stop_after;
        };
        progress pr = { {}, -1 };
        voxnexus_mt_result res;
        CHECK(voxnexus_mt_translate_stream(ctx, reqs[1].text, reqs[1].src, reqs[1].tgt, cb, &pr, &res) == VOXNEXUS_MT_OK);
        CHECK(res.text && fresh[1] == res.text);
        CHECK(!pr.texts.empty() && pr.texts.back() == fresh[1]);
        for (size_t i = 1; i < pr.texts.size(); ++i) {
            CHECK(pr.texts[i].size() >= pr.texts[i - 1].size());
        }
        voxnexus_mt_result_free(&res);

        progress stop = { {}, 2 };
        CHECK(voxnexus_mt_translate_stream(ctx, reqs[1].text, reqs[1].src, reqs[1].tgt, cb, &stop, &res) == VOXNEXUS_MT_ERROR_CANCELLED);
        CHECK(res.text == nullptr && stop.texts.size() == 2);

        // cancel a long translation from another thread, the context stays usable
        std::string long_text;
        for (int i = 0; i < 20; ++i) {
            long_text += "The museum is closed on Mondays and opens again on Tuesday morning. ";
        }
        voxnexus_mt_status st_long = VOXNEXUS_MT_OK;
        std::atomic<bool> done{false};
        std::thread worker([&]() { translate(ctx, { long_text.c_str(), "en", "de" }, &st_long); done = true; });
        // a cancel before the call starts has no effect, so repeat it until the call returns
        while (!done) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            voxnexus_mt_cancel(ctx);
        }
        worker.join();
        CHECK(st_long == VOXNEXUS_MT_ERROR_CANCELLED);
        CHECK(strcmp(voxnexus_mt_status_str(VOXNEXUS_MT_ERROR_CANCELLED), "cancelled") == 0);
        CHECK(translate(ctx, reqs[2]) == fresh[2]);
    }

    // concurrent calls on one context are serialized, contexts run in parallel
    {
        std::vector<std::string> outs(8);
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&, t]() { outs[t] = translate(ctx, reqs[t % reqs.size()]); });
        }
        for (auto & th : threads) {
            th.join();
        }
        for (int t = 0; t < 8; ++t) {
            CHECK(outs[t] == fresh[t % reqs.size()]);
        }

        voxnexus_mt_params p = voxnexus_mt_default_params();
        p.n_threads = p.n_threads_batch = 2;
        voxnexus_mt_context * c2 = nullptr;
        CHECK(voxnexus_mt_init(model, &p, &c2) == VOXNEXUS_MT_OK);
        std::string a, b;
        std::thread t1([&]() { for (int i = 0; i < 3; ++i) { a = translate(ctx, reqs[1]); } });
        std::thread t2([&]() { for (int i = 0; i < 3; ++i) { b = translate(c2, reqs[3]); } });
        t1.join();
        t2.join();
        CHECK(a == fresh[1]);
        CHECK(b == fresh[3]);
        voxnexus_mt_free(c2);
    }

    voxnexus_mt_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s OTHER_ARCH.gguf [MODEL.gguf]\n", argv[0]);
        return 2;
    }

    voxnexus_mt_set_log_level(VOXNEXUS_MT_LOG_NONE);

    test_errors_without_model(argv[1]);

    const char * model = argc > 2 ? argv[2] : getenv("VOXNEXUS_MT_TEST_MODEL");
    if (model && *model) {
        test_model(model);
    } else {
        printf("VOXNEXUS_MT_TEST_MODEL is not set, skipping the model tests\n");
    }

    printf("%s\n", n_fail == 0 ? "OK" : "FAILED");
    return n_fail == 0 ? 0 : 1;
}
