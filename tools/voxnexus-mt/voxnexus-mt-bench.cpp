// latency benchmark of voxnexus-mt through its public API
//
// input: a TSV file with one request per line: id, source, target, text ("\n" in the text stands for a newline)

#include "voxnexus-mt.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

struct request {
    std::string id, src, tgt, text;
};

struct sample {
    double total, encode, first, decode;
    int    n_in, n_out;
};

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double peak_rss_mib() {
#if defined(__linux__)
    rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss/1024.0;
#elif defined(__APPLE__)
    rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss/(1024.0*1024.0);
#else
    return 0.0;
#endif
}

// current anonymous and file-backed resident memory, from /proc/self/status
static std::string rss_breakdown() {
#if defined(__linux__)
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) {
        return "";
    }
    char line[256];
    long anon = -1, file = -1;
    while (fgets(line, sizeof(line), f)) {
        sscanf(line, "RssAnon: %ld kB", &anon);
        sscanf(line, "RssFile: %ld kB", &file);
    }
    fclose(f);
    char buf[128];
    snprintf(buf, sizeof(buf), " (anonymous %.1f MiB, file-backed %.1f MiB)", anon/1024.0, file/1024.0);
    return buf;
#else
    return "";
#endif
}

static void drop_file_cache(const char * path) {
#if defined(__linux__)
    const int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        fdatasync(fd);
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
#else
    (void) path;
    fprintf(stderr, "warning: --cold is only supported on Linux\n");
#endif
}

static double median(std::vector<double> v) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n/2] : 0.5*(v[n/2 - 1] + v[n/2]);
}

static std::string json_str(const std::string & s) {
    std::string r = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"':  r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\n': r += "\\n";  break;
            case '\r': r += "\\r";  break;
            case '\t': r += "\\t";  break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof(b), "\\u%04x", c);
                    r += b;
                } else {
                    r += (char) c;
                }
        }
    }
    return r + "\"";
}

static void usage(const char * prog) {
    fprintf(stderr,
        "usage: %s -m MODEL.gguf -i REQUESTS.tsv [options]\n"
        "\n"
        "  -m,  --model PATH         GGUF translation model\n"
        "  -i,  --input PATH         TSV: id, source, target, text\n"
        "  -r,  --repeat N           warm runs per request (default: 5)\n"
        "  -th, --threads N          decoder threads (default: auto)\n"
        "  -tb, --threads-batch N    encoder threads (default: auto)\n"
        "  -ngl, --n-gpu-layers N    layers to offload to the GPU (default: 0)\n"
        "       --repetition-penalty F\n"
        "       --cold               drop the model file from the page cache before loading (Linux)\n"
        "       --no-mmap            read the model instead of memory-mapping it\n"
        "       --poll N             busy-wait level 0-100 of idle CPU worker threads (default: 0)\n"
        "  -o,  --output PATH        write the translations and timings as JSONL\n",
        prog);
}

int main(int argc, char ** argv) {
    std::string model, input, output;
    int repeat = 5;
    bool cold = false;
    voxnexus_mt_params params = voxnexus_mt_default_params();

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: missing value for %s\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if      (a == "-m"  || a == "--model")          { model = next(); }
        else if (a == "-i"  || a == "--input")          { input = next(); }
        else if (a == "-o"  || a == "--output")         { output = next(); }
        else if (a == "-r"  || a == "--repeat")         { repeat = std::max(1, atoi(next())); }
        else if (a == "-th" || a == "--threads")        { params.n_threads = atoi(next()); }
        else if (a == "-tb" || a == "--threads-batch")  { params.n_threads_batch = atoi(next()); }
        else if (a == "-ngl" || a == "--n-gpu-layers")  { params.n_gpu_layers = atoi(next()); }
        else if (a == "--repetition-penalty")           { params.repetition_penalty = (float) atof(next()); }
        else if (a == "--cold")                         { cold = true; }
        else if (a == "--no-mmap")                      { params.use_mmap = false; }
        else if (a == "--poll")                         { params.poll = atoi(next()); }
        else { usage(argv[0]); return 2; }
    }
    if (model.empty() || input.empty()) {
        usage(argv[0]);
        return 2;
    }

    std::vector<request> reqs;
    {
        std::ifstream f(input);
        if (!f) {
            fprintf(stderr, "error: cannot open '%s'\n", input.c_str());
            return 2;
        }
        std::string line;
        while (std::getline(f, line)) {
            std::vector<std::string> cols;
            std::stringstream ss(line);
            std::string c;
            while (std::getline(ss, c, '\t')) {
                cols.push_back(c);
            }
            if (cols.size() != 4 || cols[0].empty() || cols[0][0] == '#') {
                continue;
            }
            std::string text;
            for (size_t k = 0; k < cols[3].size(); ++k) {
                if (cols[3][k] == '\\' && k + 1 < cols[3].size() && cols[3][k + 1] == 'n') {
                    text += '\n';
                    ++k;
                } else {
                    text += cols[3][k];
                }
            }
            reqs.push_back({ cols[0], cols[1], cols[2], text });
        }
    }
    if (reqs.empty()) {
        fprintf(stderr, "error: no requests in '%s'\n", input.c_str());
        return 2;
    }

    voxnexus_mt_set_log_level(VOXNEXUS_MT_LOG_ERROR);

    if (cold) {
        drop_file_cache(model.c_str());
    }

    const double t0 = now_ms();
    voxnexus_mt_context * ctx = nullptr;
    voxnexus_mt_status st = voxnexus_mt_init(model.c_str(), &params, &ctx);
    const double t_load = now_ms() - t0;
    if (st != VOXNEXUS_MT_OK) {
        fprintf(stderr, "error: %s: %s\n", voxnexus_mt_status_str(st), voxnexus_mt_last_error());
        return 1;
    }
    const double rss_load = peak_rss_mib();
    const std::string rss_load_parts = rss_breakdown();

    FILE * fout = output.empty() ? nullptr : fopen(output.c_str(), "w");

    std::vector<sample> first;
    std::vector<std::vector<sample>> warm(reqs.size());

    // pass 0 is the first call of every request, the following passes are warm
    for (int pass = 0; pass <= repeat; ++pass) {
        for (size_t k = 0; k < reqs.size(); ++k) {
            const auto & r = reqs[k];
            voxnexus_mt_result res;
            st = voxnexus_mt_translate(ctx, r.text.c_str(), r.src.c_str(), r.tgt.c_str(), &res);
            if (st != VOXNEXUS_MT_OK) {
                fprintf(stderr, "error: %s: %s: %s\n", r.id.c_str(), voxnexus_mt_status_str(st), voxnexus_mt_last_error());
                voxnexus_mt_free(ctx);
                return 1;
            }
            const sample s = { res.t_total_ms, res.t_encode_ms, res.t_first_token_ms, res.t_decode_ms, res.n_input_tokens, res.n_output_tokens };
            (pass == 0 ? first : warm[k]).push_back(s);
            if (fout) {
                fprintf(fout, "{\"id\":%s,\"pass\":%d,\"text\":%s,\"n_in\":%d,\"n_out\":%d,\"truncated\":%s,"
                        "\"total_ms\":%.3f,\"encode_ms\":%.3f,\"first_token_ms\":%.3f,\"decode_ms\":%.3f}\n",
                        json_str(r.id).c_str(), pass, json_str(res.text).c_str(), res.n_input_tokens, res.n_output_tokens,
                        res.truncated ? "true" : "false", res.t_total_ms, res.t_encode_ms, res.t_first_token_ms, res.t_decode_ms);
            }
            voxnexus_mt_result_free(&res);
        }
    }
    if (fout) {
        fclose(fout);
    }

    printf("| %-16s | %4s | %4s | %9s | %9s | %9s | %9s | %9s | %10s | %10s |\n",
            "id", "in", "out", "first ms", "total ms", "ttft ms", "encode ms", "decode ms", "prefill t/s", "decode t/s");
    printf("|------------------|------|------|-----------|-----------|-----------|-----------|-----------|------------|------------|\n");

    std::vector<double> all_total, all_first_call, all_ttft;
    double sum_in = 0, sum_out = 0, sum_enc = 0, sum_dec = 0;
    for (size_t k = 0; k < reqs.size(); ++k) {
        std::vector<double> tot, enc, ttft, dec;
        for (const auto & s : warm[k]) {
            tot.push_back(s.total);
            enc.push_back(s.encode);
            ttft.push_back(s.first);
            dec.push_back(s.decode);
        }
        const auto & s0 = warm[k][0];
        const double m_enc = median(enc), m_dec = median(dec);
        // decode steps include the step that produces the end of sequence
        const int steps = s0.n_out + 1;
        printf("| %-16.16s | %4d | %4d | %9.1f | %9.1f | %9.1f | %9.1f | %9.1f | %10.0f | %10.1f |\n",
                reqs[k].id.c_str(), s0.n_in, s0.n_out, first[k].total, median(tot), median(ttft), m_enc, m_dec,
                m_enc > 0 ? 1000.0*s0.n_in/m_enc : 0.0, m_dec > 0 ? 1000.0*steps/m_dec : 0.0);
        all_total.push_back(median(tot));
        all_ttft.push_back(median(ttft));
        all_first_call.push_back(first[k].total);
        sum_in += s0.n_in; sum_out += steps; sum_enc += m_enc; sum_dec += m_dec;
    }

    double sum_total = 0;
    for (double v : all_total) {
        sum_total += v;
    }

    printf("\n");
    printf("requests: %zu, warm runs per request: %d, threads: %d/%d (decode/encode, 0 = auto)\n",
            reqs.size(), repeat, params.n_threads, params.n_threads_batch);
    printf("model load: %.1f ms%s, peak RSS after load: %.1f MiB%s\n", t_load, cold ? " (cold page cache)" : "", rss_load, rss_load_parts.c_str());
    printf("peak RSS at end: %.1f MiB%s\n", peak_rss_mib(), rss_breakdown().c_str());
    printf("first call of the first request: %.1f ms\n", first[0].total);
    printf("warm total: sum %.1f ms, median request %.1f ms, median ttft %.1f ms\n", sum_total, median(all_total), median(all_ttft));
    printf("prefill: %.0f tokens/s, decode: %.1f tokens/s (aggregated over the requests)\n",
            sum_enc > 0 ? 1000.0*sum_in/sum_enc : 0.0, sum_dec > 0 ? 1000.0*sum_out/sum_dec : 0.0);

    voxnexus_mt_free(ctx);
    return 0;
}
