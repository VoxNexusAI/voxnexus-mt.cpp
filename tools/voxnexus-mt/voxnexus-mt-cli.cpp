// command line front-end of voxnexus-mt: the translation goes to stdout, everything else to stderr

#include "voxnexus-mt.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static void print_usage(const char * prog) {
    fprintf(stderr,
        "usage: %s -m MODEL.gguf -s SOURCE -t TARGET [--text TEXT | --file PATH] [options]\n"
        "\n"
        "Translates TEXT, or every line of PATH or of stdin (one output record per input line).\n"
        "\n"
        "  -m,   --model PATH              GGUF translation model (required)\n"
        "  -s,   --source CODE             source language, e.g. zh, en, ja (required)\n"
        "  -t,   --target CODE             target language (required)\n"
        "        --text TEXT               text to translate\n"
        "  -f,   --file PATH               translate the lines of a UTF-8 text file\n"
        "        --list-languages          print the languages of the model and exit\n"
        "  -th,  --threads N               decoder threads (default: auto)\n"
        "  -tb,  --threads-batch N         encoder threads (default: auto)\n"
        "  -ngl, --n-gpu-layers N          layers to offload to the GPU, -1 for all (default: 0)\n"
        "        --max-input-tokens N      encoder capacity (default: 512)\n"
        "        --max-output-tokens N     generation limit (default: 512)\n"
        "        --repetition-penalty F    > 1.0 discourages repeats (default: 1.0, off)\n"
        "        --output-nul              terminate each translation with a NUL byte\n"
        "        --stats                   print token counts and timings to stderr\n"
        "  -v,   --verbose                 print the llama.cpp log\n"
        "        --version                 print the library version and exit\n"
        "  -h,   --help                    show this help\n"
        "\n"
        "exit status: 0 success, 1 translation error, 2 invalid command line\n",
        prog);
}

static bool parse_int(const char * s, int32_t & out) {
    char * end = nullptr;
    const long v = strtol(s, &end, 10);
    if (end == s || *end != '\0') {
        return false;
    }
    out = (int32_t) v;
    return true;
}

static bool parse_float(const char * s, float & out) {
    char * end = nullptr;
    out = strtof(s, &end);
    return end != s && *end == '\0';
}

static void write_translation(const char * text, bool output_nul) {
    fputs(text, stdout);
    fputc(output_nul ? '\0' : '\n', stdout);
    fflush(stdout);
}

static int translate_one(voxnexus_mt_context * ctx, const std::string & text, const std::string & src, const std::string & tgt, bool stats, bool output_nul) {
    voxnexus_mt_result res;
    const voxnexus_mt_status st = voxnexus_mt_translate(ctx, text.c_str(), src.c_str(), tgt.c_str(), &res);
    if (st != VOXNEXUS_MT_OK) {
        fprintf(stderr, "error: %s: %s\n", voxnexus_mt_status_str(st), voxnexus_mt_last_error());
        return 1;
    }
    write_translation(res.text, output_nul);
    if (stats) {
        fprintf(stderr, "stats: input %d tokens, output %d tokens%s, encode %.1f ms, first token %.1f ms, decode %.1f ms (%.1f tokens/s), total %.1f ms\n",
                res.n_input_tokens, res.n_output_tokens, res.truncated ? " (truncated)" : "",
                res.t_encode_ms, res.t_first_token_ms, res.t_decode_ms,
                res.t_decode_ms > 0 ? 1000.0*res.n_output_tokens/res.t_decode_ms : 0.0, res.t_total_ms);
    }
    if (res.truncated) {
        fprintf(stderr, "warning: the translation reached --max-output-tokens and may be incomplete\n");
    }
    voxnexus_mt_result_free(&res);
    return 0;
}

int main(int argc, char ** argv) {
    std::string model, src, tgt, text, file;
    bool has_text = false;
    bool list_languages = false;
    bool stats = false;
    bool output_nul = false;
    bool verbose = false;

    voxnexus_mt_params params = voxnexus_mt_default_params();

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: missing value for %s\n", arg.c_str());
                exit(2);
            }
            return argv[++i];
        };
        auto next_int = [&](int32_t & out) {
            const char * v = next();
            if (!parse_int(v, out)) {
                fprintf(stderr, "error: invalid integer '%s' for %s\n", v, arg.c_str());
                exit(2);
            }
        };

        if      (arg == "-m" || arg == "--model")  { model = next(); }
        else if (arg == "-s" || arg == "--source") { src = next(); }
        else if (arg == "-t" || arg == "--target") { tgt = next(); }
        else if (arg == "--text")                  { text = next(); has_text = true; }
        else if (arg == "-f" || arg == "--file")   { file = next(); }
        else if (arg == "--list-languages")        { list_languages = true; }
        else if (arg == "-th" || arg == "--threads")        { next_int(params.n_threads); }
        else if (arg == "-tb" || arg == "--threads-batch")  { next_int(params.n_threads_batch); }
        else if (arg == "-ngl" || arg == "--n-gpu-layers")  { next_int(params.n_gpu_layers); }
        else if (arg == "--max-input-tokens")      { next_int(params.max_input_tokens); }
        else if (arg == "--max-output-tokens")     { next_int(params.max_output_tokens); }
        else if (arg == "--repetition-penalty") {
            const char * v = next();
            if (!parse_float(v, params.repetition_penalty)) {
                fprintf(stderr, "error: invalid number '%s' for %s\n", v, arg.c_str());
                return 2;
            }
        }
        else if (arg == "--output-nul")            { output_nul = true; }
        else if (arg == "--stats")                 { stats = true; }
        else if (arg == "-v" || arg == "--verbose") { verbose = true; }
        else if (arg == "-h" || arg == "--help")   { print_usage(argv[0]); return 0; }
        else if (arg == "--version")               { printf("voxnexus-mt %s\n", voxnexus_mt_version()); return 0; }
        else {
            fprintf(stderr, "error: unknown argument '%s', see --help\n", arg.c_str());
            return 2;
        }
    }

    if (model.empty() || (!list_languages && (src.empty() || tgt.empty()))) {
        print_usage(argv[0]);
        fprintf(stderr, "\nerror: --model, --source and --target are required\n");
        return 2;
    }
    if (has_text && !file.empty()) {
        fprintf(stderr, "error: use either --text or --file\n");
        return 2;
    }

#ifdef _WIN32
    if (output_nul && !list_languages && _setmode(_fileno(stdout), _O_BINARY) == -1) {
        perror("error: cannot set stdout to binary mode");
        return 1;
    }
#endif

    voxnexus_mt_set_log_level(verbose ? VOXNEXUS_MT_LOG_DEBUG : VOXNEXUS_MT_LOG_ERROR);

    voxnexus_mt_context * ctx = nullptr;
    const voxnexus_mt_status st = voxnexus_mt_init(model.c_str(), &params, &ctx);
    if (st != VOXNEXUS_MT_OK) {
        fprintf(stderr, "error: %s: %s\n", voxnexus_mt_status_str(st), voxnexus_mt_last_error());
        return st == VOXNEXUS_MT_ERROR_INVALID_ARGUMENT ? 2 : 1;
    }

    int ret = 0;

    if (list_languages) {
        for (int32_t i = 0; i < voxnexus_mt_n_languages(ctx); ++i) {
            printf("%-10s %s\n", voxnexus_mt_language_code(ctx, i), voxnexus_mt_language_model_code(ctx, i));
        }
    } else if (has_text) {
        ret = translate_one(ctx, text, src, tgt, stats, output_nul);
    } else {
        std::ifstream fin;
        if (!file.empty()) {
            fin.open(file, std::ios::binary);
            if (!fin) {
                fprintf(stderr, "error: cannot open '%s'\n", file.c_str());
                voxnexus_mt_free(ctx);
                return 2;
            }
        }
        std::istream & in = file.empty() ? std::cin : fin;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.find_first_not_of(" \t") == std::string::npos) {
                write_translation("", output_nul);
                continue;
            }
            if (translate_one(ctx, line, src, tgt, stats, output_nul) != 0) {
                write_translation("", output_nul);
                ret = 1;
            }
        }
    }

    voxnexus_mt_free(ctx);
    return ret;
}
