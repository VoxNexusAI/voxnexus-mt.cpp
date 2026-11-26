#include "voxnexus-mt.h"

#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#if defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif
#endif

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace {

// short codes accepted for the language tags of the model (<src=xxx_Xxxx>, <tgt=xxx_Xxxx>)
// the model tag itself (e.g. "zho_Hans") is always accepted
struct lang_alias {
    const char * code;
    const char * tag;
};

const lang_alias k_lang_aliases[] = {
    { "ace", "ace_Latn" }, { "af", "afr_Latn" }, { "am", "amh_Ethi" }, { "ar", "arb_Arab" }, { "as", "asm_Beng" },
    { "awa", "awa_Deva" }, { "bal", "bal_Arab" }, { "ban", "ban_Latn" }, { "bbc", "bbc_Latn" }, { "be", "bel_Cyrl" },
    { "bew", "bew_Latn" }, { "bg", "bul_Cyrl" }, { "bn", "ben_Beng" }, { "brx", "brx_Deva" }, { "ca", "cat_Latn" },
    { "ceb", "ceb_Latn" }, { "ckb", "ckb_Arab" }, { "cs", "ces_Latn" }, { "cy", "cym_Latn" }, { "da", "dan_Latn" },
    { "de", "deu_Latn" }, { "doi", "doi_Deva" }, { "el", "ell_Grek" }, { "en", "eng_Latn" }, { "eo", "epo_Latn" },
    { "es", "spa_Latn" }, { "et", "est_Latn" }, { "fa", "pes_Arab" }, { "fi", "fin_Latn" }, { "fil", "tgl_Latn" },
    { "fr", "fra_Latn" }, { "ga", "gle_Latn" }, { "gl", "glg_Latn" }, { "gom", "gom_Deva" }, { "gu", "guj_Gujr" },
    { "ha", "hau_Latn" }, { "he", "heb_Hebr" }, { "hi", "hin_Deva" }, { "hi-Latn", "hin_Latn" }, { "hr", "hrv_Latn" },
    { "ht", "hat_Latn" }, { "hu", "hun_Latn" }, { "iba", "iba_Latn" }, { "id", "ind_Latn" }, { "ig", "ibo_Latn" },
    { "is", "isl_Latn" }, { "it", "ita_Latn" }, { "ja", "jpn_Jpan" }, { "ka", "kat_Geor" }, { "km", "khm_Khmr" },
    { "kn", "kan_Knda" }, { "ko", "kor_Hang" }, { "kr", "knc_Arab" }, { "lt", "lit_Latn" }, { "lv", "lvs_Latn" },
    { "mad", "mad_Latn" }, { "mai", "mai_Deva" }, { "mak", "mak_Latn" }, { "min", "min_Latn" }, { "mk", "mkd_Cyrl" },
    { "ml", "mal_Mlym" }, { "mni-Mtei", "mni_Mtei" }, { "mr", "mar_Deva" }, { "ms", "zsm_Latn" }, { "mt", "mlt_Latn" },
    { "mwr", "mwr_Deva" }, { "my", "mya_Mymr" }, { "nb", "nob_Latn" }, { "ne", "npi_Deva" }, { "nl", "nld_Latn" },
    { "om", "gaz_Latn" }, { "or", "ory_Orya" }, { "pa", "pan_Guru" }, { "pl", "pol_Latn" }, { "ps", "pbt_Arab" },
    { "pt", "por_Latn" }, { "ro", "ron_Latn" }, { "ru", "rus_Cyrl" }, { "rw", "kin_Latn" }, { "sa", "san_Deva" },
    { "sat", "sat_Olck" }, { "sd", "snd_Arab" }, { "si", "sin_Sinh" }, { "sk", "slk_Latn" }, { "sl", "slv_Latn" },
    { "so", "som_Latn" }, { "sq", "als_Latn" }, { "sv", "swe_Latn" }, { "sw", "swh_Latn" }, { "ta", "tam_Taml" },
    { "tcy", "tcy_Knda" }, { "te", "tel_Telu" }, { "th", "tha_Thai" }, { "ti", "tir_Ethi" }, { "tiv", "tiv_Latn" },
    { "tr", "tur_Latn" }, { "uk", "ukr_Cyrl" }, { "ur", "urd_Arab" }, { "uz", "uzn_Latn" }, { "vi", "vie_Latn" },
    { "yo", "yor_Latn" }, { "zh-Hans", "zho_Hans" }, { "zh-Hant", "zho_Hant" },
};

// accepted on input only, the listed code stays the one above
const lang_alias k_lang_extra_aliases[] = {
    { "zh", "zho_Hans" }, { "zh-CN", "zho_Hans" }, { "zh-SG", "zho_Hans" },
    { "zh-TW", "zho_Hant" }, { "zh-HK", "zho_Hant" }, { "zh-MO", "zho_Hant" },
    { "tl", "tgl_Latn" }, { "iw", "heb_Hebr" }, { "in", "ind_Latn" },
};

// encoder input: BOS, source tag, target tag and EOS
constexpr int32_t k_n_control_tokens = 4;
constexpr int32_t k_default_max_tokens = 512;

thread_local std::string g_last_error = "";

std::atomic<int> g_log_level{VOXNEXUS_MT_LOG_ERROR};
thread_local int g_log_level_cur = GGML_LOG_LEVEL_INFO; // for GGML_LOG_LEVEL_CONT

void set_error(const char * fmt, ...) {
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    g_last_error = buf;
}

void log_callback(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (level != GGML_LOG_LEVEL_CONT) {
        g_log_level_cur = level;
    }
    int lvl;
    switch (g_log_level_cur) {
        case GGML_LOG_LEVEL_ERROR: lvl = VOXNEXUS_MT_LOG_ERROR; break;
        case GGML_LOG_LEVEL_WARN:  lvl = VOXNEXUS_MT_LOG_WARN;  break;
        case GGML_LOG_LEVEL_INFO:  lvl = VOXNEXUS_MT_LOG_INFO;  break;
        default:                   lvl = VOXNEXUS_MT_LOG_DEBUG; break;
    }
    if (lvl <= g_log_level.load(std::memory_order_relaxed)) {
        fputs(text, stderr);
        fflush(stderr);
    }
}

void log_info(const char * fmt, ...) {
    char buf[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    log_callback(GGML_LOG_LEVEL_INFO, buf, nullptr);
}

// directory of the file that holds this library (the shared library, or the executable it is linked into), "" if unknown
std::string library_dir() {
#if !defined(_WIN32)
    Dl_info info{};
    if (dladdr((const void *) &voxnexus_mt_default_params, &info) && info.dli_fname) {
        const std::string path = info.dli_fname;
        const size_t slash = path.find_last_of('/');
        if (slash != std::string::npos) {
            return path.substr(0, slash);
        }
    }
#endif
    return "";
}

void init_backend_once() {
    static std::once_flag once;
    std::call_once(once, []() {
        llama_log_set(log_callback, nullptr);
        // loads the backends once, from ggml's default search paths: the directory of the executable and the current directory
        llama_backend_init();
        if (ggml_backend_reg_count() == 0) {
            // builds with GGML_BACKEND_DL keep the CPU backend in modules (libggml-cpu-*.so) loaded at run time; also look
            // next to this library and in the bin/ directory beside its lib/ directory (the layout of an installed prefix)
            const std::string dir = library_dir();
            if (!dir.empty()) {
                ggml_backend_load_all_from_path(dir.c_str());
                if (ggml_backend_reg_count() == 0) {
                    ggml_backend_load_all_from_path((dir + "/../bin").c_str());
                }
            }
        }
    });
}

bool equals_ci(const char * a, const char * b) {
    for (; *a && *b; ++a, ++b) {
        char ca = *a == '_' ? '-' : (char) tolower((unsigned char) *a);
        char cb = *b == '_' ? '-' : (char) tolower((unsigned char) *b);
        if (ca != cb) {
            return false;
        }
    }
    return *a == *b;
}

// length of the valid UTF-8 prefix of s
size_t utf8_valid_prefix(const char * s, size_t n) {
    size_t i = 0;
    while (i < n) {
        const unsigned char c = s[i];
        size_t len;
        unsigned char lo = 0x80, hi = 0xbf;
        if (c <= 0x7f)                   { len = 1; }
        else if (c >= 0xc2 && c <= 0xdf) { len = 2; }
        else if (c >= 0xe0 && c <= 0xef) { len = 3; lo = c == 0xe0 ? 0xa0 : 0x80; hi = c == 0xed ? 0x9f : 0xbf; }
        else if (c >= 0xf0 && c <= 0xf4) { len = 4; lo = c == 0xf0 ? 0x90 : 0x80; hi = c == 0xf4 ? 0x8f : 0xbf; }
        else                             { return i; }
        if (i + len > n) {
            return i;
        }
        for (size_t k = 1; k < len; ++k) {
            const unsigned char cc = s[i + k];
            if (cc < (k == 1 ? lo : 0x80) || cc > (k == 1 ? hi : 0xbf)) {
                return i;
            }
        }
        i += len;
    }
    return i;
}

// what a token adds to the output, for keeping the output valid UTF-8 while decoding
struct token_info {
    int16_t byte  = -1;    // value of a byte-fallback token, -1 otherwise
    bool    valid = true;  // the piece is valid UTF-8 on its own (or is a single byte)
    bool    eog   = false;
};

// UTF-8 state of the generated bytes, a byte token may start or continue a multi-byte sequence
struct utf8_state {
    int    remaining = 0;
    int    lo = 0x80;
    int    hi = 0xbf;
    size_t n_tokens = 0;
    size_t n_complete = 0; // number of leading tokens that form complete characters

    bool complete() const { return remaining == 0; }

    bool allows(const token_info & t) const {
        if (!t.valid) {
            return false;
        }
        if (t.eog || t.byte < 0) {
            return complete();
        }
        if (!complete()) {
            return t.byte >= lo && t.byte <= hi;
        }
        return t.byte <= 0x7f || (t.byte >= 0xc2 && t.byte <= 0xf4);
    }

    void append(const token_info & t) {
        if (!complete()) {
            --remaining;
            lo = 0x80;
            hi = 0xbf;
        } else if (t.byte >= 0xc2) {
            remaining = t.byte <= 0xdf ? 1 : (t.byte <= 0xef ? 2 : 3);
            lo = t.byte == 0xe0 ? 0xa0 : (t.byte == 0xf0 ? 0x90 : 0x80);
            hi = t.byte == 0xed ? 0x9f : (t.byte == 0xf4 ? 0x8f : 0xbf);
        }
        ++n_tokens;
        if (complete()) {
            n_complete = n_tokens;
        }
    }
};

struct language {
    std::string code;
    std::string tag;
    llama_token src = LLAMA_TOKEN_NULL;
    llama_token tgt = LLAMA_TOKEN_NULL;
};

double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

char * dup_string(const std::string & s) {
    char * res = (char *) malloc(s.size() + 1);
    if (res) {
        memcpy(res, s.c_str(), s.size() + 1);
    }
    return res;
}

// physical cores the process may run on, SMT siblings share the memory bandwidth that bounds decoding
int32_t n_physical_cores() {
#if defined(__linux__)
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        std::set<std::string> cores;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &mask)) {
                continue;
            }
            const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list";
            FILE * f = fopen(path.c_str(), "r");
            char buf[256] = {0};
            if (!f || !fgets(buf, sizeof(buf), f)) {
                if (f) {
                    fclose(f);
                }
                cores.insert(std::to_string(cpu));
                continue;
            }
            fclose(f);
            cores.insert(buf);
        }
        if (!cores.empty()) {
            return (int32_t) cores.size();
        }
    }
#endif
    const int32_t n_hw = (int32_t) std::max(1u, std::thread::hardware_concurrency());
#if defined(__x86_64__) || defined(_M_X64)
    return std::max(1, n_hw/2);
#else
    return n_hw;
#endif
}

// the CPUs the process may use whose capacity is at least half of the largest one (Linux, e.g. phones)
// empty if the capacities are unknown or equal: there are no slow cores to avoid
// the CPUs the process may use; sched_getaffinity() leaves out CPUs that are paused right now (core control on phones)
static std::vector<int> allowed_cpus() {
    std::vector<int> cpus;
#if defined(__linux__)
    if (FILE * f = fopen("/proc/self/status", "r")) {
        char line[4096];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "Cpus_allowed_list:", 18) != 0) {
                continue;
            }
            for (char * p = line + 18; *p; ) {
                char * end;
                const long a = strtol(p, &end, 10);
                if (end == p) {
                    ++p;
                    continue;
                }
                long b = a;
                if (*end == '-') {
                    p = end + 1;
                    b = strtol(p, &end, 10);
                }
                for (long c = a; c <= b && c < CPU_SETSIZE; ++c) {
                    cpus.push_back((int) c);
                }
                p = end;
            }
            break;
        }
        fclose(f);
    }
#endif
    return cpus;
}

std::vector<int> fast_cpus() {
    std::vector<int> fast;
#if defined(__linux__)
    std::vector<std::pair<int, long>> caps;
    long cap_max = 0;
    for (int cpu : allowed_cpus()) {
        const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/cpu_capacity";
        FILE * f = fopen(path.c_str(), "r");
        long cap = -1;
        if (!f || fscanf(f, "%ld", &cap) != 1) {
            if (f) {
                fclose(f);
            }
            return fast;
        }
        fclose(f);
        caps.emplace_back(cpu, cap);
        cap_max = std::max(cap_max, cap);
    }
    for (const auto & [cpu, cap] : caps) {
        if (2*cap >= cap_max) {
            fast.push_back(cpu);
        }
    }
    if (fast.size() == caps.size()) {
        fast.clear();
    }
#endif
    return fast;
}

// Arm CPUs with dot product instructions decode at the memory bandwidth, without them the decoder is compute bound
static bool arm_has_dotprod() {
#if defined(__aarch64__) && defined(__linux__) && defined(HWCAP_ASIMDDP)
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#else
    return true;
#endif
}

// decoding is bound by the memory bandwidth and scales up to about 16 cores for this model size on servers
// phones with dotprod are fastest with few threads on the big cores: 2 for decoding, 4 for the encoder
// older phones without it are compute bound and use all cores
int32_t default_threads(bool batch, int32_t n_fast) {
#if defined(__aarch64__) || defined(__arm__)
    if (!arm_has_dotprod()) {
        return n_physical_cores();
    }
    return std::min(batch ? 4 : 2, n_fast > 0 ? n_fast : n_physical_cores());
#else
    GGML_UNUSED(batch);
    GGML_UNUSED(n_fast);
    return std::min(16, n_physical_cores());
#endif
}

// limits the calling thread to those of its CPUs that are in cpus and restores the previous affinity on destruction
// a thread the application pinned itself keeps its CPUs
struct affinity_guard {
#if defined(__linux__)
    cpu_set_t saved;
    bool active = false;

    explicit affinity_guard(const std::vector<int> & cpus) {
        if (cpus.empty() || sched_getaffinity(0, sizeof(saved), &saved) != 0) {
            return;
        }
        cpu_set_t mask;
        CPU_ZERO(&mask);
        for (int cpu : cpus) {
            if (CPU_ISSET(cpu, &saved)) {
                CPU_SET(cpu, &mask);
            }
        }
        if (CPU_COUNT(&mask) == 0 || CPU_EQUAL(&mask, &saved)) {
            return;
        }
        active = sched_setaffinity(0, sizeof(mask), &mask) == 0;
    }
    ~affinity_guard() {
        if (active) {
            sched_setaffinity(0, sizeof(saved), &saved);
        }
    }
#else
    explicit affinity_guard(const std::vector<int> &) {}
#endif
};

// first id of the largest finite logit, LLAMA_TOKEN_NULL if there is none
// two passes with independent maxima, the single-pass compare-and-branch loop does not vectorize
llama_token argmax_finite(const float * logits, int32_t n) {
    constexpr int W = 8;
    float m[W];
    std::fill(m, m + W, -INFINITY);
    int32_t i = 0;
    for (; i + W <= n; i += W) {
        for (int k = 0; k < W; ++k) {
            const float v = logits[i + k];
            m[k] = v > m[k] && v < INFINITY ? v : m[k];
        }
    }
    float vmax = -INFINITY;
    for (int k = 0; k < W; ++k) {
        vmax = std::max(vmax, m[k]);
    }
    for (; i < n; ++i) {
        if (logits[i] > vmax && logits[i] < INFINITY) {
            vmax = logits[i];
        }
    }
    if (vmax == -INFINITY) {
        return LLAMA_TOKEN_NULL;
    }
    for (i = 0; i < n; ++i) {
        if (logits[i] == vmax) {
            return i;
        }
    }
    return LLAMA_TOKEN_NULL;
}

} // namespace

struct voxnexus_mt_context {
    voxnexus_mt_params params;

    llama_model   * model = nullptr;
    llama_context * lctx  = nullptr;
    const llama_vocab * vocab = nullptr;

    llama_batch_ext * batch = nullptr;

    std::vector<language> langs;

    std::vector<token_info> tokens;
    std::vector<int32_t>    invalid_at_boundary; // tokens never allowed at a character boundary

    llama_token dec_start = LLAMA_TOKEN_NULL;

    // the computation runs on these CPUs when the device has slow cores (empty: no restriction)
    std::vector<int> cpus;

    // persistent CPU worker threads, released after the context
    ggml_threadpool * tp       = nullptr;
    ggml_threadpool * tp_batch = nullptr;
    decltype(ggml_threadpool_free) * tp_free = nullptr;

    std::mutex mutex;

    // set by voxnexus_mt_cancel, also checked by the graph computation (abort callback)
    std::atomic<bool> cancel{false};

    ~voxnexus_mt_context() {
        llama_batch_ext_free(batch);
        llama_free(lctx);
        if (tp_free) {
            if (tp_batch) {
                tp_free(tp_batch);
            }
            if (tp) {
                tp_free(tp);
            }
        }
        llama_model_free(model);
    }

    const language * find_language(const char * code) const {
        for (const auto & l : langs) {
            if (equals_ci(code, l.code.c_str()) || equals_ci(code, l.tag.c_str())) {
                return &l;
            }
        }
        for (const auto & a : k_lang_extra_aliases) {
            if (equals_ci(code, a.code)) {
                for (const auto & l : langs) {
                    if (l.tag == a.tag) {
                        return &l;
                    }
                }
            }
        }
        return nullptr;
    }

    std::string language_list() const {
        std::string res;
        for (const auto & l : langs) {
            res += res.empty() ? "" : ", ";
            res += l.code;
        }
        return res;
    }

    std::vector<llama_token> tokenize(const std::string & text) const {
        int32_t n = -llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0, false, false);
        std::vector<llama_token> res(std::max(n, 0));
        n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), res.data(), (int32_t) res.size(), false, false);
        res.resize(std::max(n, 0));
        return res;
    }

    std::string detokenize(const std::vector<llama_token> & toks) const {
        if (toks.empty()) {
            return {};
        }
        std::string res(toks.size()*8 + 16, '\0');
        int32_t n = llama_detokenize(vocab, toks.data(), (int32_t) toks.size(), res.data(), (int32_t) res.size(), true, false);
        if (n < 0) {
            res.resize(-n);
            n = llama_detokenize(vocab, toks.data(), (int32_t) toks.size(), res.data(), (int32_t) res.size(), true, false);
        }
        res.resize(std::max(n, 0));
        return res;
    }

    void init_token_info() {
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        tokens.resize(n_vocab);
        std::vector<char> piece(256);
        for (llama_token id = 0; id < n_vocab; ++id) {
            int32_t n = llama_token_to_piece(vocab, id, piece.data(), (int32_t) piece.size(), 0, false);
            if (n < 0) {
                piece.resize(-n);
                n = llama_token_to_piece(vocab, id, piece.data(), (int32_t) piece.size(), 0, false);
            }
            n = std::max(n, 0);
            auto & t = tokens[id];
            t.eog = llama_vocab_is_eog(vocab, id);
            if (llama_vocab_get_attr(vocab, id) & LLAMA_TOKEN_ATTR_BYTE) {
                t.valid = n == 1;
                t.byte  = n == 1 ? (unsigned char) piece[0] : -1;
            } else {
                t.valid = utf8_valid_prefix(piece.data(), n) == (size_t) n;
            }
            if (!utf8_state().allows(t)) {
                invalid_at_boundary.push_back(id);
            }
        }
    }
};

// remove the control markers the model may emit and surrounding white space
static std::string clean_output(std::string s) {
    for (const char * marker : { "[end of text]", "<start_of_turn>", "<end_of_turn>" }) {
        size_t pos;
        while ((pos = s.find(marker)) != std::string::npos) {
            s.erase(pos, strlen(marker));
        }
    }
    size_t pos;
    while ((pos = s.find("<tgt=")) != std::string::npos) {
        const size_t end = s.find('>', pos);
        s.erase(pos, end == std::string::npos ? std::string::npos : end + 1 - pos);
    }
    const char * ws = " \t\n\v\f\r";
    const size_t b = s.find_first_not_of(ws);
    if (b == std::string::npos) {
        return {};
    }
    return s.substr(b, s.find_last_not_of(ws) + 1 - b);
}

struct voxnexus_mt_params voxnexus_mt_default_params(void) {
    voxnexus_mt_params p;
    p.n_threads          = 0;
    p.n_threads_batch    = 0;
    p.n_gpu_layers       = 0;
    p.max_input_tokens   = k_default_max_tokens;
    p.max_output_tokens  = k_default_max_tokens;
    p.repetition_penalty = 1.05f;
    p.poll               = 0;
    p.use_mmap           = true;
    return p;
}

enum voxnexus_mt_status voxnexus_mt_init(
        const char                      * model_path,
        const struct voxnexus_mt_params * params,
        voxnexus_mt_context             ** ctx_out) {
    if (!model_path || !ctx_out) {
        set_error("model_path and ctx must not be NULL");
        return VOXNEXUS_MT_ERROR_INVALID_ARGUMENT;
    }
    *ctx_out = nullptr;

    const voxnexus_mt_params p = params ? *params : voxnexus_mt_default_params();

    if (p.max_input_tokens <= k_n_control_tokens || p.max_output_tokens <= 0 || p.poll < 0 || p.poll > 100 ||
        !std::isfinite(p.repetition_penalty) || p.repetition_penalty <= 0.0f) {
        set_error("invalid parameters: max_input_tokens must be > %d, max_output_tokens > 0, repetition_penalty > 0 and poll 0-100",
                k_n_control_tokens);
        return VOXNEXUS_MT_ERROR_INVALID_ARGUMENT;
    }

    {
        FILE * f = fopen(model_path, "rb");
        if (!f) {
            set_error("cannot open model file '%s': %s", model_path, strerror(errno));
            return VOXNEXUS_MT_ERROR_MODEL_LOAD;
        }
        fclose(f);
    }

    // check the architecture before loading the weights
    {
        gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * gctx = gguf_init_from_file(model_path, gp);
        if (!gctx) {
            set_error("'%s' is not a valid GGUF file", model_path);
            return VOXNEXUS_MT_ERROR_MODEL_LOAD;
        }
        const int64_t kid = gguf_find_key(gctx, "general.architecture");
        const std::string arch = kid >= 0 && gguf_get_kv_type(gctx, kid) == GGUF_TYPE_STRING ? gguf_get_val_str(gctx, kid) : "";
        // files of an early format kept the Hugging Face tensor names
        const bool hf_names = gguf_find_tensor(gctx, "model.encoder.norm.weight") >= 0;
        gguf_free(gctx);
        if (arch != "t5gemma2") {
            set_error("unsupported model architecture '%s', expected 't5gemma2' (encoder-decoder translation model)", arch.c_str());
            return VOXNEXUS_MT_ERROR_MODEL_UNSUPPORTED;
        }
        if (hf_names) {
            set_error("'%s' has Hugging Face tensor names, convert the model again with convert_hf_to_gguf.py", model_path);
            return VOXNEXUS_MT_ERROR_MODEL_UNSUPPORTED;
        }
    }

    init_backend_once();
    if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) == nullptr) {
        set_error("no CPU backend found: this build loads it at run time from the libggml-cpu-*.so files, keep them next to "
                  "libvoxnexus-mt, in the bin/ directory beside its lib/ directory, next to the executable or in the current directory");
        return VOXNEXUS_MT_ERROR_MODEL_LOAD;
    }

    auto * ctx = new voxnexus_mt_context();
    ctx->params = p;

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = p.n_gpu_layers;
    if (!p.use_mmap) {
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    }

    ctx->model = llama_model_load_from_file(model_path, mparams);
    if (!ctx->model) {
        delete ctx;
        set_error("failed to load model '%s' (incompatible or damaged GGUF, see the log for details)", model_path);
        return VOXNEXUS_MT_ERROR_MODEL_LOAD;
    }

    ctx->vocab     = llama_model_get_vocab(ctx->model);
    ctx->dec_start = llama_model_decoder_start_token(ctx->model);

    if (!llama_model_has_encoder(ctx->model) || !llama_model_has_decoder(ctx->model) || ctx->dec_start == LLAMA_TOKEN_NULL ||
        llama_vocab_eos(ctx->vocab) == LLAMA_TOKEN_NULL) {
        delete ctx;
        set_error("the model has no usable encoder-decoder graph or EOS token");
        return VOXNEXUS_MT_ERROR_MODEL_UNSUPPORTED;
    }

    // languages are the <src=...>/<tgt=...> control tokens of the vocabulary
    {
        const int32_t n_vocab = llama_vocab_n_tokens(ctx->vocab);
        std::vector<language> found;
        for (llama_token id = 0; id < n_vocab; ++id) {
            const std::string text = llama_vocab_get_text(ctx->vocab, id);
            const bool is_src = text.rfind("<src=", 0) == 0;
            const bool is_tgt = text.rfind("<tgt=", 0) == 0;
            if ((!is_src && !is_tgt) || text.back() != '>') {
                continue;
            }
            const std::string tag = text.substr(5, text.size() - 6);
            auto it = std::find_if(found.begin(), found.end(), [&](const language & l) { return l.tag == tag; });
            if (it == found.end()) {
                found.push_back({ tag, tag });
                it = found.end() - 1;
            }
            (is_src ? it->src : it->tgt) = id;
        }
        for (auto & l : found) {
            if (l.src == LLAMA_TOKEN_NULL || l.tgt == LLAMA_TOKEN_NULL) {
                continue;
            }
            for (const auto & a : k_lang_aliases) {
                if (l.tag == a.tag) {
                    l.code = a.code;
                    break;
                }
            }
            ctx->langs.push_back(l);
        }
        std::sort(ctx->langs.begin(), ctx->langs.end(), [](const language & a, const language & b) { return a.code < b.code; });
        if (ctx->langs.empty()) {
            delete ctx;
            set_error("the model vocabulary has no language tags (<src=...>, <tgt=...>)");
            return VOXNEXUS_MT_ERROR_MODEL_UNSUPPORTED;
        }
    }

    llama_context_params cparams = llama_context_default_params();
    // n_batch is capped by n_ctx, the decoder only needs max_output_tokens cells
    cparams.n_ctx           = (uint32_t) std::max(p.max_input_tokens, p.max_output_tokens);
    cparams.n_batch         = (uint32_t) p.max_input_tokens;
    cparams.n_ubatch        = (uint32_t) p.max_input_tokens;
    cparams.n_seq_max       = 1;
    // on devices with slow cores (big.LITTLE) the threads stay on the fast cores, unless more threads are requested
    const std::vector<int> fast = fast_cpus();
    cparams.n_threads       = p.n_threads       > 0 ? p.n_threads       : default_threads(false, (int32_t) fast.size());
    cparams.n_threads_batch = p.n_threads_batch > 0 ? p.n_threads_batch : default_threads(true,  (int32_t) fast.size());
    if (std::max(cparams.n_threads, cparams.n_threads_batch) <= (int32_t) fast.size()) {
        ctx->cpus = fast;
    }
    cparams.kv_unified      = false;
    cparams.no_perf         = true;
    cparams.abort_callback      = [](void * data) { return ((std::atomic<bool> *) data)->load(std::memory_order_relaxed); };
    cparams.abort_callback_data = &ctx->cancel;
    if (p.n_gpu_layers == 0) {
        cparams.offload_kqv = false;
        cparams.op_offload  = false;
    }

    ctx->lctx = llama_init_from_model(ctx->model, cparams);
    if (!ctx->lctx) {
        delete ctx;
        set_error("failed to create the inference context (out of memory?)");
        return VOXNEXUS_MT_ERROR_INFERENCE;
    }

    // without OpenMP, ggml starts and joins its worker threads for every graph unless a threadpool is attached
    // the CPU backend can be a dynamically loaded module, so its functions are looked up
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(cpu);
        auto * tp_new = (decltype(ggml_threadpool_new) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
        ctx->tp_free  = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
        if (tp_new && ctx->tp_free) {
            // ggml also binds the creating thread to the mask, restore it afterwards
#if defined(__linux__)
            cpu_set_t saved;
            const bool have_saved = sched_getaffinity(0, sizeof(saved), &saved) == 0;
#endif
            auto make = [&](int32_t n) {
                ggml_threadpool_params tpp = ggml_threadpool_params_default(n);
                tpp.poll = (uint32_t) p.poll;
                for (int cpu : ctx->cpus) {
                    if (cpu < GGML_MAX_N_THREADS) {
                        tpp.cpumask[cpu] = true;
                    }
                }
                return tp_new(&tpp);
            };
            ctx->tp = make(cparams.n_threads);
            if (cparams.n_threads_batch != cparams.n_threads) {
                ctx->tp_batch = make(cparams.n_threads_batch);
            }
#if defined(__linux__)
            if (have_saved) {
                sched_setaffinity(0, sizeof(saved), &saved);
            }
#endif
            if (ctx->tp) {
                llama_attach_threadpool(ctx->lctx, ctx->tp, ctx->tp_batch);
            }
        }
    }

    ctx->batch = llama_batch_ext_init(ctx->lctx);
    ctx->init_token_info();

    log_info("voxnexus_mt_init: %d languages, threads %d (decode) / %d (encoder) on %s, max tokens %d in / %d out\n",
            (int) ctx->langs.size(), cparams.n_threads, cparams.n_threads_batch,
            ctx->cpus.empty() ? "all cores" : (std::to_string(ctx->cpus.size()) + " fast cores").c_str(),
            p.max_input_tokens, p.max_output_tokens);

    *ctx_out = ctx;
    return VOXNEXUS_MT_OK;
}

void voxnexus_mt_free(voxnexus_mt_context * ctx) {
    delete ctx;
}

static enum voxnexus_mt_status translate_impl(
        voxnexus_mt_context           * ctx,
        const char                    * text,
        const char                    * source,
        const char                    * target,
        voxnexus_mt_progress_callback   callback,
        void                          * user_data,
        struct voxnexus_mt_result     * out) {
    if (out) {
        memset(out, 0, sizeof(*out));
    }
    if (!ctx || !text || !source || !target || !out) {
        set_error("ctx, text, source, target and out must not be NULL");
        return VOXNEXUS_MT_ERROR_INVALID_ARGUMENT;
    }

    const auto t_start = std::chrono::steady_clock::now();

    std::lock_guard<std::mutex> lock(ctx->mutex);
    ctx->cancel.store(false);

    // the calling thread computes as well, keep it on the fast cores during the call
    affinity_guard on_fast_cpus(ctx->cpus);

    const size_t n_text = strlen(text);
    if (n_text == 0) {
        set_error("the text is empty");
        return VOXNEXUS_MT_ERROR_INVALID_ARGUMENT;
    }
    if (utf8_valid_prefix(text, n_text) != n_text) {
        set_error("the text is not valid UTF-8 (invalid byte at offset %zu)", utf8_valid_prefix(text, n_text));
        return VOXNEXUS_MT_ERROR_INVALID_ARGUMENT;
    }

    const language * src = ctx->find_language(source);
    const language * tgt = ctx->find_language(target);
    if (!src || !tgt) {
        set_error("unsupported %s language '%s', the model supports: %s",
                !src ? "source" : "target", !src ? source : target, ctx->language_list().c_str());
        return VOXNEXUS_MT_ERROR_LANGUAGE;
    }

    const llama_vocab * vocab = ctx->vocab;
    const auto & p = ctx->params;

    // the model was trained on single-line inputs
    std::string input(text, n_text);
    std::replace(input.begin(), input.end(), '\r', ' ');
    std::replace(input.begin(), input.end(), '\n', ' ');

    // BOS <src=..> <tgt=..> text EOS, the text is never parsed for control tokens
    std::vector<llama_token> prompt;
    if (llama_vocab_get_add_bos(vocab)) {
        prompt.push_back(llama_vocab_bos(vocab));
    }
    prompt.push_back(src->src);
    prompt.push_back(tgt->tgt);
    {
        const auto body = ctx->tokenize(input);
        prompt.insert(prompt.end(), body.begin(), body.end());
    }
    prompt.push_back(llama_vocab_eos(vocab));

    if ((int32_t) prompt.size() > p.max_input_tokens) {
        set_error("the text is %d tokens, the limit is %d (incl. %d control tokens), split it into shorter parts",
                (int32_t) prompt.size(), p.max_input_tokens, k_n_control_tokens);
        return VOXNEXUS_MT_ERROR_INPUT_TOO_LONG;
    }

    llama_memory_clear(llama_get_memory(ctx->lctx), true);

    llama_batch_ext * batch = ctx->batch;

    // the encoder outputs every token
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < (int32_t) prompt.size(); ++i) {
        const llama_pos pos = i;
        const int32_t idx = llama_batch_ext_add_token(batch, 0, prompt[i]);
        if (idx < 0) {
            set_error("the encoder batch is full at token %d (error %d)", i, idx);
            return VOXNEXUS_MT_ERROR_INFERENCE;
        }
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_embd(batch, idx, true);
    }

    if (llama_process(ctx->lctx, LLAMA_PROCESS_TYPE_ENCODE, batch) != 0) {
        if (ctx->cancel.load()) {
            set_error("cancelled");
            return VOXNEXUS_MT_ERROR_CANCELLED;
        }
        set_error("the encoder failed");
        return VOXNEXUS_MT_ERROR_INFERENCE;
    }

    out->n_input_tokens = (int32_t) prompt.size();
    out->t_encode_ms    = ms_since(t_start);

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> generated;
    std::vector<llama_token> seen;
    std::vector<uint8_t>     is_seen(n_vocab, 0);
    utf8_state utf8;

    const auto t_decode = std::chrono::steady_clock::now();

    bool eog = false;
    std::string partial;
    for (int32_t step = 0; step < p.max_output_tokens; ++step) {
        if (ctx->cancel.load()) {
            set_error("cancelled");
            return VOXNEXUS_MT_ERROR_CANCELLED;
        }
        const llama_pos pos = step;
        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, step == 0 ? ctx->dec_start : generated.back());
        if (idx < 0) {
            set_error("cannot add the decoder token (error %d)", idx);
            return VOXNEXUS_MT_ERROR_INFERENCE;
        }
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, true);

        if (llama_process(ctx->lctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            if (ctx->cancel.load()) {
                set_error("cancelled");
                return VOXNEXUS_MT_ERROR_CANCELLED;
            }
            set_error("the decoder failed at step %d", step);
            return VOXNEXUS_MT_ERROR_INFERENCE;
        }

        float * logits = llama_get_logits_ith(ctx->lctx, -1);

        // each generated token is penalized once, independent of its count
        if (p.repetition_penalty != 1.0f) {
            for (llama_token id : seen) {
                logits[id] = logits[id] < 0.0f ? logits[id]*p.repetition_penalty : logits[id]/p.repetition_penalty;
            }
        }

        // keep the output valid UTF-8
        if (utf8.complete()) {
            for (int32_t id : ctx->invalid_at_boundary) {
                logits[id] = -INFINITY;
            }
        } else {
            for (int32_t id = 0; id < n_vocab; ++id) {
                if (!utf8.allows(ctx->tokens[id])) {
                    logits[id] = -INFINITY;
                }
            }
        }

        const llama_token best = argmax_finite(logits, n_vocab);
        if (best == LLAMA_TOKEN_NULL) {
            set_error("no valid token at step %d", step);
            return VOXNEXUS_MT_ERROR_INFERENCE;
        }

        if (ctx->tokens[best].eog) {
            eog = true;
            break;
        }

        generated.push_back(best);
        utf8.append(ctx->tokens[best]);
        if (!is_seen[best]) {
            is_seen[best] = 1;
            seen.push_back(best);
        }

        if (generated.size() == 1) {
            out->t_first_token_ms = ms_since(t_start);
        }

        if (callback && utf8.complete()) {
            std::string cur = clean_output(ctx->detokenize(generated));
            if (cur != partial) {
                partial = std::move(cur);
                if (!callback(partial.c_str(), user_data)) {
                    set_error("stopped by the progress callback");
                    return VOXNEXUS_MT_ERROR_CANCELLED;
                }
            }
        }
    }

    out->t_decode_ms = ms_since(t_decode);
    out->truncated   = !eog;

    // drop a trailing incomplete character
    generated.resize(utf8.n_complete);

    const std::string res = clean_output(ctx->detokenize(generated));

    out->text = dup_string(res);
    if (!out->text) {
        set_error("out of memory");
        return VOXNEXUS_MT_ERROR_INFERENCE;
    }
    out->n_output_tokens = (int32_t) generated.size();
    out->t_total_ms      = ms_since(t_start);
    if (generated.empty()) {
        out->t_first_token_ms = out->t_total_ms;
    }

    return VOXNEXUS_MT_OK;
}

enum voxnexus_mt_status voxnexus_mt_translate(
        voxnexus_mt_context       * ctx,
        const char                * text,
        const char                * source,
        const char                * target,
        struct voxnexus_mt_result * out) {
    return translate_impl(ctx, text, source, target, nullptr, nullptr, out);
}

enum voxnexus_mt_status voxnexus_mt_translate_stream(
        voxnexus_mt_context           * ctx,
        const char                        * text,
        const char                        * source,
        const char                        * target,
        voxnexus_mt_progress_callback   callback,
        void                              * user_data,
        struct voxnexus_mt_result     * out) {
    return translate_impl(ctx, text, source, target, callback, user_data, out);
}

void voxnexus_mt_cancel(voxnexus_mt_context * ctx) {
    if (ctx) {
        ctx->cancel.store(true);
    }
}

void voxnexus_mt_result_free(struct voxnexus_mt_result * res) {
    if (res) {
        free(res->text);
        res->text = nullptr;
    }
}

int32_t voxnexus_mt_n_languages(const voxnexus_mt_context * ctx) {
    return ctx ? (int32_t) ctx->langs.size() : 0;
}

const char * voxnexus_mt_language_code(const voxnexus_mt_context * ctx, int32_t i) {
    return ctx && i >= 0 && i < (int32_t) ctx->langs.size() ? ctx->langs[i].code.c_str() : nullptr;
}

const char * voxnexus_mt_language_model_code(const voxnexus_mt_context * ctx, int32_t i) {
    return ctx && i >= 0 && i < (int32_t) ctx->langs.size() ? ctx->langs[i].tag.c_str() : nullptr;
}

const char * voxnexus_mt_last_error(void) {
    return g_last_error.c_str();
}

const char * voxnexus_mt_version(void) {
    return VOXNEXUS_MT_VERSION;
}

const char * voxnexus_mt_status_str(enum voxnexus_mt_status status) {
    switch (status) {
        case VOXNEXUS_MT_OK:                      return "ok";
        case VOXNEXUS_MT_ERROR_INVALID_ARGUMENT:  return "invalid argument";
        case VOXNEXUS_MT_ERROR_MODEL_LOAD:        return "model load failed";
        case VOXNEXUS_MT_ERROR_MODEL_UNSUPPORTED: return "unsupported model";
        case VOXNEXUS_MT_ERROR_LANGUAGE:          return "unsupported language";
        case VOXNEXUS_MT_ERROR_INPUT_TOO_LONG:    return "input too long";
        case VOXNEXUS_MT_ERROR_INFERENCE:         return "inference failed";
        case VOXNEXUS_MT_ERROR_CANCELLED:         return "cancelled";
    }
    return "unknown status";
}

void voxnexus_mt_set_log_level(enum voxnexus_mt_log_level level) {
    g_log_level.store(level, std::memory_order_relaxed);
    llama_log_set(log_callback, nullptr);
}
