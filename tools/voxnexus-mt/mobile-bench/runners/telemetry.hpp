// measurement helpers shared by the benchmark runners (Linux and Android only)
#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <dirent.h>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

using json       = nlohmann::json;
using bench_clock = std::chrono::steady_clock;

// format of the JSON rows written by every runner
static const int BENCH_SCHEMA_VERSION = 2;

// generation limit and default request deadline, the same for every runner
static const int BENCH_MAX_OUTPUT_TOKENS = 512;
static const int BENCH_DEFAULT_TIMEOUT_MS = 180000;

// a timed call starts only when the frequency cap of the bench core is at least this share of its hardware maximum
static const double BENCH_COOL_MIN_CAP = 0.95;

inline double ms_since(bench_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(bench_clock::now() - t).count();
}

// per-request deadline from the case, 1 s to 30 min
inline int request_timeout_ms(const json & c) {
    if (!c.contains("request_timeout_ms")) {
        return BENCH_DEFAULT_TIMEOUT_MS;
    }
    const auto & v = c.at("request_timeout_ms");
    if (!v.is_number_integer()) {
        throw std::runtime_error("request_timeout_ms must be an integer");
    }
    const long long t = v.get<long long>();
    if (t < 1000 || t > 1800000) {
        throw std::runtime_error("request_timeout_ms outside 1000..1800000");
    }
    return (int) t;
}

inline std::string hex_text(const std::string & s) {
    std::ostringstream o;
    for (unsigned char c : s) {
        o << std::hex << std::setw(2) << std::setfill('0') << (unsigned) c;
    }
    return o.str();
}

// rows of MT_BENCH_STREAM (see stream_enabled): the start of a measured call and a piece of its output
inline void stream_start(int run) {
    std::cout << json{ { "kind", "start" }, { "run", run } }.dump() << std::endl;
}

// replace: bytes is the whole output so far instead of its new part
inline void stream_piece(int run, double t_ms, const std::string & bytes, bool replace = false) {
    json row = { { "kind", "token" }, { "run", run }, { "t_ms", t_ms }, { "text_hex", hex_text(bytes) } };
    if (replace) {
        row["replace"] = true;
    }
    std::cout << row.dump() << std::endl;
}

// binds every thread of the process to the CPUs core..last (apply) and checks that each thread can run on some of these
// CPUs and on no other; one CPU (last == core), or a cluster of identical CPUs for phones whose kernel pauses single idle
// cores (sched_getaffinity leaves out paused CPUs, so a thread bound to a cluster may report a part of it)
// core < 0: no binding, always true
inline bool bind_core(int core, int last, bool apply) {
    if (core < 0) {
        return true;
    }
    if (last < core || last >= CPU_SETSIZE) {
        return false;
    }
    DIR * d = opendir("/proc/self/task");
    if (!d) {
        return false;
    }
    cpu_set_t wanted;
    CPU_ZERO(&wanted);
    for (int c = core; c <= last; ++c) {
        CPU_SET(c, &wanted);
    }
    bool ok = true;
    while (dirent * e = readdir(d)) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9') {
            continue;
        }
        const int tid = atoi(e->d_name);
        if (apply && sched_setaffinity(tid, sizeof(wanted), &wanted) != 0) {
            ok = false;
        }
        cpu_set_t actual;
        if (sched_getaffinity(tid, sizeof(actual), &actual) != 0) {
            ok = false;
            continue;
        }
        int n = 0;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &actual) != 0) {
                ++n;
                if (c < core || c > last) {
                    ok = false;
                }
            }
        }
        if (n == 0) {
            ok = false;
        }
    }
    closedir(d);
    return ok;
}

// Android thermal status (0 = none, 1 = light, ...), -1 if not available
inline int thermal_status() {
#if defined(__ANDROID__)
    void * lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        return -1;
    }
    auto acquire = (void * (*)()) dlsym(lib, "AThermal_acquireManager");
    auto status  = (int (*)(void *)) dlsym(lib, "AThermal_getCurrentThermalStatus");
    auto release = (void (*)(void *)) dlsym(lib, "AThermal_releaseManager");
    int s = -1;
    if (acquire && status && release) {
        if (void * m = acquire()) {
            s = status(m);
            release(m);
        }
    }
    dlclose(lib);
    return s;
#else
    return -1;
#endif
}

inline long cpufreq_khz(int core, const char * name) {
    if (core < 0) {
        return -1;
    }
    std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(core) + "/cpufreq/" + name);
    long v = -1;
    return (f >> v) ? v : -1;
}

// frequency cap of a CPU (scaling_max_freq, kHz), lowered by the kernel when the phone throttles; -1 if not readable
inline long core_max_freq_khz(int core) {
    return cpufreq_khz(core, "scaling_max_freq");
}

struct cool_result {
    double waited_ms = 0;
    bool   capped    = false; // the limit passed before the core was cool
};

// cool-down gate before a call: waits until the Android thermal status is none (0) and the frequency cap of the core is
// at least BENCH_COOL_MIN_CAP of its hardware maximum (cpuinfo_max_freq), polling every 500 ms, at most limit_ms
// without it, the heat of the previous calls lowers the cap, and long calls are measured on a slower core than short ones
inline cool_result cool_gate(int core, int limit_ms) {
    cool_result r;
    if (core < 0 || limit_ms <= 0) {
        return r;
    }
    const long hw_max = cpufreq_khz(core, "cpuinfo_max_freq");
    const auto t0     = bench_clock::now();
    while (true) {
        const long cap   = core_max_freq_khz(core);
        const bool cool  = thermal_status() <= 0 && (hw_max <= 0 || cap < 0 || cap >= BENCH_COOL_MIN_CAP*hw_max);
        r.waited_ms = ms_since(t0);
        if (cool) {
            return r;
        }
        if (r.waited_ms >= limit_ms) {
            r.capped = true;
            return r;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
}

// length of the longest prefix of s made of complete UTF-8 characters, throws on invalid UTF-8
inline size_t utf8_prefix(const std::string & s) {
    size_t at = 0;
    while (at < s.size()) {
        const unsigned char c = (unsigned char) s[at];
        size_t n = 0;
        if (c < 0x80) {
            n = 1;
        } else if (c >= 0xc2 && c <= 0xdf) {
            n = 2;
        } else if (c >= 0xe0 && c <= 0xef) {
            n = 3;
        } else if (c >= 0xf0 && c <= 0xf4) {
            n = 4;
        } else {
            throw std::runtime_error("invalid UTF-8 lead byte");
        }
        if (at + n > s.size()) {
            break;
        }
        for (size_t j = 1; j < n; ++j) {
            if ((((unsigned char) s[at + j]) & 0xc0) != 0x80) {
                throw std::runtime_error("invalid UTF-8 continuation byte");
            }
        }
        if (n >= 3) {
            const unsigned char b = (unsigned char) s[at + 1];
            if ((c == 0xe0 && b < 0xa0) || (c == 0xed && b >= 0xa0) || (c == 0xf0 && b < 0x90) || (c == 0xf4 && b >= 0x90)) {
                throw std::runtime_error("invalid UTF-8 scalar value");
            }
        }
        at += n;
    }
    return at;
}

// samples Rss, Pss and SwapPss of the process from /proc/self/smaps_rollup every 20 ms in a background thread
// the thread inherits the bound CPU, so memory runs are kept separate from speed runs
struct memory_sampler {
    std::atomic<bool>   active{false};
    std::thread         worker;
    std::vector<long>   rss, pss, swap;
    std::vector<double> at;
    int                 errors = 0;
    bench_clock::time_point started;

    void read() {
        std::ifstream f("/proc/self/smaps_rollup");
        std::string line, key;
        long r = -1, p = -1, s = -1, v = 0;
        while (std::getline(f, line)) {
            std::istringstream in(line);
            if (!(in >> key >> v)) {
                continue;
            }
            if (key == "Rss:") {
                r = v;
            } else if (key == "Pss:") {
                p = v;
            } else if (key == "SwapPss:") {
                s = v;
            }
        }
        if (r < 0 || p < 0) {
            ++errors;
            return;
        }
        rss.push_back(r);
        pss.push_back(p);
        swap.push_back(s);
        at.push_back(ms_since(started));
    }

    void start() {
        started = bench_clock::now();
        active  = true;
        worker  = std::thread([this] {
            while (active) {
                read();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            read();
        });
    }

    void stop() {
        active = false;
        if (worker.joinable()) {
            worker.join();
        }
    }

    ~memory_sampler() { stop(); }

    json result() {
        stop();
        rusage u{};
        getrusage(RUSAGE_SELF, &u);
        json r = { { "samples", rss.size() }, { "read_errors", errors }, { "vmhwm_kb", u.ru_maxrss } };
        if (rss.empty()) {
            return r;
        }
        double gap = 0;
        for (size_t i = 1; i < at.size(); ++i) {
            gap = std::max(gap, at[i] - at[i - 1]);
        }
        std::sort(rss.begin(), rss.end());
        std::sort(pss.begin(), pss.end());
        const size_t p90 = (rss.size()*9 + 9)/10 - 1;
        r["rss_peak_kb"]      = rss.back();
        r["pss_peak_kb"]      = pss.back();
        r["rss_p50_kb"]       = rss[rss.size()/2];
        r["pss_p50_kb"]       = pss[pss.size()/2];
        r["rss_p90_kb"]       = rss[p90];
        r["pss_p90_kb"]       = pss[p90];
        r["swap_pss_peak_kb"] = *std::max_element(swap.begin(), swap.end());
        r["max_gap_ms"]       = gap;
        r["mean_gap_ms"]      = at.size() > 1 ? (at.back() - at.front())/(at.size() - 1) : 0.0;
        return r;
    }
};

// common header of a run row; the runner adds its timings, tokens and text
struct run_context {
    int  core       = -1;
    int  core_last  = -1;
    int  threads    = 1;
    int  run        = 0;
    bool warmup     = false;
    int  thermal_before = -1;
    int  cpu_start  = -1;
    long max_freq_before = -1;
    cool_result cool;
};

inline json run_row(const json & c, const run_context & rc, int timeout_ms) {
    return json{
        { "kind", "run" }, { "schema", BENCH_SCHEMA_VERSION }, { "case_id", c.at("id") }, { "run", rc.run }, { "warmup", rc.warmup },
        { "threads", { rc.threads, rc.threads } }, { "poll", 0 }, { "thermal", { rc.thermal_before, thermal_status() } },
        { "selected_cpu", rc.core }, { "selected_cpu_last", rc.core_last }, { "cpu_start", rc.cpu_start }, { "cpu_end", sched_getcpu() },
        { "affinity_verified", bind_core(rc.core, rc.core_last, false) }, { "request_timeout_ms", timeout_ms },
        { "max_freq_khz", { rc.max_freq_before, core_max_freq_khz(rc.core) } },
        { "cool_wait_ms", rc.cool.waited_ms }, { "cool_capped", rc.cool.capped },
    };
}

// status of a finished request: stopped at the end-of-sequence token with non-empty valid UTF-8 text
inline const char * run_status(bool eos, const std::string & text) {
    if (!eos) {
        return "max_tokens";
    }
    if (utf8_prefix(text) != text.size()) {
        return "invalid_utf8";
    }
    return text.empty() ? "empty" : "ok";
}

// parses the common command line MODEL CASE_JSON CPU MODE ROUNDS THREADS [COOL_WAIT_S]
// CPU: one CPU (N), a cluster of identical CPUs that share one frequency policy (N-M), or -1 for no binding; the frequency
// cap is read from the first CPU
// COOL_WAIT_S > 0: the cool-down gate runs before every call (warm-up and measured), for at most that many seconds
struct runner_args {
    std::string model, cases_path, mode;
    int  core = -1, core_last = -1, rounds = 6, threads = 1;
    bool memory = false;
    int  warmups = 2;
    int  cool_wait_ms = 0;
};

inline runner_args parse_runner_args(int argc, char ** argv) {
    if (argc != 7 && argc != 8) {
        throw std::invalid_argument("usage: MODEL CASE_JSON CPU MODE(speed|memory) ROUNDS THREADS [COOL_WAIT_S]");
    }
    runner_args a;
    a.model      = argv[1];
    a.cases_path = argv[2];
    const std::string cpu = argv[3];
    const size_t dash = cpu.find('-', 1);
    a.core       = std::stoi(cpu.substr(0, dash));
    a.core_last  = dash == std::string::npos ? a.core : std::stoi(cpu.substr(dash + 1));
    if (a.core >= 0 && a.core_last < a.core) {
        throw std::invalid_argument("CPU must be N or N-M with M >= N");
    }
    a.mode       = argv[4];
    a.rounds     = std::stoi(argv[5]);
    a.threads    = std::stoi(argv[6]);
    if (a.mode != "speed" && a.mode != "memory") {
        throw std::invalid_argument("MODE must be speed or memory");
    }
    if (a.rounds < 1 || a.threads < 1) {
        throw std::invalid_argument("ROUNDS and THREADS must be at least 1");
    }
    if (a.core >= 0 && a.threads != 1) {
        throw std::invalid_argument("a bound CPU requires THREADS = 1");
    }
    a.memory = a.mode == "memory";
    if (argc == 8) {
        const int s = std::stoi(argv[7]);
        if (s < 0 || s > 1800) {
            throw std::invalid_argument("COOL_WAIT_S outside 0..1800");
        }
        a.cool_wait_ms = 1000*s;
    }
    return a;
}

// header of call `run`: passes the cool-down gate, then records the state at the start of the call
inline run_context begin_call(const runner_args & a, int run) {
    run_context rc;
    rc.cool            = cool_gate(a.core, a.cool_wait_ms);
    rc.core            = a.core;
    rc.core_last       = a.core_last;
    rc.threads         = a.threads;
    rc.run             = run;
    rc.warmup          = run < a.warmups;
    rc.thermal_before  = thermal_status();
    rc.cpu_start       = sched_getcpu();
    rc.max_freq_before = core_max_freq_khz(a.core);
    return rc;
}

// MT_BENCH_STREAM=1: measured calls also write a "start" row just before the request clock starts and a "token" row for
// every piece of output (time since the start, bytes as hex), for a live view of the calls; the other rows do not change
// MT_BENCH_STREAM=go: in addition, before each measured call (and its cool-down gate) the runner writes a "ready" row and
// waits for a line on stdin or its end, so that a viewer can start recording the screen first
inline std::string stream_setting() {
    const char * v = getenv("MT_BENCH_STREAM");
    return v ? v : "";
}

inline bool stream_enabled() {
    static const bool on = stream_setting() == "1" || stream_setting() == "go";
    return on;
}

inline void stream_wait_go(const runner_args & a, int run) {
    static const bool wait = stream_setting() == "go";
    if (wait && run >= a.warmups) {
        std::cout << json{ { "kind", "ready" }, { "run", run } }.dump() << std::endl;
        std::string line;
        std::getline(std::cin, line);
    }
}

inline json read_cases(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }
    json cases = json::parse(f);
    if (cases.is_object()) {
        cases = json::array({ cases });
    }
    if (cases.empty()) {
        throw std::runtime_error("no cases in " + path);
    }
    for (const auto & c : cases) {
        request_timeout_ms(c);
    }
    return cases;
}
