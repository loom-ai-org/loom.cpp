// What the persistent CPU threadpool (ADR-146, LOOM_CPU_POOL=1) costs where it can cost something. Not part
// of the build -- a standalone measurement, run once with the pool and once without:
//
//   g++ -O2 -std=c++17 -I include -I build/_deps/ggml-src/include -I build/_deps/nlohmann_json-src/include \
//       scripts/pool_probe.cpp -o pool_probe -L build -lloom_engine -L build/_deps/ggml-build/src \
//       -lggml -lggml-base -lpthread
//
//   pool_probe fork <seconds>                 fork every 0.5-3 ms while another thread computes
//   pool_probe spin <graphs> <host_us>        CPU time burned around small graphs with host work between
//   pool_probe concurrent <n> <gguf> <nrun> name=... [name=num:x] ...
//                                             n Devices, one model each, computing at once on n host threads
//
// fork: the compute thread checks every product exactly (small integers, exact in F32). Each child has an
// alarm, so one stuck at ggml's barrier dies of SIGALRM and is counted, not waited for.
// spin: the host work between graphs is a busy loop on the calling thread, as a driver's Lua is. The CPU time
// is getrusage's, all threads; the idle line is the same over a 2 s sleep after the last graph.
//
// Environment: LOOM_CPU_POOL, LOOM_N_THREADS and LOOM_CPU_POOL_POLL as for any Device; POOL_PROBE_ALARM
// (fork: seconds before a child counts as stuck, default 10); POOL_PROBE_IDLE_LATER (spin: a second idle
// window of that many seconds, to tell the workers' last poll from a steady drain).
#include "loom/loom.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

// ggml-base's global critical section (ggml-threading.cpp): every graph compute takes it, through
// ggml_cpu_init -> ggml_init. A fork while another thread holds it leaves the child's copy locked forever.
extern std::mutex ggml_critical_section_mutex;

namespace {

using Clock = std::chrono::steady_clock;

// A stuck child's alarm: exit 3 when ggml's critical section is held (the child inherited it locked), 4
// when it is stuck anywhere else. Diagnostic only: try_lock is not async-signal-safe in principle.
void on_child_alarm(int) {
    _exit(ggml_critical_section_mutex.try_lock() ? 4 : 3);
}

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

double cpu_seconds() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return u.ru_utime.tv_sec + u.ru_stime.tv_sec + 1e-6 * (u.ru_utime.tv_usec + u.ru_stime.tv_usec);
}

// C = A^T B on small integers. K x M by K x N; exact in F32 for any thread split.
struct Matmul {
    int K, M, N;
    ggml_context* ctx = nullptr;
    ggml_cgraph* graph = nullptr;
    ggml_tensor *a = nullptr, *b = nullptr, *c = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<float> want;

    Matmul(ggml_backend_t backend, int k, int m, int n) : K(k), M(m), N(n) {
        ggml_init_params params{ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
        ctx = ggml_init(params);
        a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        c = ggml_mul_mat(ctx, a, b);
        graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, c);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::vector<float> av(size_t(K) * M), bv(size_t(K) * N);
        for (size_t i = 0; i < av.size(); ++i) av[i] = float(int(i % 7) - 3);
        for (size_t i = 0; i < bv.size(); ++i) bv[i] = float(int(i % 5) - 2);
        ggml_backend_tensor_set(a, av.data(), 0, av.size() * sizeof(float));
        ggml_backend_tensor_set(b, bv.data(), 0, bv.size() * sizeof(float));
        want.resize(size_t(M) * N);
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < M; ++i) {
                float s = 0;
                for (int k = 0; k < K; ++k) s += av[size_t(i) * K + k] * bv[size_t(j) * K + k];
                want[size_t(j) * M + i] = s;
            }
    }
    ~Matmul() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    bool run(ggml_backend_t backend) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
        std::vector<float> got(want.size());
        ggml_backend_tensor_get(c, got.data(), 0, got.size() * sizeof(float));
        return got == want;
    }
};

int mode_fork(double secs) {
    loom::Device device = loom::Device::open("cpu");
    ggml_backend_t cpu = device.backends().primary;
    std::printf("pool %s, %d threads\n", loom::persistent_cpu_threadpool() ? "on" : "off",
                loom::default_cpu_thread_count());
    Matmul parent_mm(cpu, 512, 256, 32);
    Matmul child_mm(cpu, 256, 64, 8);

    std::atomic<bool> stop{false};
    std::atomic<long> computes{0}, wrong{0};
    std::thread worker([&] {
        while (!stop.load()) {
            if (!parent_mm.run(cpu)) wrong.fetch_add(1);
            computes.fetch_add(1);
        }
    });

    std::mt19937 rng(7);
    std::uniform_int_distribution<int> gap_us(500, 3000);
    // POOL_PROBE_ALARM: seconds before a child counts as stuck (default 10).
    const char* alarm_env = std::getenv("POOL_PROBE_ALARM");
    const unsigned alarm_s = alarm_env ? unsigned(std::atoi(alarm_env)) : 10u;
    std::vector<double> child_s;
    long forks = 0, ok = 0, failed = 0, alarmed = 0, other_signal = 0, stuck_critical = 0, stuck_other = 0;
    const auto t0 = Clock::now();
    while (seconds_since(t0) < secs) {
        usleep(gap_us(rng));
        const auto f0 = Clock::now();
        const pid_t child = fork();
        if (child == 0) {
            signal(SIGALRM, on_child_alarm);
            alarm(alarm_s);
            _exit(child_mm.run(cpu) && child_mm.run(cpu) ? 0 : 1);
        }
        ++forks;
        int status = 0;
        waitpid(child, &status, 0);
        child_s.push_back(seconds_since(f0));
        if (WIFEXITED(status) && WEXITSTATUS(status) == 3) ++stuck_critical;
        else if (WIFEXITED(status) && WEXITSTATUS(status) == 4) ++stuck_other;
        else if (WIFEXITED(status)) (WEXITSTATUS(status) == 0 ? ok : failed)++;
        else if (WIFSIGNALED(status)) (WTERMSIG(status) == SIGALRM ? alarmed : other_signal)++;
    }
    stop = true;
    worker.join();
    const bool after = parent_mm.run(cpu);
    std::sort(child_s.begin(), child_s.end());
    if (!child_s.empty())
        std::printf("child fork-to-exit: median %.4f s, p99 %.4f s, max %.4f s\n", child_s[child_s.size() / 2],
                    child_s[std::min(child_s.size() - 1, child_s.size() * 99 / 100)], child_s.back());
    std::printf("RESULT fork: %ld forks in %.1f s: children ok %ld, wrong %ld, stuck on ggml's critical section "
                "%ld, stuck elsewhere %ld, other signal %ld; parent %ld computes, %ld wrong, compute after the loop "
                "%s\n",
                forks, secs, ok, failed, stuck_critical, stuck_other, alarmed + other_signal, computes.load(),
                wrong.load(), after ? "right" : "WRONG");
    return (failed || stuck_critical || stuck_other || alarmed || other_signal || wrong || !after) ? 1 : 0;
}

int mode_spin(int graphs, int host_us) {
    loom::Device device = loom::Device::open("cpu");
    ggml_backend_t cpu = device.backends().primary;
    const bool pool = loom::persistent_cpu_threadpool();
    Matmul mm(cpu, 512, 128, 8);
    mm.run(cpu);
    long wrong = 0;
    const double c0 = cpu_seconds();
    const auto t0 = Clock::now();
    for (int g = 0; g < graphs; ++g) {
        if (!mm.run(cpu)) ++wrong;
        const auto h0 = Clock::now();
        while (std::chrono::duration<double, std::micro>(Clock::now() - h0).count() < host_us) {
        }
    }
    const double wall = seconds_since(t0), cpu_s = cpu_seconds() - c0;
    const double c1 = cpu_seconds();
    sleep(2);
    const double idle = cpu_seconds() - c1;
    // POOL_PROBE_IDLE_LATER=<s>: a second idle window after the first, to tell a burst from a steady drain.
    const char* later_env = std::getenv("POOL_PROBE_IDLE_LATER");
    const int later_s = later_env ? std::atoi(later_env) : 0;
    double later = 0;
    if (later_s > 0) {
        const double c2 = cpu_seconds();
        sleep(later_s);
        later = cpu_seconds() - c2;
    }
    std::printf("RESULT spin: pool %s, %d threads, %d graphs, host %d us: wall %.3f s, CPU %.3f s (%.2f cores "
                "busy), %.1f us per graph; idle 2 s after: CPU %.4f s; wrong %ld; idle the next %d s: CPU %.4f s\n",
                pool ? "on" : "off", loom::default_cpu_thread_count(), graphs, host_us, wall, cpu_s, cpu_s / wall,
                1e6 * wall / graphs, idle, wrong, later_s, later);
    return wrong ? 1 : 0;
}

std::vector<double> parse_list(const std::string& spec) {
    std::vector<double> out;
    size_t start = 0;
    while (start <= spec.size()) {
        const size_t comma = spec.find(',', start);
        const std::string piece = spec.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!piece.empty()) out.push_back(std::strtod(piece.c_str(), nullptr));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

double checksum(const loom::LoomLuaBridge::Value& v) {
    if (const auto* arr = std::get_if<std::vector<double>>(&v)) {
        double sum = 0.0;
        for (double x : *arr) sum += std::abs(x);
        return sum;
    }
    return std::get<double>(v);
}

int mode_concurrent(int n, const std::string& path, int nrun, int argc, char** argv) {
    std::unordered_map<std::string, loom::LoomLuaBridge::Value> inputs;
    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i];
        const size_t eq = arg.find('=');
        const std::string name = arg.substr(0, eq), spec = arg.substr(eq + 1);
        if (spec.rfind("num:", 0) == 0) inputs[name] = std::strtod(spec.c_str() + 4, nullptr);
        else inputs[name] = parse_list(spec);
    }
    std::mutex mutex;
    std::condition_variable cv;
    int ready = 0;
    bool go = false;
    std::vector<double> secs(n), sums(n);
    std::vector<int> mismatches(n);
    std::vector<std::thread> threads;
    for (int t = 0; t < n; ++t) {
        threads.emplace_back([&, t] {
            loom::Device device = loom::Device::open("cpu");
            auto model = loom::GgufModel::load(path, device.backends().primary);
            loom::Session session(*model, device.backends());
            const double warm = checksum(session.bridge().call("infer", inputs));
            {
                std::unique_lock<std::mutex> lock(mutex);
                ++ready;
                cv.notify_all();
                cv.wait(lock, [&] { return go; });
            }
            const auto t0 = Clock::now();
            for (int r = 0; r < nrun; ++r) {
                const double s = checksum(session.bridge().call("infer", inputs));
                mismatches[t] += std::abs(s - warm) > 1e-6 * std::abs(warm);
            }
            secs[t] = seconds_since(t0);
            sums[t] = warm;
        });
    }
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return ready == n; });
        go = true;
        cv.notify_all();
    }
    const auto t0 = Clock::now();
    for (auto& th : threads) th.join();
    const double wall = seconds_since(t0);
    double worst = 0;
    int bad = 0;
    for (int t = 0; t < n; ++t) {
        worst = std::max(worst, secs[t] / nrun);
        bad += mismatches[t] + (std::abs(sums[t] - sums[0]) > 1e-6 * std::abs(sums[0]));
    }
    std::printf("RESULT concurrent: pool %s, %d threads, %d Devices x %d calls: wall %.3f s, %.4f s per call "
                "(slowest Device), checksum %.6f, mismatches %d\n",
                loom::persistent_cpu_threadpool() ? "on" : "off", loom::default_cpu_thread_count(), n, nrun, wall,
                worst, sums[0], bad);
    return bad ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "fork" && argc == 3) return mode_fork(std::atof(argv[2]));
    if (mode == "spin" && argc == 4) return mode_spin(std::atoi(argv[2]), std::atoi(argv[3]));
    if (mode == "concurrent" && argc >= 5)
        return mode_concurrent(std::atoi(argv[2]), argv[3], std::atoi(argv[4]), argc - 5, argv + 5);
    std::fprintf(stderr, "usage: see the comment at the top of pool_probe.cpp\n");
    return 2;
}
