// The persistent CPU threadpool a Device gives its CPU backend (ADR-146): that it is on by default only
// above 8 threads, that it exists when asked for, that results do not change, that one thread turns it
// off, and that a process which forks after computing can still compute in the child. Without the fork
// handlers in backend.cpp the child's first compute waits at ggml's barrier for workers that were never
// forked, and the alarm below fails the test.
// Without the resume in the fork handler, a fork from another thread during a compute hangs that compute,
// and the deadline below fails the test.

#include "test_util.h"
#include "posix_env.h"

#include "loom/loom.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <dirent.h>
#endif

namespace {

// C = A^T B for small integers, which F32 holds exactly, so any thread split gives the same numbers. Built
// once, so `run` is a graph compute and a compare, back to back if called in a loop.
struct Matmul {
    int K, M, N;
    ggml_context* ctx = nullptr;
    ggml_cgraph* graph = nullptr;
    ggml_tensor* c = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<float> want;

    Matmul(ggml_backend_t backend, int k, int m, int n) : K(k), M(m), N(n) {
        ggml_init_params params{ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
        ctx = ggml_init(params);
        ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        c = ggml_mul_mat(ctx, a, b);
        graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, c);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::vector<float> av(size_t(K) * M), bv(size_t(K) * N);
        for (size_t i = 0; i < av.size(); ++i) av[i] = static_cast<float>(int(i % 7) - 3);
        for (size_t i = 0; i < bv.size(); ++i) bv[i] = static_cast<float>(int(i % 5) - 2);
        ggml_backend_tensor_set(a, av.data(), 0, av.size() * sizeof(float));
        ggml_backend_tensor_set(b, bv.data(), 0, bv.size() * sizeof(float));
        want.resize(size_t(M) * N);
        for (int j = 0; j < N; ++j)
            for (int i = 0; i < M; ++i) {
                float sum = 0;
                for (int k = 0; k < K; ++k) sum += av[size_t(i) * K + k] * bv[size_t(j) * K + k];
                want[size_t(j) * M + i] = sum;
            }
    }
    ~Matmul() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    Matmul(const Matmul&) = delete;
    Matmul& operator=(const Matmul&) = delete;

    bool run(ggml_backend_t backend) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
        std::vector<float> got(want.size());
        ggml_backend_tensor_get(c, got.data(), 0, got.size() * sizeof(float));
        return got == want;
    }
};

bool matmul_is_right(ggml_backend_t backend) {
    Matmul mm(backend, 256, 64, 8);
    return mm.run(backend);
}

#ifdef __linux__
int thread_count() {
    int n = 0;
    if (DIR* dir = opendir("/proc/self/task")) {
        while (dirent* entry = readdir(dir)) n += entry->d_name[0] != '.';
        closedir(dir);
    }
    return n;
}

// Whether the thread count reaches `want` within two seconds. A thread that has just exited can still be listed
// in /proc/self/task for a moment: on the 2-core dev box under a parallel `ctest -j4`, a single read failed one
// run in about thirty, right after ggml's disposable pool joined its workers.
bool thread_count_settles_at(int want) {
    int got = 0;
    for (int i = 0; i < 2000; ++i) {
        if ((got = thread_count()) == want) return true;
        usleep(1000);
    }
    std::fprintf(stderr, "thread count %d, want %d\n", got, want);
    return false;
}
#endif

} // namespace

int main() {
    // Four threads whatever the runner has, so there are workers to keep and to lose in a fork.
    unsetenv("LOOM_CPU_POOL");
    unsetenv("LOOM_CPU_POOL_POLL");
    setenv("LOOM_N_THREADS", "4", 1);

    // By default on above 8 threads and off at 8 or fewer; "1" and "0" force it either way, and any other
    // value, empty included, is the default.
    const auto pool_at = [](const char* threads, const char* pool) {
        setenv("LOOM_N_THREADS", threads, 1);
        if (pool != nullptr) setenv("LOOM_CPU_POOL", pool, 1);
        else unsetenv("LOOM_CPU_POOL");
        return loom::persistent_cpu_threadpool();
    };
    LOOM_CHECK(!pool_at("4", nullptr) && !pool_at("8", nullptr));
    LOOM_CHECK(pool_at("9", nullptr) && pool_at("24", nullptr));
    LOOM_CHECK(!pool_at("4", "") && pool_at("24", "") && pool_at("24", "yes") && !pool_at("4", "yes"));
    LOOM_CHECK(!pool_at("24", "0") && pool_at("4", "1"));
    LOOM_CHECK(!pool_at("1", "1"));
    setenv("LOOM_N_THREADS", "4", 1);
    unsetenv("LOOM_CPU_POOL");
    LOOM_CHECK(!loom::persistent_cpu_threadpool());
#ifdef __linux__
    {
        // ggml's disposable pool: no worker outlives a compute.
        const int before = thread_count();
        loom::Device device = loom::Device::open("cpu");
        LOOM_CHECK(matmul_is_right(device.backends().primary));
        LOOM_CHECK(thread_count_settles_at(before));
    }
#endif

    setenv("LOOM_CPU_POOL", "1", 1);
    LOOM_CHECK(loom::persistent_cpu_threadpool());
    {
#ifdef __linux__
        const int before = thread_count();
#endif
        loom::Device device = loom::Device::open("cpu");
        ggml_backend_t cpu = device.backends().primary;
        LOOM_CHECK(matmul_is_right(cpu));
        LOOM_CHECK(matmul_is_right(cpu));
#ifdef __linux__
        // The three workers outlive the compute. With ggml's disposable pool they are joined at its end.
        LOOM_CHECK(thread_count_settles_at(before + 3));
#endif
        {
            // A one-thread sweep (ADR-136) on the pool's first worker.
            loom::ScopedCpuThreads one(cpu, 1);
            LOOM_CHECK(matmul_is_right(cpu));
        }
        LOOM_CHECK(matmul_is_right(cpu));

#if !defined(_WIN32)
        const pid_t child = fork();
        if (child == 0) {
            alarm(30);  // a child stuck at the barrier dies of SIGALRM instead of hanging the suite
            _exit(matmul_is_right(cpu) && matmul_is_right(cpu) ? 0 : 1);
        }
        int status = 0;
        LOOM_CHECK(child > 0 && waitpid(child, &status, 0) == child);
        LOOM_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
        if (WIFSIGNALED(status)) std::fprintf(stderr, "child died of signal %d\n", WTERMSIG(status));
        // The parent's pool is back on its backend after the fork.
        LOOM_CHECK(matmul_is_right(cpu));
#ifdef __linux__
        LOOM_CHECK(thread_count_settles_at(before + 3));
#endif

        // Forks from this thread while another computes on a pool, for two seconds. The handler's detach
        // pauses the pool under a compute in flight; a worker that sees the pause before that graph sleeps,
        // and unless the handler resumes the pool the compute waits at the barrier forever (ADR-146).
        // The race is between the kickoff publishing a graph and a worker polling for it, so this pool
        // has poll 0: its workers sleep after every graph, and waking them widens that window. With the
        // resume removed, on the 24-core workstation at 4 threads: poll 0 hung 6 runs of 6 within 2 s;
        // ggml's poll 50 hung about once per 30 s, and the same 2 s test at poll 50 passed 6 runs of 6.
        {
            setenv("LOOM_CPU_POOL_POLL", "0", 1);
            loom::Device sleepy = loom::Device::open("cpu");
            unsetenv("LOOM_CPU_POOL_POLL");
            ggml_backend_t pool_cpu = sleepy.backends().primary;
            std::atomic<bool> stop{false}, done{false};
            std::atomic<long> computes{0}, wrong{0};
            // Graph computes back to back, so the forks meet many kickoffs. A matmul_is_right per compute
            // (a context, a buffer and a host reference each) spends most of its time away from one.
            Matmul busy(pool_cpu, 512, 256, 32);
            std::thread computer([&] {
                while (!stop.load()) {
                    if (!busy.run(pool_cpu)) wrong.fetch_add(1);
                    computes.fetch_add(1);
                }
                done = true;
            });
            long forks = 0, children_ok = 0;
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) {
                usleep(500);
                const pid_t c = fork();
                if (c == 0) {
                    alarm(30);
                    _exit(matmul_is_right(pool_cpu) ? 0 : 1);
                }
                int st = 0;
                children_ok += c > 0 && waitpid(c, &st, 0) == c && WIFEXITED(st) && WEXITSTATUS(st) == 0;
                ++forks;
            }
            stop = true;
            const auto t1 = std::chrono::steady_clock::now();
            while (!done.load() && std::chrono::steady_clock::now() - t1 < std::chrono::seconds(20)) usleep(1000);
            if (!done.load()) {
                // The thread is stuck at the barrier and cannot be joined; report and leave.
                std::fprintf(stderr, "FAIL: the compute thread hung after %ld forks (%ld computes)\n", forks,
                             computes.load());
                _exit(1);
            }
            computer.join();
            std::printf("%ld forks during %ld computes\n", forks, computes.load());
            LOOM_CHECK(forks > 0 && children_ok == forks);
            LOOM_CHECK(computes.load() > 0 && wrong.load() == 0);
            LOOM_CHECK(matmul_is_right(pool_cpu));
        }
#endif
    }

    // Off at one thread even when asked for: ggml's disposable pool, and the same numbers.
    setenv("LOOM_N_THREADS", "1", 1);
    LOOM_CHECK(!loom::persistent_cpu_threadpool());
    {
        loom::Device device = loom::Device::open("cpu");
        LOOM_CHECK(matmul_is_right(device.backends().primary));
    }
    unsetenv("LOOM_N_THREADS");
    unsetenv("LOOM_CPU_POOL");

    LOOM_TEST_REPORT_AND_RETURN();
}
