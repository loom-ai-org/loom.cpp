// The persistent CPU threadpool a Device gives its CPU backend (ADR-146): that it exists, that results do
// not change, that `LOOM_CPU_POOL=0` and one thread turn it off, and that a process which forks after
// computing can still compute in the child. Without the fork handlers in backend.cpp the child's first
// compute waits at ggml's barrier for workers that were never forked, and the alarm below fails the test.

#include "test_util.h"
#include "posix_env.h"

#include "loom/loom.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <dirent.h>
#endif

namespace {

constexpr int K = 256, M = 64, N = 8;

// C = A^T B for small integers, which F32 holds exactly, so any thread split gives the same numbers.
bool matmul_is_right(ggml_backend_t backend) {
    ggml_init_params params{ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(params);
    ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor* c = ggml_mul_mat(ctx, a, b);
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, c);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> av(K * M), bv(K * N), cv(M * N);
    for (int i = 0; i < K * M; ++i) av[i] = static_cast<float>(i % 7 - 3);
    for (int i = 0; i < K * N; ++i) bv[i] = static_cast<float>(i % 5 - 2);
    ggml_backend_tensor_set(a, av.data(), 0, av.size() * sizeof(float));
    ggml_backend_tensor_set(b, bv.data(), 0, bv.size() * sizeof(float));
    const bool computed = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    ggml_backend_tensor_get(c, cv.data(), 0, cv.size() * sizeof(float));

    bool right = computed;
    for (int n = 0; n < N && right; ++n) {
        for (int m = 0; m < M && right; ++m) {
            float want = 0;
            for (int k = 0; k < K; ++k) want += av[m * K + k] * bv[n * K + k];
            right = cv[n * M + m] == want;
        }
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return right;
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
#endif

} // namespace

int main() {
    // Four threads whatever the runner has, so there are workers to keep and to lose in a fork.
    unsetenv("LOOM_CPU_POOL");
    unsetenv("LOOM_CPU_POOL_POLL");
    setenv("LOOM_N_THREADS", "4", 1);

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
        LOOM_CHECK(thread_count() == before + 3);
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
        LOOM_CHECK(thread_count() == before + 3);
#endif
#endif
    }

    // Off by the switch, and off at one thread: ggml's disposable pool, and the same numbers.
    setenv("LOOM_CPU_POOL", "0", 1);
    LOOM_CHECK(!loom::persistent_cpu_threadpool());
    {
        loom::Device device = loom::Device::open("cpu");
        LOOM_CHECK(matmul_is_right(device.backends().primary));
    }
    unsetenv("LOOM_CPU_POOL");
    setenv("LOOM_N_THREADS", "1", 1);
    LOOM_CHECK(!loom::persistent_cpu_threadpool());
    {
        loom::Device device = loom::Device::open("cpu");
        LOOM_CHECK(matmul_is_right(device.backends().primary));
    }
    unsetenv("LOOM_N_THREADS");

    LOOM_TEST_REPORT_AND_RETURN();
}
