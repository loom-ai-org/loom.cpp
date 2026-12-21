// A Device's own CPU thread count (ADR-153, loom.cpp#164): what Device::open resolves it from, that its CPU
// backend runs with it, and that it stays the Device's -- through a ScopedCpuThreads and through a real
// recurrent sweep, whatever `$LOOM_N_THREADS` says by then.
//
// The count is read from the backend itself, not from the Device's bookkeeping: a custom op with
// GGML_N_TASKS_MAX records the `nth` ggml hands it, which is the backend's thread count. Before ADR-153 the
// sweep put the count back by re-reading the environment, so the checks after the sweep below saw 5, the
// value the environment had changed to, instead of the 1 the Device opened with.

#include "test_util.h"
#include "posix_env.h"

#include "loom/loom.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>

#ifdef __linux__
#include <dirent.h>
#include <unistd.h>
#endif

namespace {

void record_nth(ggml_tensor* /*dst*/, const ggml_tensor* /*a*/, int /*ith*/, int nth, void* userdata) {
    static_cast<std::atomic<int>*>(userdata)->store(nth);
}

// How many threads one compute on `backend` runs with.
int threads_of(ggml_backend_t backend) {
    ggml_init_params params{ggml_tensor_overhead() * 4 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(params);
    std::atomic<int> nth{0};
    ggml_tensor* a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor* out = ggml_map_custom1(ctx, a, record_nth, GGML_N_TASKS_MAX, &nth);
    ggml_cgraph* graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    const bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok ? nth.load() : -1;
}

bool check_threads(ggml_backend_t backend, int want, const char* what) {
    const int got = threads_of(backend);
    if (got != want) std::fprintf(stderr, "%s: the backend runs %d threads, want %d\n", what, got, want);
    return got == want;
}

#ifdef __linux__
int process_threads() {
    int n = 0;
    if (DIR* dir = opendir("/proc/self/task")) {
        while (dirent* entry = readdir(dir)) n += entry->d_name[0] != '.';
        closedir(dir);
    }
    return n;
}

// As test_cpu_threadpool's: a thread that has just exited can still be listed for a moment.
bool process_threads_settle_at(int want) {
    int got = 0;
    for (int i = 0; i < 2000; ++i) {
        if ((got = process_threads()) == want) return true;
        usleep(1000);
    }
    std::fprintf(stderr, "process threads %d, want %d\n", got, want);
    return false;
}
#endif

} // namespace

int main() {
    unsetenv("LOOM_CPU_POOL");
    unsetenv("LOOM_RECURRENT_THREADS");

    // --- Resolution: the argument, then $LOOM_N_THREADS, then the machine ---------------------------
    setenv("LOOM_N_THREADS", "2", 1);
    {
        loom::Device device = loom::Device::open("cpu");
        LOOM_CHECK(device.cpu_threads() == 2);
        LOOM_CHECK(device.backends().cpu_threads == 2);
        LOOM_CHECK(check_threads(device.backends().primary, 2, "no argument, LOOM_N_THREADS=2"));
    }
    {
        loom::Device device = loom::Device::open("cpu", 0, 3);
        LOOM_CHECK(device.cpu_threads() == 3);
        LOOM_CHECK(device.backends().cpu_threads == 3);
        LOOM_CHECK(check_threads(device.backends().primary, 3, "n_threads=3 over LOOM_N_THREADS=2"));
    }
    unsetenv("LOOM_N_THREADS");
    {
        loom::Device device = loom::Device::open("cpu");
        LOOM_CHECK(device.cpu_threads() == loom::default_cpu_thread_count());
    }

    // A negative count is the host's bug, and refused before anything opens.
    LOOM_CHECK_THROWS((void)loom::Device::open("cpu", 0, -1), loom::Error);

    // --- Two Devices, two counts, side by side -------------------------------------------------------
    {
        loom::Device vad = loom::Device::open("cpu", 0, 1);
        loom::Device asr = loom::Device::open("cpu", 0, 3);
        LOOM_CHECK(check_threads(vad.backends().primary, 1, "the one-thread Device"));
        LOOM_CHECK(check_threads(asr.backends().primary, 3, "the three-thread Device beside it"));
    }

    // --- A ScopedCpuThreads puts back the count it is given --------------------------------------------
    {
        loom::Device device = loom::Device::open("cpu", 0, 3);
        const loom::Backends b = device.backends();
        setenv("LOOM_N_THREADS", "5", 1);
        {
            loom::ScopedCpuThreads one(b.primary, 1, b.cpu_threads);
            LOOM_CHECK(check_threads(b.primary, 1, "inside the guard"));
        }
        LOOM_CHECK(check_threads(b.primary, 3, "after a guard given the Device's count"));
        // Without one, it goes back to the engine's own count, read when it ends: a host's own
        // backend, which has no Device to ask.
        {
            loom::ScopedCpuThreads one(b.primary, 1);
            LOOM_CHECK(check_threads(b.primary, 1, "inside a guard with no count to put back"));
        }
        LOOM_CHECK(check_threads(b.primary, 5, "after a guard with no count to put back"));
        unsetenv("LOOM_N_THREADS");
    }

    // --- The issue as filed: a count set for one load, then a recurrent sweep -------------------------
    // The host sets LOOM_N_THREADS=1 around the Device's open only. The sweep runs its cells on one
    // thread and then puts the count back, which must be the Device's 1 and not the environment's 5.
    {
        setenv("LOOM_N_THREADS", "1", 1);
        loom::Device device = loom::Device::open("cpu");
        setenv("LOOM_N_THREADS", "5", 1);
        const loom::Backends b = device.backends();
        LOOM_CHECK(device.cpu_threads() == 1);
        LOOM_CHECK(check_threads(b.primary, 1, "before the sweep"));

        const std::string path = std::string(LOOM_TEST_FIXTURE_DIR) + "/gru_sweep.gguf";
        auto model = loom::GgufModel::load(path, b);
        loom::Session session(*model, b);
        const auto sequence = nlohmann::json::parse(model->kv_str("test.sequence")).get<std::vector<double>>();
        const std::unordered_map<std::string, loom::LoomLuaBridge::Value> args = {{"sequence", sequence}};
        (void)session.bridge().call("forward", args);
        LOOM_CHECK(check_threads(b.primary, 1, "after a recurrent sweep, LOOM_N_THREADS=5 by then"));

        // And the same from a count the Device was given, over an environment that never agreed.
        loom::Device three = loom::Device::open("cpu", 0, 3);
        auto model3 = loom::GgufModel::load(path, three.backends());
        loom::Session session3(*model3, three.backends());
        (void)session3.bridge().call("forward", args);
        LOOM_CHECK(check_threads(three.backends().primary, 3, "after a recurrent sweep on n_threads=3"));
        unsetenv("LOOM_N_THREADS");
    }

#ifdef __linux__
    // --- The persistent pool (ADR-146) is sized by the Device's count, not by the environment --------
    // Above 8 threads a Device gets one: 9 here, with the environment saying 2, makes 8 workers that wait
    // between computes. Before ADR-153 the pool read the environment and was not made at all.
    {
        setenv("LOOM_N_THREADS", "2", 1);
        const int before = process_threads();
        {
            loom::Device device = loom::Device::open("cpu", 0, 9);
            LOOM_CHECK(check_threads(device.backends().primary, 9, "n_threads=9"));
            LOOM_CHECK(process_threads_settle_at(before + 8));
        }
        LOOM_CHECK(process_threads_settle_at(before));
        unsetenv("LOOM_N_THREADS");
    }
#endif

    LOOM_TEST_REPORT_AND_RETURN();
}
