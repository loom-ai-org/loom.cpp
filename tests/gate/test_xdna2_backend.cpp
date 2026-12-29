// ggml-xdna2 through ggml's scheduler, the way the engine uses it: backends [XDNA2, CPU], weights in the
// XDNA2 buffer type, activations in CPU buffers. Each product must land on the NPU or not, as the case says,
// and is held to an f64 product of the dequantized weight: BFP16 rounds both sides, so the bound is a relative
// error, printed beside the CPU's own. A rewritten weight must be packed again. Exits 77 without the NPU.
#include "cpu_backend.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return double(t.tv_sec) + double(t.tv_nsec) * 1e-9; }

static ggml_backend_t g_npu, g_cpu;
static int g_reps = 12;

struct Case { int64_t k, n, rows; bool on_npu; bool infinite = false; };

static std::vector<uint8_t> random_q8(int64_t k, int64_t n, std::mt19937 & rng) {
    std::normal_distribution<float> d(0.f, 0.05f);
    std::vector<float> v(size_t(k * n));
    for (auto & x : v) x = d(rng);
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q8_0, k) * size_t(n));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, v.data(), q.data(), 0, n, k, nullptr);
    return q;
}

// Relative error against f64 over 24 rows, the last one always among them.
static double error(const std::vector<float> & got, const std::vector<uint8_t> & q, const std::vector<float> & x, const Case & c) {
    std::vector<float> w(size_t(c.k * c.n));
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q.data(), w.data(), c.k * c.n);
    double e2 = 0, r2 = 0;
    for (int i = 0; i < 24; i++) {
        const int64_t m = (c.rows - 1) * i / 23;
        for (int64_t j = 0; j < c.n; j += j + 7 < c.n || j == c.n - 1 ? 7 : c.n - 1 - j) {
            double r = 0;
            for (int64_t k = 0; k < c.k; k++) r += double(w[size_t(j * c.k + k)]) * double(x[size_t(m * c.k + k)]);
            const double d = r - double(got[size_t(m * c.n + j)]);
            e2 += d * d;
            r2 += r * r;
        }
    }
    return std::sqrt(e2 / r2);
}

static int run(const Case & c) {
    int bad = 0;
    double err[2][2], best[2] = {1e9, 1e9};
    std::string landed;
    for (int arm = 0; arm < 2; arm++) {
        ggml_init_params p = {16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
        ggml_context * cw = ggml_init(p), * cx = ggml_init(p), * cg = ggml_init(p);
        ggml_tensor * w = ggml_new_tensor_2d(cw, GGML_TYPE_Q8_0, c.k, c.n), * x = ggml_new_tensor_2d(cx, GGML_TYPE_F32, c.k, c.rows);
        ggml_tensor * out = ggml_mul_mat(cg, w, x);
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, arm == 0 ? g_npu : g_cpu), bx = ggml_backend_alloc_ctx_tensors(cx, g_cpu);
        ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_cgraph * gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, out);
        ggml_backend_t both[2] = {g_npu, g_cpu};
        ggml_backend_sched_t sched = ggml_backend_sched_new(arm == 0 ? both : both + 1, nullptr, arm == 0 ? 2 : 1, 64, false, true);
        std::mt19937 rng(11);
        std::normal_distribution<float> d;
        std::vector<float> xv(size_t(c.k * c.rows)), res(size_t(c.n * c.rows));
        for (auto & v : xv) v = d(rng);
        const float last = xv.back();
        if (c.infinite) xv.back() = INFINITY;  // the backend must give this product to the CPU, and only this one
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        ggml_backend_sched_alloc_graph(sched, gf);
        if (c.infinite) {
            const std::vector<uint8_t> q = random_q8(c.k, c.n, rng);
            ggml_backend_tensor_set(w, q.data(), 0, q.size());
            if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) bad++;
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            for (int64_t j = 0; j < c.n; j++) bad += std::isfinite(res[size_t((c.rows - 1) * c.n + j)]);
            for (int64_t j = 0; j < c.n; j++) bad += !std::isfinite(res[size_t(j)]);
            xv.back() = last;
            ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        }
        for (int pass = 0; pass < 2; pass++) {  // the second with other weights at the same address
            const std::vector<uint8_t> q = random_q8(c.k, c.n, rng);
            ggml_backend_tensor_set(w, q.data(), 0, q.size());
            for (int rep = 0; rep < g_reps; rep++) {
                const double t0 = now();
                if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) bad++;
                if (rep > 1 || g_reps == 1) best[arm] = std::min(best[arm], now() - t0);
            }
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            err[arm][pass] = error(res, q, xv, c);
        }
        if (arm == 0) landed = ggml_backend_name(ggml_backend_sched_get_tensor_backend(sched, out));
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(bw);
        ggml_backend_buffer_free(bx);
        ggml_free(cw), ggml_free(cx), ggml_free(cg);
    }
    const bool place_ok = (landed == "XDNA2") == c.on_npu;
    // Measured 0.0084-0.0089 on the NPU and 0.0052-0.0054 on the CPU: the lower bound is what shows that the
    // NPU did the work, and that the CPU did not take the product over without a word.
    const bool err_ok = std::max(err[0][0], err[0][1]) < 0.012 && (!c.on_npu || std::min(err[0][0], err[0][1]) > 0.007);
    bad += !place_ok + !err_ok;
    printf("%s %5lld in %5lld out %5lld rows  on %-5s %7.2f ms, CPU alone %7.2f ms  error %.4f / %.4f after new weights, CPU %.4f\n",
           bad ? "FAIL" : "ok  ", (long long) c.k, (long long) c.n, (long long) c.rows, landed.c_str(), best[0] * 1e3, best[1] * 1e3, err[0][0],
           err[0][1], err[1][0]);
    return bad;
}

// What a caller may do between or around products, each held to the same bounds as above.
struct Rig {
    ggml_context * cw, * cx, * cg;
    ggml_tensor * w, * x, * out;
    ggml_backend_buffer_t bw, bx;
    ggml_backend_sched_t sched;
    ggml_cgraph * gf;
    std::vector<uint8_t> q;
    std::vector<float> xv, res;
    Case c;

    // `permuted`: the rows are the third dimension of a contiguous view whose nb[1] is not a row.
    explicit Rig(const Case & c_, bool permuted = false) : c(c_) {
        ggml_init_params p = {16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
        cw = ggml_init(p), cx = ggml_init(p), cg = ggml_init(p);
        w = ggml_new_tensor_2d(cw, GGML_TYPE_Q8_0, c.k, c.n), x = ggml_new_tensor_2d(cx, GGML_TYPE_F32, c.k, c.rows);
        out = ggml_mul_mat(cg, w, permuted ? ggml_permute(cg, x, 0, 2, 1, 3) : x);
        bw = ggml_backend_alloc_ctx_tensors(cw, g_npu), bx = ggml_backend_alloc_ctx_tensors(cx, g_cpu);
        ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::mt19937 rng(5);
        std::normal_distribution<float> d;
        xv.resize(size_t(c.k * c.rows)), res.resize(size_t(c.n * c.rows));
        for (auto & v : xv) v = d(rng);
        ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
        q = random_q8(c.k, c.n, rng);
        ggml_backend_tensor_set(w, q.data(), 0, q.size());
        gf = ggml_new_graph(cg);
        ggml_build_forward_expand(gf, out);
        ggml_backend_t both[2] = {g_npu, g_cpu};
        sched = ggml_backend_sched_new(both, nullptr, 2, 64, false, true);
        ggml_backend_sched_alloc_graph(sched, gf);
    }
    ~Rig() {
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(bw), ggml_backend_buffer_free(bx);
        ggml_free(cw), ggml_free(cx), ggml_free(cg);
    }
    double compute() {
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) return 1e9;
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
        return error(res, q, xv, c);
    }
};

static int check(const char * what, double e, bool on_npu = true) {
    const bool ok = e < 0.012 && (e > 0.007) == on_npu;
    printf("%s %s: error %.4f\n", ok ? "ok  " : "FAIL", what, e);
    return !ok;
}

static int misuse() {
    const Case c{1024, 1024, 138, true};
    int bad = 0;
    {
        Rig r(c, true);
        bad += check("rows in the third dimension", r.compute());
    }
    {
        Rig r(c);
        bad += check("before a write through a view", r.compute());
        const size_t half = r.q.size() / 2;
        ggml_tensor * v = ggml_view_2d(r.cw, r.w, c.k, c.n / 2, r.w->nb[1], half);
        ggml_backend_view_init(v);
        std::mt19937 rng(6);
        const std::vector<uint8_t> q = random_q8(c.k, c.n / 2, rng);
        ggml_backend_tensor_set(v, q.data(), 0, q.size());
        std::copy(q.begin(), q.end(), r.q.begin() + std::ptrdiff_t(half));
        bad += check("after a write through a view", r.compute());
    }
    {
        Rig r(c);
        r.compute();
        ggml_backend_buffer_set_usage(r.bw, GGML_BACKEND_BUFFER_USAGE_ANY);
        std::mt19937 rng(7);
        r.q = random_q8(c.k, c.n, rng);
        ggml_backend_tensor_set(r.w, r.q.data(), 0, r.q.size());
        bad += check("after a write to a buffer no longer marked as weights", r.compute());
    }
    {
        Rig r(c), clean(c);
        const uint16_t inf = 0x7c00;  // the scale of the first block
        ggml_backend_tensor_set(r.w, &inf, 0, 2);
        r.compute();
        bad += check("another weight, after one that is not finite", clean.compute());
        ggml_backend_tensor_set(r.w, r.q.data(), 0, r.q.size());
        bad += check("the same weight, finite again", r.compute());
    }
    {
        // A weight with no buffer when the scheduler asks lands in the CPU's, which reports no writes.
        ggml_init_params p = {8 * ggml_tensor_overhead(), nullptr, true};
        ggml_context * ctx = ggml_init(p);
        ggml_tensor * op = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, c.k, c.n), ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.rows));
        const bool taken = ggml_backend_supports_op(g_npu, op);
        printf("%s a weight with no buffer is %s\n", taken ? "FAIL" : "ok  ", taken ? "taken" : "left to the CPU");
        bad += taken;
        ggml_free(ctx);
    }
    {
        Rig r(c);
        bad += check("before a fork", r.compute());
        fflush(stdout);
        const pid_t child = fork();
        if (child == 0) {
            alarm(60);
            const int failed = check("in the child", r.compute());
            fflush(stdout);
            _exit(failed);
        }
        bad += check("in the parent, beside the child", r.compute());
        int status = -1;
        waitpid(child, &status, 0);
        bad += status != 0;
        bad += check("in the parent, after the child", r.compute());
    }
    {
        // Another thread that computes without a pause must not hold up a fork or a write.
        Rig busy(c), other(c);
        std::atomic<bool> stop{false};
        std::thread computing([&] { while (!stop) ggml_backend_sched_graph_compute(busy.sched, busy.gf); });
        double worst = 0;
        for (int i = 0; i < 5; i++) {
            const double t0 = now();
            const pid_t child = fork();
            if (child == 0) _exit(0);
            waitpid(child, nullptr, 0);
            ggml_backend_tensor_set(other.w, other.q.data(), 0, other.q.size());
            worst = std::max(worst, now() - t0);
        }
        stop = true;
        computing.join();
        printf("%s a fork and a write beside a busy thread: at most %.0f ms\n", worst < 1 ? "ok  " : "FAIL", worst * 1e3);
        bad += worst >= 1;
    }
    return bad;
}

// With "hermetic" as the argument, for a machine with no NPU: tests/support/xdna2_fake_driver.cpp preloaded,
// each product once, and a command that times out at the end. With "k n rows", times that one product instead (GGML_XDNA2_MIN_MMACS=0 to force it).
int main(int argc, char ** argv) {
    loom::Device probe = loom::Device::open("cpu");  // runs loom's backend sweep
    if (ggml_backend_reg_by_name("XDNA2") == nullptr) {
        printf("FAIL: ggml-xdna2 is built but loom's backend sweep did not register it\n");
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("XDNA2");
    if (dev == nullptr) { printf("no XDNA2 device: skipped\n"); return 77; }
    g_npu = ggml_backend_dev_init(dev, nullptr);
    g_cpu = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
    const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(ggml_backend_reg_get_proc_address(
        ggml_backend_dev_backend_reg(ggml_backend_get_device(g_cpu)), "ggml_backend_set_n_threads"));
    if (set_threads != nullptr) set_threads(g_cpu, 4);
    int bad = 0;
    if (argc == 2 && std::string(argv[1]) == "hermetic") {
        g_reps = 1;
        for (const Case & c : {Case{1024, 1024, 138, true}, Case{672, 1000, 97, true}, Case{64, 512, 2500, true}, Case{1024, 1024, 138, true, true},
                               Case{1024, 1024, 1, false}})
            bad += run(c);
        bad += misuse();
        Rig r({1024, 1024, 138, true});
        bad += check("before a timeout", r.compute());
        setenv("XDNA2_FAKE_FAIL", "1", 1);
        bad += check("in a timeout", r.compute(), false);
        bad += check("after it", r.compute(), false);
        const bool taken = ggml_backend_supports_op(g_npu, r.out);
        printf("%s after a timeout products are %s\n", taken ? "FAIL" : "ok  ", taken ? "still taken" : "left to the CPU");
        bad += taken;
        printf("%d failures\n", bad);
        return bad != 0;
    }
    if (argc == 4) return run({atoll(argv[1]), atoll(argv[2]), atoll(argv[3]), true});
    for (const Case & c : {Case{1024, 4096, 138, true}, Case{4096, 1024, 138, true}, Case{1024, 1024, 138, true}, Case{1024, 1024, 375, true},
                           Case{1024, 4096, 2500, true},  // more rows than one command takes
                           Case{672, 1000, 97, true},     // neither side a multiple of the program's tiles
                           Case{1024, 1024, 138, true, true},
                           Case{1024, 1024, 1, false}, Case{64, 512, 64, false}, Case{4096, 64, 512, false}})
        bad += run(c);
    bad += misuse();
    ggml_backend_free(g_npu);
    ggml_backend_free(g_cpu);
    printf("%d failures\n", bad);
    return bad != 0;
}
