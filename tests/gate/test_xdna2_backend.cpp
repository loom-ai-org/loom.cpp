// ggml-xdna2 through ggml's scheduler, the way the engine uses it: backends [XDNA2, CPU], weights in the
// XDNA2 buffer type, activations in CPU buffers. Each product must land on the NPU or not, as the case says,
// and is held to an f64 product of the dequantized weight: BFP16 rounds both sides, so the bound is a relative
// error, printed beside the CPU's own. A rewritten weight must be packed again. Exits 77 without the NPU.
#include "cpu_backend.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <string>
#include <vector>

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return double(t.tv_sec) + double(t.tv_nsec) * 1e-9; }

static ggml_backend_t g_npu, g_cpu;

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
            for (int rep = 0; rep < 12; rep++) {
                const double t0 = now();
                if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) bad++;
                if (rep > 1) best[arm] = std::min(best[arm], now() - t0);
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

// With "k n rows" as arguments, times that one product instead (GGML_XDNA2_MIN_MMACS=0 to force it).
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
    if (argc == 4) return run({atoll(argv[1]), atoll(argv[2]), atoll(argv[3]), true});
    for (const Case & c : {Case{1024, 4096, 138, true}, Case{4096, 1024, 138, true}, Case{1024, 1024, 138, true}, Case{1024, 1024, 375, true},
                           Case{1024, 4096, 2500, true},  // more rows than one command takes
                           Case{672, 1000, 97, true},     // neither side a multiple of the program's tiles
                           Case{1024, 1024, 138, true, true},
                           Case{1024, 1024, 1, false}, Case{64, 512, 64, false}, Case{4096, 64, 512, false}})
        bad += run(c);
    ggml_backend_free(g_npu);
    ggml_backend_free(g_cpu);
    printf("%d failures\n", bad);
    return bad != 0;
}
