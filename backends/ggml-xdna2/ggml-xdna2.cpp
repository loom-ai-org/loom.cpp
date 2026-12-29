// ggml-xdna2: the NPU of AMD's Strix / Strix Halo / Krackan processors (XDNA 2, AIE2P) as an accelerator
// used with the CPU -- ggml's GGML_BACKEND_DEVICE_TYPE_ACCEL role, the one ggml-blas and ggml-vc4 play.
//
// It takes one op: MUL_MAT of a Q8_0 weight matrix by F32 activations, when it is large enough to pay for
// the trip. Everything else stays on the CPU, which computes on the same memory: the buffer type is plain
// host memory, so a split between the two copies nothing.
//
// The program (kernels/) multiplies in BFP16, eight values to an exponent with 8-bit mantissas. A weight
// is packed into it the first time it is used and kept until its buffer is freed or written, so a model's
// Q8_0 matrices are held twice: ggml's 34 bytes per 32 weights, which the CPU can still read, and the NPU's
// 36. A write is seen when it goes through the buffer (ggml_backend_tensor_set and the like). A graph that
// writes to a weight is not seen: only tensors in a USAGE_WEIGHTS buffer are taken, which graphs only read.
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include "xdna2_driver.h"

#include <dlfcn.h>
#include <link.h>
#include <pthread.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" {
extern const uint8_t ggml_xdna2_pdi[], ggml_xdna2_pdi_end[], ggml_xdna2_insts[], ggml_xdna2_insts_end[];
}
__asm__(
    ".pushsection .rodata\n.balign 64\n"
    ".globl ggml_xdna2_pdi\n.hidden ggml_xdna2_pdi\nggml_xdna2_pdi:\n.incbin \"" XDNA2_KERNEL_DIR "/gemm_bfp16_m512.pdi\"\n"
    ".globl ggml_xdna2_pdi_end\n.hidden ggml_xdna2_pdi_end\nggml_xdna2_pdi_end:\n.balign 64\n"
    ".globl ggml_xdna2_insts\n.hidden ggml_xdna2_insts\nggml_xdna2_insts:\n.incbin \"" XDNA2_KERNEL_DIR "/gemm_bfp16_m512.insts.bin\"\n"
    ".globl ggml_xdna2_insts_end\n.hidden ggml_xdna2_insts_end\nggml_xdna2_insts_end:\n.popsection\n");

namespace {

using clk = std::chrono::steady_clock;
using xdna2::Bo;

struct Stats {
    uint64_t runs = 0, macs = 0, refused = 0;
    double pack = 0, npu = 0, copy = 0, weights = 0;
};

using dev_by_type_t = ggml_backend_dev_t (*)(enum ggml_backend_dev_type);

// ggml_backend_dev_by_type, from the loaded library that has it and uses the same libggml-base as this one. A
// module links libggml-base only, and ggml's loader drops one with an undefined symbol; the name of the
// library varies (libggml.so, libggml.so.0, a program that links ggml in), and a Python host loads it
// RTLD_LOCAL, perhaps beside another ggml.
dev_by_type_t find_dev_by_type() {
    std::vector<std::string> loaded;
    dl_iterate_phdr([](dl_phdr_info * info, size_t, void * out) {
        static_cast<std::vector<std::string> *>(out)->emplace_back(info->dlpi_name != nullptr ? info->dlpi_name : "");
        return 0;
    }, &loaded);
    // Not in the callback: it runs under a lock that a dlopen elsewhere takes in the other order.
    for (const std::string & name : loaded) {
        void * h = dlopen(name.empty() ? nullptr : name.c_str(), RTLD_LAZY | RTLD_NOLOAD);
        if (h == nullptr) continue;
        void * f = dlsym(h, "ggml_backend_dev_by_type");
        const bool ours = dlsym(h, "ggml_backend_dev_init") == reinterpret_cast<void *>(ggml_backend_dev_init);
        dlclose(h);
        if (f != nullptr && ours) return reinterpret_cast<dev_by_type_t>(f);
    }
    return nullptr;
}

// Whoever waits is next: a thread that computes product after product would take a std::mutex again before a
// waiter woke, and hold up a fork for as long as it computes.
class FairMutex {
public:
    void lock() {
        next_.lock();
        mu_.lock();
        next_.unlock();
    }
    void unlock() { mu_.unlock(); }
    // Both, for a fork: the child must find neither held by a thread it does not have.
    void lock_all() { next_.lock(), mu_.lock(); }
    void unlock_all() { mu_.unlock(), next_.unlock(); }

private:
    std::mutex next_, mu_;
};

struct Weight {
    int64_t k, n;            // of the ggml weight
    size_t bytes;            // it takes, from its address
    std::unique_ptr<Bo> bo;  // null: the NPU cannot have it, and its products are the CPU's
};

struct Runtime {
    std::string unavailable;
    dev_by_type_t dev_by_type = find_dev_by_type();
    std::atomic<int> n_threads{int(std::max(1u, std::thread::hardware_concurrency() / 2))};  // of the CPU fallback
    std::atomic<bool> broken{false};
    FairMutex mu;  // everything below: one program, one command at a time
    std::unique_ptr<xdna2::Device> dev;
    std::unique_ptr<xdna2::Gemm> gemm;
    std::unique_ptr<Bo> a, c;
    std::unordered_map<const void *, Weight> weights;  // by the address of the ggml weight
    Stats stats;
    ggml_backend_t cpu = nullptr;

    Runtime() {
        if (dev_by_type == nullptr) {
            unavailable = "ggml's device registry was not found";
            return;
        }
        try {
            xdna2::Device probe;
        } catch (const std::exception & e) {
            unavailable = e.what();
        }
    }
    // Everything on the NPU, the open device included. The next product opens it again.
    void close() {
        gemm.reset();  // first, as it stops a command that may still use the buffers
        weights.clear();
        a.reset();
        c.reset();
        dev.reset();
    }
    void open() {
        if (dev == nullptr) dev = std::make_unique<xdna2::Device>();
        if (gemm == nullptr)
            gemm = std::make_unique<xdna2::Gemm>(*dev, ggml_xdna2_pdi, size_t(ggml_xdna2_pdi_end - ggml_xdna2_pdi), ggml_xdna2_insts,
                                                 size_t(ggml_xdna2_insts_end - ggml_xdna2_insts));
    }
};

// Never destroyed: a buffer may be freed after this library's destructors ran, and the kernel frees what an
// exiting process holds on the NPU.
//
// FORK. The driver ties an open device to the memory of the process that opened it. A child that uses the
// one it inherited gets wrong results, destroys the parent's context, or hangs the NPU for the whole machine
// until the driver is reset. So nothing is open across a fork: the parent closes everything first, and each process
// opens its own at its next product.
Runtime & runtime() {
    static Runtime & rt = *[] {
        static Runtime * made = new Runtime;
        if (made->unavailable.empty()) {
            pthread_atfork([] { made->mu.lock_all(); made->close(); }, [] { made->mu.unlock_all(); }, [] { made->mu.unlock_all(); });
            if (getenv("GGML_XDNA2_STATS") != nullptr) atexit([] {
                const Stats & s = made->stats;
                fprintf(stderr, "ggml-xdna2: %llu products, %.1f GMAC, %llu given back to the CPU; ms: pack %.1f, NPU %.1f, copy %.1f, weights %.1f\n",
                        (unsigned long long) s.runs, double(s.macs) / 1e9, (unsigned long long) s.refused, s.pack * 1e3, s.npu * 1e3,
                        s.copy * 1e3, s.weights * 1e3);
            });
        }
        return made;
    }();
    return rt;
}

double since(clk::time_point & t) {
    const clk::time_point now = clk::now();
    const double s = std::chrono::duration<double>(now - t).count();
    t = now;
    return s;
}

// ---- buffers: host memory that knows when the packed copies of its weights are stale ----

struct HostBuffer {
    void * data;
    size_t size;
    std::atomic<bool> packed{false};  // something in it was, once
};

ggml_backend_buffer_type_t xdna2_buffer_type();

void forget(ggml_backend_buffer_t b, const void * begin, size_t size) {
    if (!static_cast<HostBuffer *>(b->context)->packed) return;
    Runtime & rt = runtime();
    std::lock_guard<FairMutex> lock(rt.mu);
    const uint8_t * lo = static_cast<const uint8_t *>(begin);
    for (auto it = rt.weights.begin(); it != rt.weights.end();) {
        const uint8_t * p = static_cast<const uint8_t *>(it->first);
        it = p < lo + size && lo < p + it->second.bytes ? rt.weights.erase(it) : std::next(it);
    }
}

void buffer_free(ggml_backend_buffer_t b) {
    HostBuffer * h = static_cast<HostBuffer *>(b->context);
    forget(b, h->data, h->size);
    ggml_aligned_free(h->data, h->size);
    delete h;
}
void * buffer_get_base(ggml_backend_buffer_t b) { return static_cast<HostBuffer *>(b->context)->data; }
void buffer_memset_tensor(ggml_backend_buffer_t b, ggml_tensor * t, uint8_t v, size_t off, size_t size) {
    std::memset(static_cast<uint8_t *>(t->data) + off, v, size);
    forget(b, static_cast<uint8_t *>(t->data) + off, size);
}
void buffer_set_tensor(ggml_backend_buffer_t b, ggml_tensor * t, const void * src, size_t off, size_t size) {
    std::memcpy(static_cast<uint8_t *>(t->data) + off, src, size);
    forget(b, static_cast<uint8_t *>(t->data) + off, size);
}
void buffer_get_tensor(ggml_backend_buffer_t, const ggml_tensor * t, void * dst, size_t off, size_t size) {
    std::memcpy(dst, static_cast<const uint8_t *>(t->data) + off, size);
}
void buffer_clear(ggml_backend_buffer_t b, uint8_t v) {
    HostBuffer * h = static_cast<HostBuffer *>(b->context);
    forget(b, h->data, h->size);
    std::memset(h->data, v, h->size);
}

const ggml_backend_buffer_i buffer_iface = {
    /* .free_buffer   = */ buffer_free,
    /* .get_base      = */ buffer_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ buffer_memset_tensor,
    /* .set_tensor    = */ buffer_set_tensor,
    /* .get_tensor    = */ buffer_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ buffer_clear,
    /* .reset         = */ nullptr,
};

const char * buft_get_name(ggml_backend_buffer_type_t) { return "XDNA2"; }
ggml_backend_buffer_t buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * p = ggml_aligned_malloc(size);
    if (p == nullptr) return nullptr;
    return ggml_backend_buffer_init(buft, buffer_iface, new HostBuffer{p, size, {false}}, size);
}
size_t buft_get_alignment(ggml_backend_buffer_type_t) { return 64; }
bool buft_is_host(ggml_backend_buffer_type_t) { return true; }

// ---- the op ----

// Below this the CPU is done first: a product costs the NPU 0.11 ms however small, and 1024x1024 by 16 rows
// is a tie with four Zen 5 cores (Ryzen AI 9 HX 370; tests/gate/test_xdna2_backend K N ROWS measures it).
int64_t min_macs() {
    static const int64_t v = [] {
        const char * e = getenv("GGML_XDNA2_MIN_MMACS");
        return (e != nullptr ? atoll(e) : 32) * 1000000;
    }();
    return v;
}

bool mul_mat_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0], * x = op->src[1];
    if (w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) return false;
    // A weight: a leaf in this backend's own buffer, which is what tells us when its packed copy dies. One
    // with no buffer yet may still be put in the CPU's.
    if (w->op != GGML_OP_NONE || w->view_src != nullptr || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w)) return false;
    if (w->buffer == nullptr || w->buffer->buft != xdna2_buffer_type() || w->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) return false;
    if (x->nb[0] != sizeof(float) || !(ggml_is_contiguous(x) || (x->ne[2] == 1 && x->ne[3] == 1)) || !ggml_is_contiguous(op)) return false;
    const int64_t k = w->ne[0], n = w->ne[1], rows = ggml_nrows(x);
    if (k > 32768 || n > 131072 || k * n * rows < min_macs()) return false;
    // Outputs are padded to 512 and paid for: refuse a matrix that is mostly padding.
    return n * 2 >= xdna2::pad_to(n, xdna2::N_ALIGN);
}

Bo & grown(Runtime & rt, std::unique_ptr<Bo> & bo, size_t bytes) {
    if (!bo || bo->size() < bytes) {
        bo.reset();
        bo = std::make_unique<Bo>(*rt.dev, (bytes + 4095) / 4096 * 4096, xdna2::uapi::BO_SHARE);
        std::memset(bo->data(), 0, bo->size());
        bo->to_device(bo->size());
    }
    return *bo;
}

// The packed copy of a weight, made on first use. Null if the NPU cannot have it: BFP16 holds no NaN or
// infinity, and memory can run out.
Bo * packed_weight(Runtime & rt, const ggml_tensor * w, const xdna2::Shape & s) {
    const auto known = rt.weights.find(w->data);
    if (known != rt.weights.end() && known->second.k == w->ne[0] && known->second.n == w->ne[1]) return known->second.bo.get();
    Weight & made = rt.weights[w->data];
    made = {w->ne[0], w->ne[1], ggml_nbytes(w), nullptr};
    static_cast<HostBuffer *>(w->buffer->context)->packed = true;
    try {
        auto bo = std::make_unique<Bo>(*rt.dev, (s.weight_bytes() + 4095) / 4096 * 4096, xdna2::uapi::BO_SHARE);
        if (!xdna2::pack_weights_q8_0(static_cast<const uint8_t *>(w->data), w->ne[0], w->ne[1], bo->data())) return nullptr;
        bo->to_device(s.weight_bytes());
        made.bo = std::move(bo);
    } catch (const std::exception & e) {
        GGML_LOG_WARN("ggml-xdna2: %s stays on the CPU: %s\n", w->name, e.what());
    }
    return made.bo.get();
}

// False if the weight or an activation is something the NPU cannot take: nothing it did wrong, and the CPU
// gives the answer ggml would. Throws when the NPU itself fails.
bool mul_mat(Runtime & rt, ggml_tensor * dst) {
    const ggml_tensor * w = dst->src[0], * x = dst->src[1];
    const int64_t k = w->ne[0], n = w->ne[1], rows = ggml_nrows(x);
    const xdna2::Shape s{xdna2::pad_to(k, xdna2::TILE), xdna2::pad_to(n, xdna2::N_ALIGN)};
    clk::time_point t = clk::now();
    rt.open();
    Bo * const packed = packed_weight(rt, w, s);
    if (packed == nullptr) return false;
    rt.stats.weights += since(t);

    // nb[1] of a contiguous tensor means nothing when ne[1] is 1.
    const size_t stride = ggml_is_contiguous(x) ? size_t(k) * sizeof(float) : x->nb[1];
    const int64_t max_rows = xdna2::Gemm::MAX_TILES * xdna2::TILE, group_rows = xdna2::GROUP_TILES * xdna2::TILE;
    for (int64_t first = 0; first < rows; first += max_rows) {
        const int64_t m = std::min(max_rows, rows - first), tiles = xdna2::pad_to(m, xdna2::TILE) / xdna2::TILE;
        const int64_t groups = xdna2::pad_to(tiles, xdna2::GROUP_TILES) / xdna2::GROUP_TILES;
        Bo & a = grown(rt, rt.a, size_t(groups) * s.group_stride());
        Bo & c = grown(rt, rt.c, s.output_bytes(tiles));
        for (int64_t g = 0; g < groups; g++) {
            uint8_t * at = a.data() + size_t(g) * s.group_stride();
            const int64_t r0 = g * group_rows, mg = std::min(group_rows, m - r0);
            // Shape header: K tiles, N tiles per column, layout, 64-row tiles - 1, weight mode 1 (BFP16).
            const uint32_t control[16] = {uint32_t(s.k / xdna2::TILE), uint32_t(s.n / xdna2::N_ALIGN), 0,
                                          uint32_t(xdna2::pad_to(mg, xdna2::TILE) / xdna2::TILE - 1), 1};
            std::memcpy(at, control, sizeof(control));
            const uint8_t * src = static_cast<const uint8_t *>(x->data) + size_t(first + r0) * stride;
            if (!xdna2::pack_activations(src, stride, mg, k, s.plane_bytes(xdna2::GROUP_TILES), at + xdna2::SLICE_BYTES))
                return false;
        }
        a.to_device(size_t(groups) * s.group_stride());
        rt.stats.pack += since(t);
        rt.gemm->run(s, tiles, a, *packed, c);
        rt.stats.npu += since(t);
        c.from_device(s.output_bytes(tiles));
        const float * out = reinterpret_cast<const float *>(c.data());
        for (int64_t i = 0; i < m; i++)
            std::memcpy(static_cast<float *>(dst->data) + (first + i) * n, out + i * s.n, size_t(n) * sizeof(float));
        rt.stats.copy += since(t);
    }
    rt.stats.runs++;
    rt.stats.macs += uint64_t(k * n * rows);
    return true;
}

// ---- backend ----

const char * backend_get_name(ggml_backend_t) { return "XDNA2"; }
void backend_free(ggml_backend_t backend) { delete backend; }

// One node on the CPU backend, for a product the NPU did not do.
ggml_status compute_on_cpu(Runtime & rt, ggml_cgraph * cgraph, int i) {
    rt.stats.refused++;
    ggml_backend_dev_t dev = rt.dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (rt.cpu == nullptr && dev != nullptr) rt.cpu = ggml_backend_dev_init(dev, nullptr);
    if (rt.cpu == nullptr) {
        GGML_LOG_ERROR("ggml-xdna2: no CPU backend for a product the NPU did not do\n");
        return GGML_STATUS_FAILED;
    }
    const auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_set_n_threads"));
    if (set_threads != nullptr) set_threads(rt.cpu, rt.n_threads);
    ggml_cgraph view = ggml_graph_view(cgraph, i, i + 1);
    return ggml_backend_graph_compute(rt.cpu, &view);
}

ggml_status backend_graph_compute(ggml_backend_t, ggml_cgraph * cgraph) {
    Runtime & rt = runtime();
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_op_is_empty(node->op)) continue;
        if (node->op != GGML_OP_MUL_MAT) GGML_ABORT("ggml-xdna2: unsupported op %s", ggml_op_desc(node));
        std::lock_guard<FairMutex> lock(rt.mu);
        if (!rt.broken) {
            try {
                if (mul_mat(rt, node)) continue;
            } catch (const std::exception & e) {
                // Whatever went wrong, the next graph's products go straight to the CPU.
                rt.broken = true;
                rt.close();
                GGML_LOG_WARN("ggml-xdna2: using the CPU from here on: %s\n", e.what());
            }
        }
        const ggml_status st = compute_on_cpu(rt, cgraph, i);
        if (st != GGML_STATUS_SUCCESS) return st;
    }
    return GGML_STATUS_SUCCESS;
}

const ggml_backend_i backend_iface = {
    /* .get_name            = */ backend_get_name,
    /* .free                = */ backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ nullptr,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ backend_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

ggml_guid_t backend_guid() {
    static ggml_guid guid = {0x78, 0x64, 0x6e, 0x61, 0x32, 0x2d, 0x67, 0x65, 0x6d, 0x6d, 0x2d, 0x6c, 0x6f, 0x6f, 0x6d, 0x31};
    return &guid;
}

// ---- device ----

ggml_backend_reg_t xdna2_reg();

const char * dev_get_name(ggml_backend_dev_t) { return "XDNA2"; }
const char * dev_get_description(ggml_backend_dev_t) { return "AMD XDNA 2 NPU"; }
// Its memory is the CPU's. Zero, as ggml-blas reports: an engine asking whether a model fits is not told no.
void dev_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = 0; }
enum ggml_backend_dev_type dev_get_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; }
void dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name = dev_get_name(dev);
    props->description = dev_get_description(dev);
    props->type = dev_get_type(dev);
    dev_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {};
}
ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char *) {
    return new ggml_backend{/* .guid = */ backend_guid(), /* .iface = */ backend_iface, /* .device = */ dev, /* .context = */ nullptr};
}
ggml_backend_buffer_type_t dev_get_buffer_type(ggml_backend_dev_t) { return xdna2_buffer_type(); }
bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE: return true;
        case GGML_OP_MUL_MAT: return !runtime().broken && mul_mat_supported(op);
        default: return false;
    }
}
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) { return ggml_backend_buft_is_host(buft); }

const ggml_backend_device_i device_iface = {
    /* .get_name             = */ dev_get_name,
    /* .get_description      = */ dev_get_description,
    /* .get_memory           = */ dev_get_memory,
    /* .get_type             = */ dev_get_type,
    /* .get_props            = */ dev_get_props,
    /* .init_backend         = */ dev_init_backend,
    /* .get_buffer_type      = */ dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ dev_supports_op,
    /* .supports_buft        = */ dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

ggml_backend_device & the_device() {
    static ggml_backend_device dev = {/* .iface = */ device_iface, /* .reg = */ xdna2_reg(), /* .context = */ nullptr};
    return dev;
}

ggml_backend_buffer_type_t xdna2_buffer_type() {
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ buft_get_name,
            /* .alloc_buffer     = */ buft_alloc_buffer,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ buft_get_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ buft_is_host,
        },
        /* .device  = */ &the_device(),
        /* .context = */ nullptr,
    };
    return &buft;
}

// ---- registry ----

const char * reg_get_name(ggml_backend_reg_t) { return "XDNA2"; }
size_t reg_get_device_count(ggml_backend_reg_t) {
    Runtime & rt = runtime();
    static std::atomic<bool> said{false};
    if (!rt.unavailable.empty() && !said.exchange(true)) GGML_LOG_INFO("ggml-xdna2: no device: %s\n", rt.unavailable.c_str());
    return rt.unavailable.empty() ? 1 : 0;
}
ggml_backend_dev_t reg_get_device(ggml_backend_reg_t, size_t index) {
    GGML_ASSERT(index == 0);
    return &the_device();
}

// The host's thread count, for the products that fall back to the CPU.
void set_n_threads(ggml_backend_t, int n) { runtime().n_threads = std::max(1, n); }
void * reg_get_proc_address(ggml_backend_reg_t, const char * name) {
    return std::strcmp(name, "ggml_backend_set_n_threads") == 0 ? reinterpret_cast<void *>(set_n_threads) : nullptr;
}

const ggml_backend_reg_i reg_iface = {
    /* .get_name         = */ reg_get_name,
    /* .get_device_count = */ reg_get_device_count,
    /* .get_device       = */ reg_get_device,
    /* .get_proc_address = */ reg_get_proc_address,
};

ggml_backend_reg_t xdna2_reg() {
    static ggml_backend_reg reg = {/* .api_version = */ GGML_BACKEND_API_VERSION, /* .iface = */ reg_iface, /* .context = */ nullptr};
    return &reg;
}

}  // namespace

extern "C" {
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_xdna2_reg(void);
}
ggml_backend_reg_t ggml_backend_xdna2_reg(void) { return xdna2_reg(); }

GGML_BACKEND_DL_IMPL(ggml_backend_xdna2_reg)
