#pragma once

#include <ggml-backend.h>
#include <ggml-cpp.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace loom {

// ---------------------------------------------------------------------------------------------------
// WHICH DEVICE A GRAPH RUNS ON (BACKLOG.md P4.7)
// ---------------------------------------------------------------------------------------------------
// Everything below this line in the engine takes a `Backends`, not a `ggml_backend_t`, and the whole
// difference between the two is the second handle: where the ops the chosen device CANNOT run go.
//
// A device backend is never complete. Vulkan has no CUSTOM op at all, so the five host callbacks this
// engine registers through ggml_map_custom (RSQRT, ATAN, ATAN2, POW, SHAPE -- see primitives_basic.cpp
// for why each has no native ggml counterpart) can only ever run on a CPU, and a Kokoro or a VITS graph
// contains them by the hundred. That is not a gap to be closed by writing more shaders: `ggml_map_custom`
// takes a C function pointer, so there is nothing for a GPU backend to dispatch. The engine therefore
// carries a CPU backend alongside the device one whenever a device one is in play, and hands the pair to
// `ggml_backend_sched`, which is exactly the component that decides per node which of the two runs it.
//
// A CPU-only `Backends` (`fallback == nullptr`) is the pre-P4.7 engine unchanged, down to the allocator:
// GraphBuilder keeps its plain `ggml_gallocr` for that case rather than routing a single-backend graph
// through a scheduler that would have nothing to schedule. See graph_builder.h.
struct Backends {
    // What weights, declared inputs, the KV/conv caches and retained outputs are allocated on, and what
    // runs every op it supports. Never null in a usable Backends.
    ggml_backend_t primary = nullptr;
    // The CPU, when `primary` is not already one; null otherwise. Non-owning, like `primary`: a Device
    // (or a test's own ggml_backend_ptr) owns both, and must outlive everything holding this.
    ggml_backend_t fallback = nullptr;
    // Backends BETWEEN `primary` and the CPU: accelerators whose tensors live in host memory, so that
    // a node the primary cannot run has somewhere better than the CPU to land (BACKLOG.md P4.8b).
    //
    // The reason this is worth having is narrower than it looks, and worth stating so it is not
    // over-applied. A host accelerator does NOT take work away from the primary: BLAS implements
    // roughly MUL_MAT/OUT_PROD, a strict subset of what every GPU backend does, so with a GPU primary
    // it can claim nothing the GPU had not already claimed. What it does is improve the FALLBACK --
    // when a node drops out of the primary its data has to reach host memory anyway, and once it is
    // there, running a large matmul through OpenBLAS beats running it through the plain CPU kernel at
    // no extra transfer. That predicts where this pays: a primary with thin op coverage, i.e. an NPU.
    //
    // Only host-memory accelerators belong here, never a second discrete device. ggml has no general
    // peer-to-peer path, so a copy between two discrete backends goes through host memory in both
    // directions -- four transfers where falling back to the CPU costs two.
    std::vector<ggml_backend_t> assists;
    // The thread count the Device that owns these gave its CPU backends when it opened (Device::cpu_threads),
    // and what a ScopedCpuThreads on one of them puts back when it ends. 0 when the backends are not a
    // Device's, or the Device left ggml's own count: the guard then goes back to `default_cpu_thread_count()`.
    int cpu_threads = 0;

    Backends() = default;
    // Implicit on purpose. Every call site that passed a bare `ggml_backend_t` before this existed --
    // which is every test in the suite, and every embedding host -- keeps compiling and keeps meaning
    // exactly what it meant: one backend, no scheduler, no fallback.
    Backends(ggml_backend_t backend) : primary(backend) {}
    Backends(ggml_backend_t compute_backend, ggml_backend_t cpu_fallback)
        : primary(compute_backend), fallback(cpu_fallback) {}
    Backends(ggml_backend_t compute_backend, std::vector<ggml_backend_t> assist_backends,
             ggml_backend_t cpu_fallback)
        : primary(compute_backend), fallback(cpu_fallback), assists(std::move(assist_backends)) {}

    // Whether a graph built against this needs `ggml_backend_sched` rather than a plain gallocr. The
    // `fallback != primary` half matters: `Device::open("cpu")` resolves both to the same CPU backend
    // rather than special-casing itself, and scheduling the CPU against itself is pure overhead.
    bool hybrid() const { return fallback != nullptr && fallback != primary; }

    // Exactly what `ggml_backend_sched_new` is handed, in the order it is handed: the primary first,
    // then any assists, and the CPU LAST -- which ggml asserts, because its split planner treats the
    // final backend as the one able to run anything. Nulls and duplicates are dropped here so that no
    // caller has to think about either.
    std::vector<ggml_backend_t> schedule_order() const {
        std::vector<ggml_backend_t> order;
        order.reserve(assists.size() + 2);
        if (primary != nullptr) order.push_back(primary);
        for (ggml_backend_t assist : assists) {
            if (assist != nullptr && assist != primary && assist != fallback) order.push_back(assist);
        }
        if (hybrid()) order.push_back(fallback);
        return order;
    }
};

// One entry per device the LINKED-IN ggml backends report -- the CPU is always among them. What
// `loom_cli --list-devices` prints, and what a host needs to offer a choice.
struct DeviceInfo {
    std::string name;        // ggml's own device name, and what Device::open() accepts: "CPU", "Vulkan0", ...
    std::string description; // human-readable, e.g. "AMD Radeon Vega 3 Graphics (RADV RAVEN2)"
    bool is_cpu = false;
    // ggml reports these only for devices that track them; both are 0 when it does not.
    size_t memory_free = 0;
    size_t memory_total = 0;
};

// Tell the engine where to find dynamically loaded backends, for a build configured with
// GGML_BACKEND_DL (where every backend, the CPU included, is a .so found at run time rather than linked).
//
// ggml searches the executable's directory and the current directory by default. That is right for
// loom_cli and wrong for an embedded host: inside a Python interpreter the executable is `python`, and
// the current directory belongs to the caller. A host that ships backends alongside itself passes their
// directory here, before the first Device::open or available_devices() -- or after, which also works,
// since the next call sweeps whatever has been added since.
//
// Directories added here are searched BEFORE ggml's own defaults, and adding the same one twice is
// harmless. Has no effect on a build with backends linked in: those register themselves.
void add_backend_search_path(const std::string& dir);

// The buffer type a model's weights go in on `dev` (P4.47): the device's own, except on a device whose
// tensors are host memory and which also offers a host buffer type -- ggml-vc4, whose own buffers are
// the GPU's 64 MB pool and whose kernels read weights only through copies in their own layouts, kept in
// that pool while it has room. Its weights then stay in RAM and take none of the pool. No other ggml
// device has both: the CPU, BLAS and Metal offer no host buffer type, and the GPU backends that do
// (Vulkan, CUDA, SYCL) have buffers of their own that are not host memory.
ggml_backend_buffer_type_t weights_buffer_type(ggml_backend_dev_t dev);

// The buffer type for what loom keeps on `backend` around its graphs -- the KV and conv-state caches,
// retained outputs, declared inputs (P4.47): the backend's own, except on a device whose weights
// weights_buffer_type moved to RAM. There, the CPU's, which leaves that device's pool to the
// scheduler's compute buffers -- what its kernels write into. Measured on Pocket TTS 18m under
// ggml-vc4: a 32 MB KV cache and the codec's 28 MB compute buffer held 61 of the 64 MB, and the QPUs
// lost the codec's convolutions, which 7m (an 8 MB cache) runs on them. Not the device's host buffer
// type: ggml-vc4 caches a copy of what it reads there by address, as weights that never change.
ggml_backend_buffer_type_t state_buffer_type(ggml_backend_t backend);

// Every registered device, in ggml's own registration order. Safe to call before any Device exists --
// it is what initializes the backend registry.
std::vector<DeviceInfo> available_devices();

// How many CPU threads a Device opened right now would run with, or 0 if this build would leave ggml's
// own `GGML_DEFAULT_N_THREADS` in place. Exposed so a host can report it and a test can check it; the
// engine applies it to the CPU backend itself, and nothing has to call this.
//
// `$LOOM_N_THREADS` first, then this machine's PHYSICAL core count -- not its logical CPU count, which
// on an SMT part is up to 2x too many and measurably slower (P4.30b, Epic-05 SS2). On Linux the count
// respects the process's CPU affinity, so `taskset` and a cgroup cpuset are honoured. 0 means the
// topology could not be read: a platform with no branch here, or a container with no sysfs.
int default_cpu_thread_count();

// How many CPU threads a recurrent sweep's per-timestep cell graphs run on: `$LOOM_RECURRENT_THREADS`, else 1.
//
// A sweep computes one small graph per timestep (an LSTM cell is a 4H x (in + H) matrix-vector product and
// a few elementwise ops), and ggml's CPU backend, holding no threadpool, CREATED one for every compute and
// joined it after (`ggml_graph_compute`'s disposable pool) -- so N threads cost N - 1 thread creations per
// timestep for work one core does in microseconds. That was the measurement below; a Device can now keep a
// persistent pool (ADR-146, above 8 threads), and whether more than one thread pays for a sweep with it
// is not measured yet. Paradee's six BiLSTMs are ~1480 such graphs: on the Pi 4 the whole synthesis took
// 1.50 s at four threads, 1.14 s at two and 1.55 s at one, before this. A thread count changes no number
// here: ggml splits a product's ROWS across threads, never its reduction.
int recurrent_cpu_thread_count();

class CpuThreadPool;

// The CPU backend's thread count set to `n` for this object's lifetime, then put back to `restore`: the
// count the backend's Device gave it (`Backends::cpu_threads`). A `restore` of 0 means the engine's own,
// `default_cpu_thread_count()` read when the guard ends, or ggml's default where that is 0. A no-op on any
// backend that is not a CPU, or for n <= 0.
//
// Pass the Device's count where there is one. Re-reading the environment instead made a count the host
// set for one Device's open, `LOOM_N_THREADS=1` around a VAD's load, last only until that model's first
// recurrent sweep: from then on it ran on every core (loom.cpp#164, ADR-153).
//
// At n == 1 it also takes the backend's persistent pool off it (ADR-146) for its lifetime: a one-thread
// compute on a pool still takes the pool's mutex and wakes its workers, and a disposable pool of one
// thread creates none. rawi's per-step sweep, ~210 one-thread cell graphs a sentence, was 1-4% slower
// with the pool attached.
class ScopedCpuThreads {
public:
    ScopedCpuThreads(ggml_backend_t backend, int n, int restore = 0);
    ~ScopedCpuThreads();
    ScopedCpuThreads(const ScopedCpuThreads&) = delete;
    ScopedCpuThreads& operator=(const ScopedCpuThreads&) = delete;

private:
    ggml_backend_t backend_ = nullptr;
    int restore_ = 0;
    CpuThreadPool* detached_ = nullptr;
};

// Whether a Device opened right now, with no thread count of its own, gives each CPU backend a persistent
// threadpool (ADR-146): by default when it runs more than 8 threads (`default_cpu_thread_count()`), whatever
// the count with `LOOM_CPU_POOL=1`, never with `LOOM_CPU_POOL=0`, and never at one thread, which has no
// workers to keep. A Device given `n_threads` decides the same way at that count.
// Exposed so a host can report it and a test can check it.
//
// Without a pool, ggml's CPU backend creates its N - 1 workers at every graph compute and joins them at
// the end (`ggml_graph_compute`'s disposable pool). With one, the workers are created once, when the
// Device opens, and wait between computes: they spin for ggml's bounded `poll` (50 unless
// `LOOM_CPU_POOL_POLL` says otherwise) and then sleep, as the disposable pool's workers do inside a
// compute. A process that forks keeps working: the child computes on disposable pools (see backend.cpp).
bool persistent_cpu_threadpool();

struct CpuThreadPoolDeleter {
    void operator()(CpuThreadPool* pool) const;
};

// Owns the backends a `Backends` points at. One per host process is the intended shape: the backends it
// initializes are process-wide resources (a Vulkan device and queue, a CPU thread pool), and every
// GgufModel, cache and GraphBuilder built against it holds its handles without owning them, so it must
// outlive all of them.
class Device {
public:
    // `spec` is resolved in the order this project uses everywhere for something the machine can answer
    // for itself: the explicit argument first, then the `LOOM_DEVICE` environment variable, then
    // autodetection. The accepted spellings are:
    //
    //   "auto"  (or empty, with no LOOM_DEVICE) -- the best device present, ranked by WHAT IT IS and
    //                                             never by the order ggml registered it (see below).
    //                                             On a build with no device backend compiled in the
    //                                             only candidate is the CPU, so this behaves exactly
    //                                             as it did before any of this existed.
    //   "cpu"                                   -- the CPU, whatever else is available.
    //   "gpu"                                   -- an offload device with its own memory, preferring
    //                                             one the kernel confirms is a GPU; THROWS if there is
    //                                             none, because a caller who asked for one specifically
    //                                             is better served by an error than by a CPU run they
    //                                             did not ask for and cannot see.
    //   "npu" (or "accel")                      -- ALWAYS THROWS, with a message explaining why and
    //                                             what to type instead. ggml does not report NPU
    //                                             identity; see below.
    //   a device name ("Vulkan0", "CUDA0", ...) -- that device, matched case-insensitively against
    //                                             available_devices(); throws if absent.
    //
    // THE RANKING, and why it is not "the first non-CPU device" (BACKLOG.md P4.8b, P4.8e):
    //
    //   0  an offload device with its own memory  (a split against it costs a copy)
    //   1  an offload device in host memory       (BLAS; a split against it copies nothing)
    //   2  the CPU
    //
    // "the first non-CPU device registered" was the rule until 2026-08-14, and it is not a stable
    // notion: ggml registers backends in one order when they are linked in and a DIFFERENT order when
    // they are loaded dynamically. The same source on the same machine resolved "gpu" to Vulkan0 in a
    // linked build and to BLAS in a GGML_BACKEND_DL build -- and DL is what the Python wheels ship. A
    // ranking by what the device IS removes registration order from the answer entirely.
    //
    // WHY THERE IS NO NPU TIER, which is the question this ranking gets asked most: ggml's device enum
    // documents ACCEL as "accelerator devices intended to be used together with the CPU backend (e.g.
    // BLAS or AMX)" -- rank 1 here -- and GPU as "GPU device using dedicated memory". By that taxonomy
    // a discrete NPU IS a GPU, and all three of ggml's accelerator backends agree: ggml-openvino,
    // ggml-hexagon and ggml-et all return GGML_BACKEND_DEVICE_TYPE_GPU unconditionally. An NPU is
    // therefore not distinguishable from a GPU through this API, which is why "npu" throws rather than
    // guessing, and why a caller who knows their machine should name the device.
    //
    // Ties WITHIN a rank are broken in two steps, in this order:
    //
    //   1. Ask the KERNEL, and only when it can answer: a device reporting a PCI address
    //      (ggml_backend_dev_props::device_id) whose sysfs class is 0x03 is a display controller and
    //      wins. This is a promotion on positive evidence and never a demotion on its absence --
    //      ggml-metal, ggml-sycl, ggml-opencl, ggml-webgpu and ggml-cann are real GPU backends that
    //      report no address at all, and there is no sysfs off Linux.
    //   2. Then prefer a DISCRETE GPU over an INTEGRATED one, from ggml's own device type. On a
    //      machine with an iGPU and a discrete card the first step ties -- both are class 0x03 -- and
    //      registration order was picking the iGPU while the discrete card sat idle (BACKLOG.md P4.8j).
    //
    // The kernel check has to come FIRST. A type-first key would rank a backend that merely CLAIMS to
    // be a GPU -- ggml-openvino does, while driving an NPU or a CPU -- above a genuine iGPU the kernel
    // has vouched for.
    //
    // Where nothing separates two devices, registration order still decides and a caller with two such
    // devices should name the one it wants.
    //
    // Throws loom::Error on an unresolvable spec or a device that fails to initialize.
    static Device open(const std::string& spec = "");

    // The same, for a caller that knows how much its weights need (`GgufModel::weight_bytes()` on a
    // `load_metadata` model): under "auto", an offload device whose reported free memory cannot hold
    // them is passed over for the next one down the ranking, and `selection_note()` says so. Every
    // other spec resolves exactly as above -- a caller who NAMED a device gets that device, and
    // `GgufModel::load` refuses it with the numbers if the weights do not fit.
    //
    // WHY "auto" HAS TO ASK. A device that has run out does not reliably say so at allocation. RADV on
    // an APU accepts allocations past what GTT + VRAM can make resident and then fails the first
    // command submission, which ggml reports as `vk::Queue::submit: ErrorDeviceLost` -- for MOSS-TTS on
    // a Radeon Vega 3 (19.97 GB) that was the codec's first graph, 15 minutes into a synthesis, with
    // the 16.8 GB talker resident and the 4.3 GB codec loaded beside it.
    //
    // 0 means "unknown" and behaves exactly as open(spec).
    //
    // `n_threads` is how many threads the Device's CPU backends run with: the CPU itself on a CPU Device,
    // the CPU fallback on any other (ADR-153). The argument first, then `$LOOM_N_THREADS`, then this
    // machine's physical core count, read once, here: the count stays the Device's for its lifetime, and
    // whatever the environment says later does not change it. 0 means "not given"; a negative count
    // throws. `Device::open("cpu", 0, 1)` is a CPU Device on one thread.
    //
    // Why a host wants one per Device: a voice assistant runs a VAD, a wake word and a speech recognizer
    // in one process. The first two are graphs of microseconds, and at every core they wait at ggml's
    // barrier for the slowest thread: with one core busy elsewhere, Silero VAD on a Raspberry Pi 4 went
    // from 3.2% of real time on one thread to 93.9% on four (loom.cpp#164). The recognizer wants the cores.
    static Device open(const std::string& spec, size_t weight_bytes, int n_threads = 0);

    Backends backends() const {
        std::vector<ggml_backend_t> assist_handles;
        assist_handles.reserve(assists_.size());
        for (const ggml_backend_ptr& assist : assists_) assist_handles.push_back(assist.get());
        Backends out{primary_.get(), std::move(assist_handles), fallback_.get()};
        out.cpu_threads = cpu_threads_;
        return out;
    }
    // The selected device's ggml name and human-readable description -- what a host prints to say what
    // it is actually running on.
    const std::string& name() const { return name_; }
    const std::string& description() const { return description_; }
    bool is_cpu() const { return fallback_ == nullptr; }
    // Empty unless "auto" passed a device over for lack of memory; then one sentence naming it, what it
    // had free and what was needed. A host should surface it: the caller asked for the best device and
    // got a slower one, which nothing else tells them.
    const std::string& selection_note() const { return selection_note_; }
    // How many threads this Device's CPU backends run with (see open's `n_threads`), or 0 where it left
    // ggml's own count: no argument, no `$LOOM_N_THREADS`, and a topology this build could not read.
    int cpu_threads() const { return cpu_threads_; }

    Device(Device&&) = default;
    Device& operator=(Device&&) = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

private:
    Device() = default;

    ggml_backend_ptr primary_;
    // Held only when `primary_` is a device backend. Null for a CPU Device, which is what is_cpu() reads
    // and what keeps `backends().hybrid()` false there.
    ggml_backend_ptr fallback_;
    // Host-memory accelerators, held only when `primary_` is a device with its own memory. See
    // Backends::assists for why they are worth carrying and why a second discrete device is not.
    std::vector<ggml_backend_ptr> assists_;
    std::string name_;
    std::string description_;
    std::string selection_note_;
    int cpu_threads_ = 0;
    // One per CPU backend above, when persistent_cpu_threadpool(). Declared after the backends so it is
    // destroyed BEFORE them: a pool leaves the fork registry before the backend it names is freed.
    std::vector<std::unique_ptr<CpuThreadPool, CpuThreadPoolDeleter>> cpu_pools_;
};

} // namespace loom
