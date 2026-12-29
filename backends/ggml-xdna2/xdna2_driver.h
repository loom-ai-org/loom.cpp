// The amdxdna kernel driver (/dev/accel/accel*, in Linux since 6.14) spoken to directly, with no XRT: device
// and buffer objects, and one hardware context that runs the BFP16 GEMM program in kernels/.
//
// Ported from ggml-xdna (https://github.com/jeff-roche/ggml-xdna, MIT OR Apache-2.0), crates/xdna-driver.
// The structures are the kernel's include/uapi/drm/amdxdna_accel.h, restated here because the header is
// newer than most distributions' linux-headers.
#pragma once

#include "xdna2_bfp16.h"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <string>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace xdna2 {

namespace uapi {
struct create_hwctx { uint64_t ext, ext_flags, qos_p; uint32_t umq_bo, log_buf_bo, max_opc, num_tiles, mem_size, umq_doorbell, handle, syncobj; };
struct destroy_hwctx { uint32_t handle, pad; };
struct config_hwctx { uint32_t handle, param_type; uint64_t param_val; uint32_t param_val_size, pad; };
struct create_bo { uint64_t flags, vaddr, size; uint32_t type, handle; };
struct bo_info { uint64_t ext, ext_flags; uint32_t handle, pad; uint64_t map_offset, vaddr, xdna_addr; };
struct sync_bo { uint32_t handle, direction; uint64_t offset, size; };
struct exec_cmd { uint64_t ext, ext_flags; uint32_t hwctx, type; uint64_t cmd_handles, args; uint32_t cmd_count, arg_count; uint64_t seq; };
struct get_info { uint32_t param, buffer_size; uint64_t buffer; };
struct tile_metadata { uint16_t row_count, row_start, dma_channels, locks, event_regs, pad[3]; };
struct aie_metadata { uint32_t col_size; uint16_t cols, rows; uint32_t version_major, version_minor; tile_metadata core, mem, shim; };
struct qos { uint32_t gops, fps, dma_bandwidth, latency, frame_exec_time, priority; };
struct gem_close { uint32_t handle, pad; };
struct syncobj_destroy { uint32_t handle, pad; };
struct timeline_wait { uint64_t handles, points; int64_t timeout_nsec; uint32_t count, flags, first_signaled, pad; uint64_t deadline_nsec; };

constexpr unsigned long CREATE_HWCTX = _IOWR('d', 0x40, create_hwctx), DESTROY_HWCTX = _IOWR('d', 0x41, destroy_hwctx),
                        CONFIG_HWCTX = _IOWR('d', 0x42, config_hwctx), CREATE_BO = _IOWR('d', 0x43, create_bo),
                        BO_INFO = _IOWR('d', 0x44, bo_info), SYNC_BO = _IOWR('d', 0x45, sync_bo), EXEC_CMD = _IOWR('d', 0x46, exec_cmd),
                        GET_INFO = _IOWR('d', 0x47, get_info), GEM_CLOSE = _IOW('d', 0x09, gem_close),
                        SYNCOBJ_DESTROY = _IOWR('d', 0xC0, syncobj_destroy), TIMELINE_WAIT = _IOWR('d', 0xCA, timeline_wait);
constexpr uint32_t BO_SHARE = 1, BO_DEV_HEAP = 2, BO_DEV = 3, BO_CMD = 4;
constexpr uint32_t QUERY_AIE_METADATA = 1;
}  // namespace uapi

[[noreturn]] inline void fail(const std::string & what) { throw std::runtime_error(what + ": " + std::strerror(errno)); }

template <typename T> void xioctl(int fd, unsigned long request, T & arg, const char * what) {
    int r;
    do r = ioctl(fd, request, &arg); while (r < 0 && (errno == EINTR || errno == EAGAIN));
    if (r < 0) fail(what);
}

// The first NPU of this generation: AIE2P, eight columns of four cores (Strix, Strix Halo, Krackan). The
// program is compiled for that array, so an XDNA1 part (Phoenix, Hawk Point: five columns) is passed over.
class Device {
public:
    Device() {
        std::string why = "no /dev/accel device";
        if (DIR * d = opendir("/dev/accel")) {
            while (const dirent * e = readdir(d)) {
                if (std::strncmp(e->d_name, "accel", 5) != 0) continue;
                const std::string path = std::string("/dev/accel/") + e->d_name;
                const int f = open(path.c_str(), O_RDWR | O_CLOEXEC);
                if (f < 0) { why = path + ": " + std::strerror(errno); continue; }
                uapi::aie_metadata md{};
                uapi::get_info q{uapi::QUERY_AIE_METADATA, sizeof(md), reinterpret_cast<uint64_t>(&md)};
                if (ioctl(f, uapi::GET_INFO, &q) == 0 && md.cols >= 8 && md.core.row_count == 4) {
                    fd = f;
                    core_rows = md.core.row_count;
                    break;
                }
                why = path + " is not an XDNA 2 NPU";
                close(f);
            }
            closedir(d);
        }
        if (fd < 0) throw std::runtime_error(why);
    }
    ~Device() { close(fd); }
    Device(const Device &) = delete;
    Device & operator=(const Device &) = delete;

    int fd = -1;
    uint32_t core_rows = 0;
};

// A driver buffer object, mapped here and addressable by the NPU. CPU caches are not snooped: whoever wrote
// last calls to_device() / from_device().
class Bo {
public:
    Bo(Device & dev, size_t size, uint32_t type, bool map = true) : dev_(dev), size_(size) {
        uapi::create_bo c{0, 0, size, type, 0};
        xioctl(dev.fd, uapi::CREATE_BO, c, "amdxdna CREATE_BO");
        handle_ = c.handle;
        try {
            if (map) map_at(info().map_offset, type == uapi::BO_DEV_HEAP ? size : 0);
            // Asked after the mmap: a shared buffer has no NPU address until it is mapped (it reads as ~0,
            // and a program sent there hangs until the driver's timeout).
            address_ = info().xdna_addr;
            if (type != uapi::BO_CMD && (address_ == 0 || address_ == UINT64_MAX)) throw std::runtime_error("an NPU buffer has no device address");
        } catch (...) {
            release();
            throw;
        }
    }
    ~Bo() { release(); }
    Bo(const Bo &) = delete;
    Bo & operator=(const Bo &) = delete;

    void to_device(size_t bytes) { sync(0, bytes); }
    void from_device(size_t bytes) { sync(1, bytes); }
    uint8_t * data() const { return map_; }
    size_t size() const { return size_; }
    uint32_t handle() const { return handle_; }
    uint64_t address() const { return address_; }

private:
    uapi::bo_info info() const {
        uapi::bo_info i{};
        i.handle = handle_;
        xioctl(dev_.fd, uapi::BO_INFO, i, "amdxdna GET_BO_INFO");
        return i;
    }
    void sync(uint32_t direction, size_t bytes) {
        uapi::sync_bo s{handle_, direction, 0, bytes};
        xioctl(dev_.fd, uapi::SYNC_BO, s, "amdxdna SYNC_BO");
    }
    // The device heap must be mapped at an address aligned to its size: reserve twice that, map inside it.
    void map_at(uint64_t offset, size_t align) {
        void * p;
        if (align == 0) {
            p = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, dev_.fd, off_t(offset));
            if (p == MAP_FAILED) fail("mmap of an NPU buffer");
        } else {
            void * r = mmap(nullptr, size_ + align, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (r == MAP_FAILED) fail("reserving the NPU heap");
            const uintptr_t start = reinterpret_cast<uintptr_t>(r), at = (start + align - 1) / align * align;
            p = mmap(reinterpret_cast<void *>(at), size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, dev_.fd, off_t(offset));
            if (p == MAP_FAILED) {
                const int e = errno;
                munmap(r, size_ + align);
                errno = e;
                fail("mmap of the NPU heap");
            }
            if (at > start) munmap(r, at - start);
            if (start + align > at) munmap(reinterpret_cast<void *>(at + size_), start + align - at);
        }
        map_ = static_cast<uint8_t *>(p);
    }
    void release() {
        if (map_ != nullptr) munmap(map_, size_);
        uapi::gem_close c{handle_, 0};
        ioctl(dev_.fd, uapi::GEM_CLOSE, &c);
    }

    Device & dev_;
    size_t size_;
    uint32_t handle_ = 0;
    uint64_t address_ = 0;
    uint8_t * map_ = nullptr;
};

struct Shape {
    int64_t k, n;  // padded: multiples of TILE and N_ALIGN
    size_t plane_bytes(int64_t tiles) const { return size_t(k / TILE * tiles) * SLICE_BYTES; }
    size_t group_stride() const { return SLICE_BYTES + 4 * plane_bytes(GROUP_TILES); }
    size_t weight_bytes() const { return size_t(k / TILE * (n / TILE)) * TILE_BYTES; }
    size_t output_bytes(int64_t tiles) const { return size_t(n * TILE * tiles) * sizeof(float); }
};

// The instruction stream that comes with the program is a transaction for K = N = 2048: a register block
// write + address patch + poll + queue push per shim DMA transfer, then a wait per transfer. A shape is run by
// rewriting lengths, repeats, strides and addresses in a copy of it, one copy per group of GROUP_TILES tiles.
class Txn {
public:
    static constexpr size_t HEADER = 16, TRANSFER = 148, WAIT = 16, TRANSFERS = 24, BYTES = HEADER + TRANSFERS * (TRANSFER + WAIT);
    static constexpr int COLUMNS = 8, SLICES = 4;

    // Transfers 0-3 are the shape headers, 4-7 the activation planes, 8-15 weights and 16-23 outputs per column.
    Txn(const uint8_t * data, size_t size) : text_(data, data + size) {
        if (size != BYTES || word(8) != 5 * TRANSFERS || word(12) != BYTES) throw std::runtime_error("unrecognized NPU transaction");
        for (size_t i = 0; i < TRANSFERS; i++) {
            const size_t at = HEADER + i * TRANSFER;
            const uint32_t binding = i < 8 ? 0 : i < 16 ? 1 : 2, reg = word(at + 72), base = word(at + 8);
            if (word(at) != 1 || word(at + 48) != 0x81 || word(at + 80) != binding || reg < base || reg - base > 24)
                throw std::runtime_error("unrecognized NPU transaction");
            target_[i] = at + 16 + (reg - base);
        }
    }

    static size_t bytes(int64_t groups) { return HEADER + size_t(groups) * (BYTES - HEADER); }

    // The activation, weight and output addresses are the buffers' own; the outputs of each group follow
    // the last group's. `tiles` 64-row tiles in total.
    void write(uint8_t * out, const Shape & s, int64_t tiles, uint64_t a, uint64_t w, uint64_t c) const {
        const int64_t groups = pad_to(tiles, GROUP_TILES) / GROUP_TILES;
        std::memcpy(out, text_.data(), HEADER);
        put(out, 8, uint32_t(5 * TRANSFERS * groups));
        put(out, 12, uint32_t(bytes(groups)));
        for (int64_t g = 0; g < groups; g++) {
            uint8_t * o = out + size_t(g) * (BYTES - HEADER);  // offsets below include the header
            std::memcpy(o + HEADER, text_.data() + HEADER, BYTES - HEADER);
            const int64_t t = std::min(GROUP_TILES, tiles - g * GROUP_TILES);
            const uint64_t ag = a + uint64_t(g) * s.group_stride(), cg = c + uint64_t(g) * s.output_bytes(GROUP_TILES);
            for (int r = 0; r < SLICES; r++) {
                address(o, size_t(r), ag);
                const size_t at = HEADER + size_t(SLICES + r) * TRANSFER;
                put(o, at + 16, uint32_t(s.plane_bytes(t) / 4));
                put(o, at + 140, (word(at + 140) & ~(0xffu << 16)) | uint32_t(s.n / N_ALIGN - 1) << 16);
                address(o, size_t(SLICES + r), ag + SLICE_BYTES + uint64_t(r) * s.plane_bytes(GROUP_TILES));
            }
            for (int col = 0; col < COLUMNS; col++) {
                const size_t wi = size_t(2 * SLICES + col), ci = wi + COLUMNS, wt = HEADER + wi * TRANSFER, ct = HEADER + ci * TRANSFER;
                put(o, wt + 16, uint32_t(s.weight_bytes() / COLUMNS / 4));
                address(o, wi, w + uint64_t(col) * (s.weight_bytes() / COLUMNS));
                put(o, ct + 16, uint32_t(s.output_bytes(t) / COLUMNS / 4));
                put(o, ct + 32, (word(ct + 32) & ~((0x3ffu << 20) | 0xfffffu)) | uint32_t(TILE * t) << 20 | uint32_t(s.n - 1));
                address(o, ci, cg + uint64_t(col) * uint64_t(s.n / COLUMNS) * sizeof(float));
            }
        }
    }

private:
    uint32_t word(size_t at) const { uint32_t v; std::memcpy(&v, text_.data() + at, 4); return v; }
    static void put(uint8_t * o, size_t at, uint32_t v) { std::memcpy(o + at, &v, 4); }
    void address(uint8_t * o, size_t transfer, uint64_t v) const {
        v += 0x80000000ull;  // where the array sees DDR
        std::memcpy(o + target_[transfer], &v, 8);
    }

    std::vector<uint8_t> text_;
    size_t target_[TRANSFERS] = {};
};

// The configured array. One command in flight; the caller serialises.
class Gemm {
public:
    static constexpr int64_t MAX_TILES = 32;  // per run(), so 2048 rows

    Gemm(Device & dev, const uint8_t * pdi, size_t pdi_size, const uint8_t * insts, size_t insts_size)
        : dev_(dev), txn_(insts, insts_size), heap_(dev, HEAP_BYTES, uapi::BO_DEV_HEAP), pdi_(dev, pdi_size, uapi::BO_DEV, false),
          insts_(dev, Txn::bytes(MAX_TILES / GROUP_TILES), uapi::BO_DEV, false), command_(dev, 4096, uapi::BO_CMD) {
        std::memcpy(in_heap(pdi_), pdi, pdi_size);
        pdi_.to_device(pdi_size);
        uapi::qos qos{};
        uapi::create_hwctx c{};
        c.qos_p = reinterpret_cast<uint64_t>(&qos);
        c.umq_bo = c.log_buf_bo = UINT32_MAX;
        c.max_opc = 2048;
        c.num_tiles = Txn::COLUMNS * dev.core_rows;
        xioctl(dev.fd, uapi::CREATE_HWCTX, c, "amdxdna CREATE_HWCTX");
        ctx_ = c.handle;
        syncobj_ = c.syncobj;
        try {
            const uint32_t cu[4] = {1, 0, pdi_.handle(), 0};  // one compute unit: the program, function 0
            uapi::config_hwctx cfg{ctx_, 0, reinterpret_cast<uint64_t>(cu), sizeof(cu), 0};
            xioctl(dev.fd, uapi::CONFIG_HWCTX, cfg, "amdxdna CONFIG_HWCTX");
        } catch (...) {
            release();
            throw;
        }
    }
    ~Gemm() { release(); }
    Gemm(const Gemm &) = delete;
    Gemm & operator=(const Gemm &) = delete;

    // out[tiles * 64][n] = a * w, all three synchronised by the caller.
    void run(const Shape & s, int64_t tiles, const Bo & a, const Bo & w, const Bo & c) {
        const size_t bytes = Txn::bytes(pad_to(tiles, GROUP_TILES) / GROUP_TILES);
        txn_.write(in_heap(insts_), s, tiles, a.address(), w.address(), c.address());
        insts_.to_device(bytes);
        const uint64_t at = insts_.address();
        // An ERT_START_NPU packet: compute-unit mask, instruction address and size.
        const uint32_t packet[8] = {3u << 28 | 20u << 23 | 7u << 12 | 1u, 1, uint32_t(at), uint32_t(at >> 32), uint32_t(bytes), 0, 3, 0};
        std::memcpy(command_.data(), packet, sizeof(packet));
        const uint32_t bos[4] = {insts_.handle(), a.handle(), w.handle(), c.handle()};
        uapi::exec_cmd e{};
        e.hwctx = ctx_;
        e.cmd_handles = command_.handle();
        e.args = reinterpret_cast<uint64_t>(bos);
        e.cmd_count = 1;
        e.arg_count = 4;
        xioctl(dev_.fd, uapi::EXEC_CMD, e, "amdxdna EXEC_CMD");
        wait(e.seq);
        const uint32_t state = *reinterpret_cast<const volatile uint32_t *>(command_.data()) & 0xf;
        if (state != 4) throw std::runtime_error("the NPU command ended in state " + std::to_string(state));
    }

private:
    static constexpr size_t HEAP_BYTES = size_t(64) << 20;

    uint8_t * in_heap(const Bo & bo) const {
        const uint64_t off = bo.address() - heap_.address();
        if (bo.address() < heap_.address() || off + bo.size() > HEAP_BYTES) throw std::runtime_error("NPU buffer outside its heap");
        return heap_.data() + off;
    }
    void wait(uint64_t seq) {
        timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        uapi::timeline_wait t{};
        t.handles = reinterpret_cast<uint64_t>(&syncobj_);
        t.points = reinterpret_cast<uint64_t>(&seq);
        t.timeout_nsec = int64_t(now.tv_sec + 10) * 1000000000 + now.tv_nsec;  // a run takes a few ms
        t.count = 1;
        t.flags = 3;  // all of them, and wait for the submission too
        xioctl(dev_.fd, uapi::TIMELINE_WAIT, t, "waiting for the NPU");
    }
    void release() {
        // The context goes first: the driver stops whatever still runs before the buffers it uses are freed.
        uapi::destroy_hwctx d{ctx_, 0};
        ioctl(dev_.fd, uapi::DESTROY_HWCTX, &d);
        uapi::syncobj_destroy s{syncobj_, 0};
        ioctl(dev_.fd, uapi::SYNCOBJ_DESTROY, &s);
    }

    Device & dev_;
    Txn txn_;
    Bo heap_, pdi_, insts_, command_;
    uint32_t ctx_ = 0, syncobj_ = 0;
};

}  // namespace xdna2
