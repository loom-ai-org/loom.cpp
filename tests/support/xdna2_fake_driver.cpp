// A stand-in for the amdxdna driver and the NPU behind it, for LD_PRELOAD: /dev/accel holds one device, and a
// command does the BFP16 product that its shape header and buffer addresses describe. It is not a model of the
// array: the lengths, repeats and strides in the instruction stream (kernels/) are held to what that shape
// needs, and a command with a wrong one fails. The NPU does not see the CPU's caches, so its memory here is a
// copy that only SYNC_BO moves data to and from. Timing, and the program itself, need the real one.
//
// Like the real driver it serves only the process that opened the device: any request on an inherited one
// fails, and from then on every command of every process does. XDNA2_FAKE_FAIL makes commands time out.
#include "xdna2_driver.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

#include <dlfcn.h>

using namespace xdna2;

namespace {

constexpr size_t SPACE = size_t(1) << 36;  // sparse
constexpr uint64_t SHARED_AT = 0x200000000, HEAP_AT = 0x100000000, DDR = 0x80000000;

struct Object { uint64_t offset, size, address; };
struct Npu {
    pid_t owner;
    uint8_t * memory;  // as the CPU sees it
    uint8_t * device;  // as the NPU does
    uint64_t used = 4096, heap_used = 0, heap = 0;
    std::map<uint32_t, Object> objects;
};
std::map<int, Npu> open_devices;
std::recursive_mutex mu;
int listing;

int * wedged() {
    static int * p = static_cast<int *>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    return p;
}
const int * const at_load = wedged();

template <typename F> F next(F, const char * name) { return reinterpret_cast<F>(dlsym(RTLD_NEXT, name)); }

float value(const uint8_t * block, int64_t i) { return std::ldexp(float(int8_t(block[1 + i])), int(block[0]) - 133); }

// One group: up to 512 rows, from the 24 transfers that start at `t`. False if they do not fit the shape.
bool product(const Npu & d, const uint8_t * t) {
    const auto word = [](const uint8_t * p) { uint32_t v; std::memcpy(&v, p, 4); return v; };
    const auto target = [&](int transfer) {
        const uint8_t * p = t + transfer * 148;
        uint64_t a;
        std::memcpy(&a, p + 16 + (word(p + 72) - word(p + 8)), 8);
        return d.device + (a - DDR - SHARED_AT);
    };
    const uint8_t * shape = target(0);
    const int64_t kt = word(shape), k = kt * TILE, n = int64_t(word(shape + 4)) * N_ALIGN, tiles = word(shape + 12) + 1, rows = tiles * TILE;
    const auto field = [&](int transfer, int at) { return int64_t(word(t + transfer * 148 + at)); };
    bool fits = word(shape + 16) == 1;  // weights in BFP16
    for (int i = 4; i < 8; i++)         // a plane of 16 rows of each tile, sent once for every 512 outputs
        fits &= field(i, 16) == rows / 4 * k / 8 * 9 / 4 && (field(i, 140) >> 16 & 0xff) == n / N_ALIGN - 1;
    for (int i = 8; i < 16; i++) fits &= field(i, 16) == k * n / 8 / 8 * 9 / 4;
    for (int i = 16; i < 24; i++)  // rows of n / 8 floats, n floats apart
        fits &= field(i, 16) == rows * n / 8 && (field(i, 32) & 0xfffff) == n - 1 && (field(i, 32) >> 20 & 0x3ff) == rows;
    if (!fits) return false;
    std::vector<float> a(size_t(rows * k)), w(static_cast<size_t>(k));
    for (int64_t m = 0; m < rows; m++)
        for (int64_t j = 0; j < k; j++)
            a[size_t(m * k + j)] = value(target(4 + int(m % 64 / 16)) + size_t(j / 64 * tiles + m / 64) * SLICE_BYTES +
                                         size_t(m % 16 / 8 * 64 + j % 64 / 8 * 8 + m % 8) * BLOCK_BYTES, j % 8);
    for (int64_t r = 0; r < n; r++) {
        const int64_t in_col = r % (n / 8);
        const int col = int(r / (n / 8));
        const uint8_t * weights = target(8 + col);
        for (int64_t j = 0; j < k; j++)
            w[size_t(j)] = value(weights + size_t(in_col / 64 * kt + j / 64) * TILE_BYTES + size_t((in_col % 64 / 16 * 8 + j % 64 / 8) * 16 + r % 16) * BLOCK_BYTES, j % 8);
        float * out = reinterpret_cast<float *>(target(16 + col));
        for (int64_t m = 0; m < rows; m++) {
            float lanes[16] = {}, sum = 0;
            for (int64_t j = 0; j < k; j += 16)
                for (int l = 0; l < 16; l++) lanes[l] += a[size_t(m * k + j + l)] * w[size_t(j + l)];
            for (const float l : lanes) sum += l;
            out[m * n + in_col] = sum;
        }
    }
    return true;
}

int request(Npu & d, unsigned long rq, void * arg) {
    if (d.owner != getpid()) *wedged() = 1;
    if (*wedged() != 0) { errno = EIO; return -1; }
    switch (rq) {
        case uapi::GET_INFO: {
            auto * md = reinterpret_cast<uapi::aie_metadata *>(static_cast<uapi::get_info *>(arg)->buffer);
            md->cols = 8;
            md->core.row_count = 4;
            return 0;
        }
        case uapi::CREATE_BO: {
            auto * c = static_cast<uapi::create_bo *>(arg);
            Object o{d.used, (c->size + 4095) / 4096 * 4096, 0};
            if (c->type == uapi::BO_DEV) {
                o.offset = d.heap + d.heap_used;
                o.address = HEAP_AT + d.heap_used;
                d.heap_used += o.size;
            } else {
                d.used += o.size;
                if (c->type == uapi::BO_DEV_HEAP) d.heap = o.offset;
                if (c->type != uapi::BO_CMD) o.address = c->type == uapi::BO_DEV_HEAP ? HEAP_AT : SHARED_AT + o.offset;
            }
            static uint32_t handles = 0;
            d.objects[c->handle = ++handles] = o;
            return 0;
        }
        case uapi::BO_INFO: {
            auto * i = static_cast<uapi::bo_info *>(arg);
            i->map_offset = d.objects.at(i->handle).offset;
            i->xdna_addr = d.objects.at(i->handle).address;
            return 0;
        }
        case uapi::GEM_CLOSE: return d.objects.erase(static_cast<uapi::gem_close *>(arg)->handle) == 1 ? 0 : (errno = EINVAL, -1);
        case uapi::EXEC_CMD: {
            uint8_t * command = d.memory + d.objects.at(uint32_t(static_cast<uapi::exec_cmd *>(arg)->cmd_handles)).offset;
            uint32_t p[5], state = 4;
            std::memcpy(p, command, sizeof(p));
            const uint8_t * text = d.device + d.heap + ((uint64_t(p[3]) << 32 | p[2]) - HEAP_AT);
            constexpr size_t GROUP = Txn::BYTES - Txn::HEADER;
            uint32_t header[4];
            std::memcpy(header, text, sizeof(header));
            if (getenv("XDNA2_FAKE_FAIL") != nullptr || header[3] != p[4] || header[2] != (p[4] - Txn::HEADER) / GROUP * 5 * Txn::TRANSFERS) state = 8;
            for (size_t at = Txn::HEADER; at < p[4] && state == 4; at += GROUP)
                if (!product(d, text + at)) state = 8;
            std::memcpy(command, &state, 4);
            return 0;
        }
        case uapi::SYNC_BO: {
            const auto * y = static_cast<uapi::sync_bo *>(arg);
            const Object & o = d.objects.at(y->handle);
            if (y->offset + y->size > o.size) { errno = EINVAL; return -1; }
            uint8_t * cpu = d.memory + o.offset + y->offset, * npu = d.device + o.offset + y->offset;
            std::memcpy(y->direction == 0 ? npu : cpu, y->direction == 0 ? cpu : npu, y->size);
            return 0;
        }
        default: return 0;  // contexts and waits have nothing to do here
    }
}

int open_npu() {
    const int fd = memfd_create("xdna2", MFD_CLOEXEC);
    if (fd < 0 || ftruncate(fd, off_t(SPACE)) != 0) return -1;
    void * p = mmap(nullptr, SPACE, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, fd, 0);
    void * q = mmap(nullptr, SPACE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED || q == MAP_FAILED) return -1;
    std::lock_guard<std::recursive_mutex> lock(mu);
    open_devices[fd] = Npu{getpid(), static_cast<uint8_t *>(p), static_cast<uint8_t *>(q), 4096, 0, 0, {}};
    return fd;
}

}  // namespace

extern "C" {
DIR * opendir(const char * path) {
    if (std::strcmp(path, "/dev/accel") != 0) return next(&opendir, "opendir")(path);
    return reinterpret_cast<DIR *>(&(listing = 1));
}
dirent * readdir(DIR * d) {
    if (d != reinterpret_cast<DIR *>(&listing)) return next(&readdir, "readdir")(d);
    static dirent e;
    std::strcpy(e.d_name, "accel0");
    return listing-- > 0 ? &e : nullptr;
}
int closedir(DIR * d) { return d == reinterpret_cast<DIR *>(&listing) ? 0 : next(&closedir, "closedir")(d); }
int open(const char * path, int flags, ...) {
    va_list a;
    va_start(a, flags);
    const int mode = va_arg(a, int);
    va_end(a);
    return std::strcmp(path, "/dev/accel/accel0") == 0 ? open_npu() : next(&open, "open")(path, flags, mode);
}
int close(int fd) {
    {
        std::lock_guard<std::recursive_mutex> lock(mu);
        const auto it = open_devices.find(fd);
        if (it != open_devices.end()) {
            munmap(it->second.memory, SPACE);
            munmap(it->second.device, SPACE);
            open_devices.erase(it);
        }
    }
    return next(&close, "close")(fd);
}
int ioctl(int fd, unsigned long rq, ...) noexcept {
    va_list a;
    va_start(a, rq);
    void * arg = va_arg(a, void *);
    va_end(a);
    std::lock_guard<std::recursive_mutex> lock(mu);
    const auto it = open_devices.find(fd);
    return it != open_devices.end() ? request(it->second, rq, arg) : next(&ioctl, "ioctl")(fd, rq, arg);
}
}
