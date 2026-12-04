#include "loom/core/sha256.h"

#include "loom/loom_errors.h"

#include "utf8_path.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)) && !defined(__EMSCRIPTEN__)
#define LOOM_SHA256_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace loom {

namespace {

constexpr uint32_t kK[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

// Eight rounds per step, with the working variables renamed from round to round instead of moved, and the
// message schedule kept in a rolling 16-word window filled just before the rounds use it. Ch is written as
// ((f ^ g) & e) ^ g and Maj as ((a | b) & c) | (a & b), one operation fewer each than FIPS 180-4's form. On a
// Pi 4 (no SHA-256 instructions) this is twice the textbook loop: 120 against 59 MB/s at -O3, 107 against 58
// at -O2. OpenSSL's hand-written scalar code does 144 there.
#define LOOM_SHA256_ROUND(a, b, c, d, e, f, g, h, k, wv)                                                    \
    do {                                                                                                  \
        const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + (((f ^ g) & e) ^ g) + (k) + (wv); \
        d += t1;                                                                                          \
        h = t1 + (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + (((a | b) & c) | (a & b));                    \
    } while (0)

void compress_portable(uint32_t state[8], const uint8_t* data, size_t n_blocks) {
    for (; n_blocks > 0; --n_blocks, data += 64) {
        uint32_t w[16];
        for (int i = 0; i < 16; ++i) {
            const uint8_t* p = data + 4 * i;
            w[i] = (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; i += 8) {
            if (i >= 16) {
                for (int t = i; t < i + 8; ++t) {
                    const uint32_t w15 = w[(t - 15) & 15], w2 = w[(t - 2) & 15];
                    w[t & 15] += (rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >> 3)) + w[(t - 7) & 15] +
                                 (rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >> 10));
                }
            }
            const uint32_t* ws = w + (i & 15);
            LOOM_SHA256_ROUND(a, b, c, d, e, f, g, h, kK[i + 0], ws[0]);
            LOOM_SHA256_ROUND(h, a, b, c, d, e, f, g, kK[i + 1], ws[1]);
            LOOM_SHA256_ROUND(g, h, a, b, c, d, e, f, kK[i + 2], ws[2]);
            LOOM_SHA256_ROUND(f, g, h, a, b, c, d, e, kK[i + 3], ws[3]);
            LOOM_SHA256_ROUND(e, f, g, h, a, b, c, d, kK[i + 4], ws[4]);
            LOOM_SHA256_ROUND(d, e, f, g, h, a, b, c, kK[i + 5], ws[5]);
            LOOM_SHA256_ROUND(c, d, e, f, g, h, a, b, kK[i + 6], ws[6]);
            LOOM_SHA256_ROUND(b, c, d, e, f, g, h, a, kK[i + 7], ws[7]);
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }
}

#undef LOOM_SHA256_ROUND

#ifdef LOOM_SHA256_X86

#if defined(_MSC_VER) && !defined(__clang__)
#define LOOM_TARGET_SHA
#else
#define LOOM_TARGET_SHA __attribute__((target("sha,sse4.1,ssse3")))
#endif

// The SHA extensions' four-rounds-per-pair schedule (Intel's reference arrangement), written as one loop over
// the 16 groups of four rounds: message words are kept in four registers used round-robin. Checked against
// the portable path at every length from 0 to 1,100 bytes in test_model_trust.
LOOM_TARGET_SHA void compress_shani(uint32_t state[8], const uint8_t* data, size_t n_blocks) {
    const __m128i mask = _mm_set_epi64x(0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL);
    __m128i tmp = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&state[0]));
    __m128i state1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&state[4]));
    tmp = _mm_shuffle_epi32(tmp, 0xB1);                // CDAB
    state1 = _mm_shuffle_epi32(state1, 0x1B);          // EFGH
    __m128i state0 = _mm_alignr_epi8(tmp, state1, 8);  // ABEF
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);       // CDGH

    for (; n_blocks > 0; --n_blocks, data += 64) {
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;
        __m128i m[4];
        for (int i = 0; i < 16; ++i) {
            if (i < 4) {
                m[i] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16 * i)), mask);
            }
            __m128i msg = _mm_add_epi32(m[i % 4], _mm_loadu_si128(reinterpret_cast<const __m128i*>(&kK[4 * i])));
            state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
            if (i >= 3 && i < 15) {
                const __m128i t = _mm_alignr_epi8(m[i % 4], m[(i + 3) % 4], 4);
                m[(i + 1) % 4] = _mm_sha256msg2_epu32(_mm_add_epi32(m[(i + 1) % 4], t), m[i % 4]);
            }
            msg = _mm_shuffle_epi32(msg, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
            if (i >= 1 && i < 13) m[(i + 3) % 4] = _mm_sha256msg1_epu32(m[(i + 3) % 4], m[i % 4]);
        }
        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

    tmp = _mm_shuffle_epi32(state0, 0x1B);        // FEBA
    state1 = _mm_shuffle_epi32(state1, 0xB1);     // DCHG
    state0 = _mm_blend_epi16(tmp, state1, 0xF0);  // DCBA
    state1 = _mm_alignr_epi8(state1, tmp, 8);     // ABEF
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[0]), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&state[4]), state1);
}

bool cpu_has_sha() {
    unsigned a = 0, b = 0, c = 0, d = 0;
#if defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 1, 0);
    c = static_cast<unsigned>(r[2]);
    const bool sse41 = (c >> 19) & 1, ssse3 = (c >> 9) & 1;
    __cpuidex(r, 7, 0);
    b = static_cast<unsigned>(r[1]);
#else
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __get_cpuid(1, &a, &b, &c, &d);
    const bool sse41 = (c >> 19) & 1, ssse3 = (c >> 9) & 1;
    __get_cpuid_count(7, 0, &a, &b, &c, &d);
#endif
    return sse41 && ssse3 && ((b >> 29) & 1);
}

const bool g_cpu_has_sha = cpu_has_sha();
#else
const bool g_cpu_has_sha = false;
#endif

std::atomic<bool> g_use_accelerated{true};

} // namespace

Sha256::Sha256()
    : state_{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19} {}

bool Sha256::accelerated() { return g_cpu_has_sha && g_use_accelerated.load(); }
void Sha256::use_accelerated(bool on) { g_use_accelerated.store(on); }

void Sha256::compress(const uint8_t* blocks, size_t n_blocks) {
#ifdef LOOM_SHA256_X86
    if (accelerated()) {
        compress_shani(state_.data(), blocks, n_blocks);
        return;
    }
#endif
    compress_portable(state_.data(), blocks, n_blocks);
}

void Sha256::update(const void* data, size_t size) {
    const auto* p = static_cast<const uint8_t*>(data);
    total_ += size;
    if (buffered_ > 0) {
        const size_t take = std::min(size, sizeof(buffer_) - buffered_);
        std::memcpy(buffer_ + buffered_, p, take);
        buffered_ += take;
        p += take;
        size -= take;
        if (buffered_ < sizeof(buffer_)) return;
        compress(buffer_, 1);
        buffered_ = 0;
    }
    const size_t whole = size / 64;
    if (whole > 0) compress(p, whole);
    p += whole * 64;
    size -= whole * 64;
    std::memcpy(buffer_, p, size);
    buffered_ = size;
}

Sha256::Digest Sha256::finish() {
    const uint64_t bits = total_ * 8;
    const uint8_t pad = 0x80;
    update(&pad, 1);
    const uint8_t zero[64] = {};
    update(zero, (buffered_ <= 56) ? 56 - buffered_ : 64 + 56 - buffered_);
    uint8_t length[8];
    for (int i = 0; i < 8; ++i) length[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    update(length, 8);
    Digest out;
    for (int i = 0; i < 8; ++i) {
        out[4 * i] = static_cast<uint8_t>(state_[i] >> 24);
        out[4 * i + 1] = static_cast<uint8_t>(state_[i] >> 16);
        out[4 * i + 2] = static_cast<uint8_t>(state_[i] >> 8);
        out[4 * i + 3] = static_cast<uint8_t>(state_[i]);
    }
    return out;
}

Sha256::Digest Sha256::of(const void* data, size_t size) {
    Sha256 h;
    h.update(data, size);
    return h.finish();
}

Sha256::Digest Sha256::of_file(const std::string& path, uint64_t* size_out) {
#ifdef _WIN32
    std::FILE* const opened = _wfopen(utf8_path(path).c_str(), L"rb");
#else
    std::FILE* const opened = std::fopen(path.c_str(), "rb");
#endif
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f(opened, &std::fclose);
    if (!f) throw LoadError("cannot open '" + path + "' to compute its SHA-256");
    std::vector<uint8_t> chunk(4u << 20);
    Sha256 h;
    uint64_t total = 0;
    for (;;) {
        const size_t n = std::fread(chunk.data(), 1, chunk.size(), f.get());
        if (n > 0) {
            h.update(chunk.data(), n);
            total += n;
        }
        if (n < chunk.size()) {
            if (std::ferror(f.get())) throw LoadError("error reading '" + path + "' to compute its SHA-256");
            break;
        }
    }
    if (size_out != nullptr) *size_out = total;
    return h.finish();
}

std::string to_hex(const uint8_t* bytes, size_t size) {
    static const char* kDigits = "0123456789abcdef";
    std::string out(2 * size, '0');
    for (size_t i = 0; i < size; ++i) {
        out[2 * i] = kDigits[bytes[i] >> 4];
        out[2 * i + 1] = kDigits[bytes[i] & 15];
    }
    return out;
}

} // namespace loom
