// Host-side data layouts of the BFP16 GEMM program (kernels/): activations and weights packed as AIE2P
// block floating point, eight values sharing one exponent in nine bytes: value = mantissa * 2^(exponent - 133).
//
// Ported from ggml-xdna (https://github.com/jeff-roche/ggml-xdna, MIT OR Apache-2.0): crates/q4-xdna2-abi,
// xdna-repack/src/bfp16.rs and ggml-xdna/src/compute.rs. The layouts are the compiled program's, not ours.
//
// Every CPU with this NPU (Zen 5) has AVX-512, so the packers are written for it and selected at run time;
// the scalar ones are the reference the CI test holds them to, and what any other CPU runs.
#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define XDNA2_HAVE_AVX512 1
#define XDNA2_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
#endif

namespace xdna2 {

constexpr int64_t TILE = 64;                        // rows, inputs and outputs all move in tiles of 64
constexpr int64_t N_ALIGN = 512;                    // eight columns, one tile of outputs each
constexpr int64_t GROUP_TILES = 8;                  // 64-row tiles that share one pass over the weights
constexpr size_t BLOCK_BYTES = 9;
constexpr size_t TILE_BYTES = 512 * BLOCK_BYTES;    // 4608: a 64x64 tile
constexpr size_t SLICE_BYTES = TILE_BYTES / 4;      // 1152: 16 rows of an activation tile, one per array row

inline int64_t pad_to(int64_t x, int64_t a) { return (x + a - 1) / a * a; }

// Eight floats -> exponent byte + eight mantissas, round to nearest even. False on NaN or infinity.
inline bool pack_block(const float * v, uint8_t * out) {
    uint32_t max_bits = 0;
    for (int i = 0; i < 8; i++) {
        uint32_t b;
        std::memcpy(&b, v + i, 4);
        max_bits = std::max(max_bits, b & 0x7fffffffu);
    }
    const int e = std::max<int>(int(max_bits >> 23), 1);
    if (e == 255) return false;
    out[0] = uint8_t(e);
    for (int i = 0; i < 8; i++) {
        const double q = std::nearbyint(std::ldexp(double(v[i]), 133 - e));
        out[1 + i] = uint8_t(int8_t(std::min(q, 127.0)));
    }
    return true;
}

// 64 floats -> eight blocks, `stride` bytes apart.
inline bool pack_row_scalar(const float * v, uint8_t * out, size_t stride) {
    bool ok = true;
    for (int b = 0; b < 8; b++) ok &= pack_block(v + 8 * b, out + b * stride);
    return ok;
}

#ifdef XDNA2_HAVE_AVX512
XDNA2_AVX512 inline bool pack_row_avx512(const float * v, uint8_t * out, size_t stride) {
    const __m512i abs = _mm512_set1_epi32(0x7fffffff), one = _mm512_set1_epi32(1);
    __mmask16 bad = 0;
    for (int b = 0; b < 8; b += 2) {
        const __m512 x = _mm512_loadu_ps(v + 8 * b);
        __m512i m = _mm512_and_si512(_mm512_castps_si512(x), abs);          // the largest of each eight
        m = _mm512_max_epu32(m, _mm512_shuffle_i64x2(m, m, 0xb1));
        m = _mm512_max_epu32(m, _mm512_shuffle_epi32(m, _MM_PERM_ENUM(0x4e)));
        m = _mm512_max_epu32(m, _mm512_shuffle_epi32(m, _MM_PERM_ENUM(0xb1)));
        const __m512i e = _mm512_max_epu32(_mm512_srli_epi32(m, 23), one);
        bad |= _mm512_cmpeq_epi32_mask(e, _mm512_set1_epi32(255));
        const __m512 s = _mm512_scalef_ps(x, _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_set1_epi32(133), e)));
        const __m512i q = _mm512_cvt_roundps_epi32(s, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m128i q8 = _mm512_cvtsepi32_epi8(q);
        uint8_t * o = out + b * stride;
        o[0] = uint8_t(_mm_cvtsi128_si32(_mm512_castsi512_si128(e)));
        _mm_storel_epi64(reinterpret_cast<__m128i *>(o + 1), q8);
        o += stride;
        o[0] = uint8_t(_mm_cvtsi128_si32(_mm512_extracti32x4_epi32(e, 2)));
        _mm_storel_epi64(reinterpret_cast<__m128i *>(o + 1), _mm_unpackhi_epi64(q8, q8));
    }
    return bad == 0;
}

// One 64-wide stretch of a Q8_0 row: two ggml blocks of (f16 scale, 32 x i8).
XDNA2_AVX512 inline void decode_q8_0_avx512(const uint8_t * src, float * out) {
    for (int b = 0; b < 2; b++, src += 34, out += 32) {
        ggml_fp16_t d;
        std::memcpy(&d, src, 2);
        const __m512 s = _mm512_set1_ps(ggml_fp16_to_fp32(d));
        for (int i = 0; i < 32; i += 16) {
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 2 + i));
            _mm512_storeu_ps(out + i, _mm512_mul_ps(s, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q))));
        }
    }
}
#endif

inline void decode_q8_0_scalar(const uint8_t * src, float * out, int blocks) {
    for (int b = 0; b < blocks; b++, src += 34, out += 32) {
        ggml_fp16_t d;
        std::memcpy(&d, src, 2);
        const float s = ggml_fp16_to_fp32(d);
        for (int i = 0; i < 32; i++) out[i] = s * float(int8_t(src[2 + i]));
    }
}

inline bool have_avx512() {
#ifdef XDNA2_HAVE_AVX512
    static const bool have = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                             __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq");
    return have;
#else
    return false;
#endif
}

inline bool pack_row(const float * v, uint8_t * out, size_t stride, bool simd) {
#ifdef XDNA2_HAVE_AVX512
    if (simd) return pack_row_avx512(v, out, stride);
#endif
    (void) simd;
    return pack_row_scalar(v, out, stride);
}

// `rows` rows of `k` floats, `row_stride` bytes apart -> one group: four planes of `plane` bytes, one per
// array row, each [K tile][token tile][8 rows][8 inputs][row]. Rows up to the next 64 and inputs up to the
// next 64 are zero. False if a value is not finite.
inline bool pack_activations(const uint8_t * src, size_t row_stride, int64_t rows, int64_t k, size_t plane, uint8_t * dst,
                             bool simd = have_avx512()) {
    const int64_t kt = pad_to(k, TILE) / TILE, tiles = pad_to(rows, TILE) / TILE;
    bool ok = true;
    float tail[TILE];
    const float zero[TILE] = {};
    for (int64_t tk = 0; tk < kt; tk++) {
        const int64_t have = std::min(TILE, k - tk * TILE);
        for (int64_t m = 0; m < tiles * TILE; m++) {
            const float * v = zero;
            if (m < rows) {
                v = reinterpret_cast<const float *>(src + m * row_stride) + tk * TILE;
                if (have < TILE) {
                    std::memset(tail, 0, sizeof(tail));
                    std::memcpy(tail, v, size_t(have) * sizeof(float));
                    v = tail;
                }
            }
            const int64_t t = m / TILE, r = m % TILE / 16, mb = m % 16 / 8, d = m % 8;
            uint8_t * out = dst + size_t(r) * plane + size_t(tk * tiles + t) * SLICE_BYTES + size_t(mb * 64 + d) * BLOCK_BYTES;
            ok &= pack_row(v, out, 8 * BLOCK_BYTES, simd);
        }
    }
    return ok;
}

// A ggml Q8_0 matrix (k inputs, n outputs) -> weight tiles, N-major. Zero-padded to N_ALIGN and TILE.
inline bool pack_weights_q8_0(const uint8_t * src, int64_t k, int64_t n, uint8_t * dst, bool simd = have_avx512()) {
    const int64_t kt = pad_to(k, TILE) / TILE, np = pad_to(n, N_ALIGN);
    const size_t row_bytes = size_t(k / 32) * 34;
    bool ok = true;
    float v[TILE];
    for (int64_t row = 0; row < np; row++) {
        for (int64_t tk = 0; tk < kt; tk++) {
            const int blocks = row < n ? int(std::min<int64_t>(2, k / 32 - tk * 2)) : 0;
            if (blocks < 2) std::memset(v, 0, sizeof(v));
            const uint8_t * s = src + size_t(row) * row_bytes + size_t(tk) * 68;
#ifdef XDNA2_HAVE_AVX512
            if (simd && blocks == 2) decode_q8_0_avx512(s, v);
            else
#endif
                if (blocks > 0) decode_q8_0_scalar(s, v, blocks);
            const int64_t ln = row % TILE;
            uint8_t * out = dst + size_t(row / TILE * kt + tk) * TILE_BYTES + size_t(ln / 16 * 128 + ln % 16) * BLOCK_BYTES;
            ok &= pack_row(v, out, 16 * BLOCK_BYTES, simd);
        }
    }
    return ok;
}

}  // namespace xdna2
