// ggml-xdna2's host-side packing (xdna2_bfp16.h), without an NPU. The layout is checked by decoding: each
// value is looked up at the place the program reads it and must be the source value to half a step of its
// block's exponent. Where the CPU has AVX-512 those packers must equal the scalar ones byte for byte.
#include "xdna2_bfp16.h"

#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace xdna2;

static int failures = 0;
#define CHECK(c, ...) do { if (!(c)) { failures++; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static float decode(const uint8_t * block, int i) { return std::ldexp(float(int8_t(block[1 + i])), int(block[0]) - 133); }

// Half a step, or a whole one where a positive mantissa was clamped to 127.
static bool close_to(float want, const uint8_t * block, int i) {
    const float step = std::ldexp(1.f, int(block[0]) - 133);
    return std::fabs(decode(block, i) - want) <= (int8_t(block[1 + i]) == 127 ? step : step / 2);
}

static void activations(int64_t rows, int64_t k, std::mt19937 & rng) {
    const size_t stride = size_t(k + 5) * sizeof(float);  // rows need not be adjacent
    std::vector<float> x(size_t(rows * (k + 5)));
    std::normal_distribution<float> d;
    for (auto & v : x) v = d(rng) * std::ldexp(1.f, int(rng() % 60) - 40);
    x[0] = 0.f;
    x[1] = -1.f;
    x[2] = 1e-42f;  // subnormal
    x[3] = 3e38f;
    const int64_t kt = pad_to(k, TILE) / TILE, tiles = pad_to(rows, TILE) / TILE;
    const size_t plane = size_t(kt * GROUP_TILES) * SLICE_BYTES;
    std::vector<uint8_t> out(4 * plane, 0xee), simd(4 * plane, 0xee);
    const uint8_t * src = reinterpret_cast<const uint8_t *>(x.data());
    CHECK(pack_activations(src, stride, rows, k, plane, out.data(), false), "finite input refused");
    int64_t bad = 0;
    for (int64_t m = 0; m < tiles * TILE; m++)
        for (int64_t j = 0; j < kt * TILE; j++) {
            const float want = m < rows && j < k ? x[size_t(m * (k + 5) + j)] : 0.f;
            // plane = 16-row strip of a tile; then K tile, token tile, 8-row half, 8 inputs, row
            const uint8_t * b = out.data() + size_t(m % 64 / 16) * plane + size_t(j / 64 * tiles + m / 64) * SLICE_BYTES +
                                size_t(m % 16 / 8 * 64 + j % 64 / 8 * 8 + m % 8) * BLOCK_BYTES;
            bad += !close_to(want, b, int(j % 8));
        }
    CHECK(bad == 0, "%lld of the activations of %lldx%lld are wrong", (long long) bad, (long long) rows, (long long) k);
    if (have_avx512()) {
        CHECK(pack_activations(src, stride, rows, k, plane, simd.data(), true), "finite input refused (AVX-512)");
        CHECK(simd == out, "AVX-512 and scalar activations differ, %lldx%lld", (long long) rows, (long long) k);
    }
    for (const float v : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        x[size_t((rows - 1) * (k + 5) + k - 1)] = v;
        CHECK(!pack_activations(src, stride, rows, k, plane, out.data(), false), "%f accepted", v);
        if (have_avx512()) CHECK(!pack_activations(src, stride, rows, k, plane, out.data(), true), "%f accepted (AVX-512)", v);
    }
}

static void weights(int64_t k, int64_t n, std::mt19937 & rng) {
    std::vector<uint8_t> q(size_t(k / 32 * n) * 34);
    for (auto & v : q) v = uint8_t(rng());
    for (size_t b = 0; b < q.size(); b += 34) {
        const ggml_fp16_t s = ggml_fp32_to_fp16(1e-3f * float(1 + rng() % 50));
        std::memcpy(&q[b], &s, 2);
    }
    const int64_t kt = pad_to(k, TILE) / TILE, np = pad_to(n, N_ALIGN);
    std::vector<uint8_t> out(size_t(kt * np / TILE) * TILE_BYTES, 0xee), simd(out.size(), 0xee);
    CHECK(pack_weights_q8_0(q.data(), k, n, out.data(), false), "finite weights refused");
    int64_t bad = 0;
    for (int64_t r = 0; r < np; r++)
        for (int64_t j = 0; j < kt * TILE; j++) {
            float want = 0;
            if (r < n && j < k) {
                const uint8_t * b = &q[size_t(r * (k / 32) + j / 32) * 34];
                ggml_fp16_t s;
                std::memcpy(&s, b, 2);
                want = ggml_fp16_to_fp32(s) * float(int8_t(b[2 + j % 32]));
            }
            const uint8_t * b = out.data() + size_t(r / 64 * kt + j / 64) * TILE_BYTES +
                                size_t((r % 64 / 16 * 8 + j % 64 / 8) * 16 + r % 16) * BLOCK_BYTES;
            bad += !close_to(want, b, int(j % 8));
        }
    CHECK(bad == 0, "%lld of the weights of %lldx%lld are wrong", (long long) bad, (long long) k, (long long) n);
    if (have_avx512()) {
        CHECK(pack_weights_q8_0(q.data(), k, n, simd.data(), true), "finite weights refused (AVX-512)");
        CHECK(simd == out, "AVX-512 and scalar weights differ, %lldx%lld", (long long) k, (long long) n);
    }
}

int main() {
    std::mt19937 rng(7);
    activations(1, 64, rng);
    activations(64, 128, rng);
    activations(138, 1024, rng);
    activations(512, 96, rng);  // inputs that end half way through a tile
    weights(64, 512, rng);
    weights(1024, 1024, rng);
    weights(96, 640, rng);
    printf("AVX-512 %s; %d failures\n", have_avx512() ? "checked" : "absent, scalar only", failures);
    return failures != 0;
}
