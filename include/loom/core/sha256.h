#pragma once

// SHA-256 (FIPS 180-4), for model file digests (ADR-148): what a model's signature names, and what Hugging
// Face records for every LFS file. A portable implementation, and x86's SHA extensions where the CPU has them.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace loom {

class Sha256 {
public:
    using Digest = std::array<uint8_t, 32>;

    Sha256();
    void update(const void* data, size_t size);
    Digest finish();

    static Digest of(const void* data, size_t size);
    // Streams the file. Throws LoadError when it cannot be read; `size_out` receives its length.
    static Digest of_file(const std::string& path, uint64_t* size_out = nullptr);

    // Whether this CPU runs the accelerated compression. For tests and measurements, which compare the two:
    // `use_accelerated(false)` forces the portable one in this process.
    static bool accelerated();
    static void use_accelerated(bool on);

private:
    void compress(const uint8_t* blocks, size_t n_blocks);

    std::array<uint32_t, 8> state_;
    uint8_t buffer_[64];
    size_t buffered_ = 0;
    uint64_t total_ = 0;
};

std::string to_hex(const uint8_t* bytes, size_t size);

} // namespace loom
