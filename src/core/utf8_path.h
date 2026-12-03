#pragma once

#include <filesystem>
#include <string>

// The engine's paths are UTF-8 strings on every platform: what a host passes (Python's str, ggml's own
// `gguf_init_from_file`), and what a message prints. On Windows a `std::string` given to fopen, std::ifstream or
// std::filesystem::path is read in the system's code page instead, so a model under `C:\Users\José` is not
// found. Open files through `utf8_path`; elsewhere it changes nothing.
namespace loom {

inline std::filesystem::path utf8_path(const std::string& utf8) { return std::filesystem::u8path(utf8); }

inline std::string path_utf8(const std::filesystem::path& path) { return path.u8string(); }

} // namespace loom
