cmake_minimum_required(VERSION 3.19)
project(loom-engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

option(LOOM_BUILD_TESTS "Build the ctest suite" ON)
option(LOOM_BUILD_TOOLS "Build the CLI/demo tools" ON)

include(cmake/Dependencies.cmake)

# The Pi Zero / Pi 1-3 QPUs as an accelerator beside the CPU (P4.44, ADR-090). ON by default where
# such a board can be: 32-bit ARM Linux, the only userland its mailbox route exists in. Elsewhere it
# builds (CI turns it on to compile it) and reports no device.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SIZEOF_VOID_P EQUAL 4 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^arm")
    set(LOOM_GGML_VC4_DEFAULT ON)
else()
    set(LOOM_GGML_VC4_DEFAULT OFF)
endif()
option(LOOM_GGML_VC4 "Build ggml-vc4, the VideoCore IV QPU backend (Pi Zero / Pi 1-3)" ${LOOM_GGML_VC4_DEFAULT})
if(LOOM_GGML_VC4)
    add_subdirectory(backends/ggml-vc4)
endif()

# The XDNA 2 NPU of AMD's Strix / Strix Halo / Krackan processors as an accelerator beside the CPU. Off by
# default; elsewhere on x86-64 Linux it builds and reports no device.
option(LOOM_GGML_XDNA2 "Build ggml-xdna2, the AMD XDNA 2 NPU backend (x86-64 Linux)" OFF)
if(LOOM_GGML_XDNA2)
    add_subdirectory(backends/ggml-xdna2)
endif()

add_library(loom_engine
    src/core/backend.cpp
    src/core/gguf_model.cpp
    src/core/symbol_env.cpp
    src/core/graph_topology.cpp
    src/core/graph_builder.cpp
    src/core/conv_state_cache.cpp
    src/core/kv_cache.cpp
    src/core/output_store.cpp
    src/core/cache_lease.cpp
    src/core/stream_state.cpp
    src/core/profile.cpp
    src/core/model_contract.cpp
    src/core/session.cpp
    src/core/asr_text.cpp
    src/core/transcribe.cpp
    src/core/speech_stream.cpp
    src/core/frame_stream.cpp
    src/core/line_stream.cpp
    src/core/transcribe_stream.cpp
    src/core/asr_long_form.cpp
    src/core/text_generate.cpp
    src/core/text_classify.cpp
    src/core/audio_classify.cpp
    src/core/generation.cpp
    src/core/bilstm_stepper.cpp
    src/core/duration_aligner.cpp
    src/core/lua_bridge.cpp
    src/core/lua_sandbox.cpp
    src/core/model_trust.cpp
    src/core/sha256.cpp
    src/core/vocab.cpp
    src/core/number_speller.cpp
    src/core/unicode.cpp
    src/core/bpe_vocab.cpp
    src/core/chat_template.cpp
    src/core/wordpiece_vocab.cpp
    src/core/byte_vocab.cpp
    src/core/ctc_vocab.cpp
    src/core/funasr_vocab.cpp
    src/core/f5_vocab.cpp
    src/core/chatterbox_vocab.cpp
    src/core/pocket_tts_vocab.cpp
    src/core/py_regex.cpp
    src/core/js_regex.cpp
    src/core/kale_g2p.cpp
    src/core/kale_normalizer.cpp
    src/core/kale_tts_vocab.cpp
    src/core/soprano_vocab.cpp
    src/core/plamo_vocab.cpp
    src/core/voxcpm_vocab.cpp
    src/core/cosyvoice3_vocab.cpp
    src/core/voice_file.cpp
    src/core/phoneme_vocab.cpp
    src/core/rule_based_phonemizer.cpp
    src/core/supertonic_text_vectorizer.cpp
    src/core/ctc_decode.cpp
    src/core/gpu_reset_watch.cpp
    src/core/tokenizer.cpp
    src/ops/primitive_registry.cpp
    src/ops/primitives_basic.cpp
    src/ops/primitives_mil.cpp
    src/ops/primitives_rope.cpp
    src/ops/primitives_attention.cpp
    src/ops/primitives_conv.cpp
    src/ops/fft.cpp
    src/ops/primitives_spline.cpp
    src/ops/primitives_flow.cpp
    src/ops/primitives_recurrent.cpp
)
add_library(loom::engine ALIAS loom_engine)

target_include_directories(loom_engine PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(loom_engine PUBLIC ggml nlohmann_json::nlohmann_json loom::lua)
target_link_libraries(loom_engine PRIVATE loom_monocypher)

# MSVC. Three things GCC and Clang give for free:
#   * EXPORTS. A DLL exports nothing unless told, and this library has no export macro -- on ELF and
#     Mach-O every symbol is visible by default, which is the arrangement it was written for.
#     WINDOWS_EXPORT_ALL_SYMBOLS restores that (functions and vtables; a DATA symbol would still need
#     __declspec(dllimport) on the consumer's side, and none crosses the boundary today). It only
#     acts when the library is SHARED -- loom-py's case -- and is inert in the default static build.
#   * /utf-8. Sources and headers carry UTF-8 in comments and string literals (the tokenizers match
#     "▁" and friends); without it MSVC reads them in the system codepage, which on a French Windows
#     is cp1252. PUBLIC because the headers reach every consumer.
#   * _USE_MATH_DEFINES, without which <cmath> does not define M_PI (src/ops/fft.cpp).
if(MSVC)
    set_target_properties(loom_engine PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_compile_options(loom_engine PUBLIC /utf-8)
    target_compile_definitions(loom_engine PRIVATE _USE_MATH_DEFINES)
endif()

# **No floating-point contraction in the engine's own code** (Retro-110). The engine's host arithmetic is
# meant to give the same bits on every machine: `aten_randn` reproduces torch's normal stream value for value
# (ADR-134), `gaussian_array` is std::normal_distribution's, and the drivers' phases, durations and CTC
# decode are compared bit for bit. GCC's default `-ffp-contract=fast` fuses `a + b * c` into an FMA whenever
# the target CPU has one, so on an FMA-capable target the same source rounds differently, and differently
# per inlining context: GitHub's Ubuntu 26.04 runners build that way, and `test_lua_bridge`'s gaussian check
# failed there against the very same distribution compiled into the test (reproduced at -march=x86-64-v3).
# PRIVATE: ggml's kernels keep their own flags, which is where the speed is; this code is orchestration.
if(NOT MSVC)
    target_compile_options(loom_engine PRIVATE -ffp-contract=off)
endif()

# `src/core/profile.cpp` includes ggml's PRIVATE `ggml-impl.h`, for the one declaration ggml does not
# export: `ggml_graph_view`, which returns a `ggml_cgraph` by value and so needs the complete type.
# PRIVATE and target-scoped on purpose -- exactly one translation unit may see ggml's internals, and a
# consumer of loom::engine sees none of them. Affordable only because cmake/GgmlPin.cmake pins ggml to
# an exact revision; see that file's own comment in profile.cpp.
target_include_directories(loom_engine PRIVATE $<BUILD_INTERFACE:${ggml_SOURCE_DIR}/src>)

# ggml's registry registers only its own backends, so loom does it for ggml-vc4: by calling its reg
# function when it is linked in, by loading libggml-vc4.so from the backend search path when it is a
# GGML_BACKEND_DL module (src/core/backend.cpp, ensure_backends_loaded).
if(LOOM_GGML_VC4 AND NOT GGML_BACKEND_DL)
    target_compile_definitions(loom_engine PRIVATE LOOM_GGML_VC4_LINKED=1)
endif()
if(LOOM_GGML_XDNA2 AND NOT GGML_BACKEND_DL)
    target_compile_definitions(loom_engine PRIVATE LOOM_GGML_XDNA2_LINKED=1)
endif()

if(LOOM_BUILD_TOOLS)
    add_subdirectory(tools/loom_cli)
endif()

if(LOOM_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# The browser build (web/, ADR-139): the engine as a WebAssembly module with a JavaScript API.
if(EMSCRIPTEN)
    add_subdirectory(web)
endif()
