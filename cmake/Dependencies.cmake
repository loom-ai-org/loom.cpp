# Third-party dependencies, pulled via FetchContent so no submodules/vendored copies are needed.
include(FetchContent)

# ggml: the tensor library / graph runtime this engine is built on. The revision is pinned in its own
# file because an out-of-repo build -- an accelerator package shipping one libggml-<backend>.so -- has
# to build against exactly this one; see cmake/GgmlPin.cmake.
include(${CMAKE_CURRENT_LIST_DIR}/GgmlPin.cmake)
FetchContent_Declare(
    ggml
    GIT_REPOSITORY ${LOOM_GGML_REPOSITORY}
    GIT_TAG        ${LOOM_GGML_TAG}
)

# nlohmann/json: parses the JSON graph-topology definition embedded in GGUF metadata.
FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.11.3
)
set(JSON_BuildTests OFF CACHE INTERNAL "")
set(JSON_Install OFF CACHE INTERNAL "")

# ggml defaults GGML_BUILD_TESTS/EXAMPLES to ON when built standalone; force them off since we only
# want the library here (keeps configure/build time down and avoids pulling ggml's own test deps).
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

# tinyBLAS, ggml's blocked F32/F16 GEMM (`src/ggml-cpu/llamafile/sgemm.cpp`). A standalone ggml
# defaults it OFF -- it is llama.cpp that turns it on -- so this engine was shipping the generic
# one-output-element-per-call kernel. Measured at the eleven F32 GEMM shapes a VITS vocoder runs
# (BACKLOG.md P4.15), 4 threads:
#
#   x86-64, Ryzen 3 3250U (AVX2)      27.6 -> 54.4 GFLOP/s    1.97x   (median of 7, two cores, pinned)
#   aarch64, Cortex-A72               15.0 -> 15.6 GFLOP/s    1.04x -- nothing, until the two patches
#                                             -> 25.1          1.67x with them
#
# and it costs 111 KB of libggml-cpu (979 -> 1090 KB), which against the engine's size budget is the
# cheapest ratio in this repo. Two details in one line: the FORCE is what makes an EXISTING build tree
# pick this up -- ggml's own `option(GGML_LLAMAFILE ...)` would otherwise keep the OFF already in its
# cache and nothing would say so -- and the LOOM_ option is so that A/B-ing a GEMM change is a
# `-D` flag rather than an edit to this file.
# CUDA graphs, which a standalone ggml defaults OFF (`GGML_CUDA_GRAPHS_DEFAULT`) and llama.cpp turns on. A
# decode loop reuses its graph within a KV bucket (P4.0.15), so ggml-cuda can capture a step once and
# replay it: on an RTX 5090, 216 of CosyVoice3's 224 LM steps replayed a captured graph, and the LM went
# 2.8 -> 2.5 ms a token (2026-11-12). Inert without GGML_CUDA; FORCE for the same reason as below.
option(LOOM_CUDA_GRAPHS "Build ggml-cuda with CUDA graph capture and replay" ON)
set(GGML_CUDA_GRAPHS ${LOOM_CUDA_GRAPHS} CACHE BOOL "" FORCE)

option(LOOM_TINYBLAS "Build ggml's tinyBLAS (llamafile) GEMM path into the CPU backend" ON)
set(GGML_LLAMAFILE ${LOOM_TINYBLAS} CACHE BOOL "" FORCE)

# OpenMP, which ggml defaults ON (`ggml/CMakeLists.txt`) and which this engine never chose. Turning it
# OFF is worth 4.8x on a 24-core box -- P4.17, and see Retro-017 for the whole measurement.
#
# With GGML_OPENMP=ON, `ggml_barrier` is `#pragma omp barrier` and ggml runs one after EVERY non-empty
# graph node -- 2520 of them in a VITS synthesis -- and libgomp's default wait policy makes every
# thread SLEEP on a futex at each one. Counted, 5 syntheses at 24 threads: 334,609 voluntary context
# switches against 160 with this OFF, which is one sleep per thread per node. VITS, Core Ultra 9 285K,
# median of 7:
#
#   threads               1       2       4       8      12      16      24
#   GGML_OPENMP=ON    0.186   0.114   0.071   0.079   0.087   0.118   0.189   <- peaks at 8, then back
#   GGML_OPENMP=OFF   0.186   0.111   0.064   0.041   0.042   0.037   0.040      to 1-thread speed
#
# and the causal-LM decode loop the same way: 11.0 tok/s at 24 threads becomes 19.1. Nothing regresses
# at any thread count.
#
# ggml's own threadpool replaces it, and its BOUNDED spin is why this is a straight win rather than a
# trade: ~6.5M rounds (`poll = 50`, `ggml.c`) before sleeping, so it spins through a graph's barriers
# and still sleeps between inferences. `OMP_WAIT_POLICY=active` buys a little more (0.031 s at 24) by
# spinning forever, and a LIBRARY cannot set it anyway -- libgomp reads that variable in its load-time
# constructor, before any loom code runs. ggml tried: `ggml-cpu.c` has that `setenv` commented out and
# sets `KMP_BLOCKTIME` instead, which only Intel's libomp reads -- so a gcc build gets no mitigation.
#
# It also takes libgomp out of the wheels, which matters past speed: loom-py is imported next to numpy
# and torch, which bring their own OpenMP runtimes, and two in one process is a known hazard.
#
# The LOOM_ option is so that A/B-ing this is a `-D` flag rather than an edit, and the FORCE is for the
# same reason as GGML_LLAMAFILE above -- an existing build tree must pick it up.
option(LOOM_OPENMP "Build ggml's CPU backend against OpenMP instead of ggml's own threadpool" OFF)
set(GGML_OPENMP ${LOOM_OPENMP} CACHE BOOL "" FORCE)

# The pinned ggml, patched -- each diff carrying its own measurement. Four are tinyBLAS: two
# aarch64-only fixes to GCC's code generation for its inner loop (a register tile GCC can actually
# allocate, and operand addresses it will strength-reduce -- together 15.6 -> 25.1 GFLOP/s, which takes
# ggml's own kernel PAST a hand-written one), and two architecture-neutral fixes to which matmuls it
# accepts at all: it declined every `m % 4 != 0` matrix outright, handing thousands of rows back to the
# generic kernel over one or two leftovers, and it declined every `k % KN != 0` one the same way --
# where k is the CONTRACTION, so in attention it is a sequence length that nothing rounds. whisper's
# encoder A@V contracts over 1500 frames and 1500 % 8 == 4, so on x86 that GEMM never entered the file
# at all: 2.15x at its own shape, and invisible from aarch64, where KN is 4 and 1500 % 4 == 0 (P4.18).
#
# Most of the rest are ggml's convolution: one batched its im2col 16 MB at a time -- larger than any
# cache, so the blocking it exists for went to DRAM anyway -- and scattered its GEMM output one element
# at a time; another teaches the CPU backend to fuse a convolution with the bias add that follows it,
# which is a graph-level decision made at compute time and therefore invisible to every other backend.
# The last is `vec.h`'s exact-erf GELU, which was a scalar libm `erff()` call per element on every
# architecture. cmake/patches/UPSTREAM.md has one section per patch -- what it fixes, what it measures,
# what a reviewer will ask -- and cmake/GgmlPatches.cmake has why a patch here rather than a fork, a
# vendored copy, or a change in this engine. Populated up front so that both branches below -- and any
# future one -- compile the patched sources, and re-checked on every configure so that an existing
# build tree cannot end up silently unpatched.
include(${CMAKE_CURRENT_LIST_DIR}/GgmlPatches.cmake)
FetchContent_GetProperties(ggml)
if(NOT ggml_POPULATED)
    FetchContent_Populate(ggml)
endif()
loom_patch_ggml(${ggml_SOURCE_DIR})

FetchContent_MakeAvailable(nlohmann_json)

# Monocypher: the Ed25519 check of a model file's signature (ADR-148). Two C files, BSD-2-Clause or CC0, and no
# build system to drive, so they are compiled here. Pinned by the archive's SHA-256. Only the check is used: the
# engine never holds a secret key, and signing is scripts/loom_sign.py's.
FetchContent_Declare(
    monocypher
    URL      https://github.com/LoupVaillant/Monocypher/archive/refs/tags/4.0.2.tar.gz
    URL_HASH SHA256=bc1ca30b1b2654e4e7daf2492c0d204200e55137f23fda6b7142fd7d523bd6b4
)
FetchContent_GetProperties(monocypher)
if(NOT monocypher_POPULATED)
    FetchContent_Populate(monocypher)
endif()
add_library(loom_monocypher STATIC
    ${monocypher_SOURCE_DIR}/src/monocypher.c
    ${monocypher_SOURCE_DIR}/src/optional/monocypher-ed25519.c)
target_include_directories(loom_monocypher PUBLIC ${monocypher_SOURCE_DIR}/src ${monocypher_SOURCE_DIR}/src/optional)
set_target_properties(loom_monocypher PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ggml's Vulkan backend needs two build-host tools, and a stable distribution's are likely too old for
# it -- in two ways that name neither cause. This makes `-DGGML_VULKAN=ON` work on such a machine by
# building what is missing, and does nothing at all on a machine that already has both (or on the
# CPU-only default). See cmake/VulkanToolchain.cmake for the two failures and the two probes.
#
# It runs BETWEEN populating ggml and adding it: it reads a feature-test shader out of ggml's sources,
# and everything it sets has to be in place before ggml's own `find_package(Vulkan COMPONENTS glslc)`.
if(GGML_VULKAN)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    include(${CMAKE_CURRENT_LIST_DIR}/VulkanToolchain.cmake)
    loom_setup_vulkan_toolchain()
endif()

# Added by hand rather than through FetchContent_MakeAvailable, which adds a dependency's subdirectory
# only on the configure that populates it -- so pre-populating ggml above (to patch it) would leave
# MakeAvailable a no-op and the ggml targets undefined.
add_subdirectory(${ggml_SOURCE_DIR} ${ggml_BINARY_DIR})

# 64-BIT ATOMICS ARE A LIBRARY CALL ON ARMv6, AND NOTHING LINKS THAT LIBRARY (P7).
#
# `ggml_graph_next_uid()` (ggml.c) is a `__atomic_fetch_add` on a static `uint64_t`. Every 64-bit
# host inlines it, and so does every 32-bit CPU with a double-word exclusive -- i686 has `cmpxchg8b`,
# ARMv7 has `LDREXD`. **ARMv6 has `LDREX`/`STREX` and no `LDREXD`**, so GCC emits a call to
# libatomic's `__atomic_fetch_add_8` instead, and no target in this tree links libatomic.
#
# WHAT THAT LOOKS LIKE IS WORSE THAN A BUILD ERROR, and it is why this is a probe rather than a
# comment somewhere. `libggml-base.so` links CLEAN: a shared library is allowed to carry undefined
# symbols. So does `libloom_engine.so`, and so does a Python extension module -- which is also a
# shared object. The first EXECUTABLE to link fails ("undefined reference to `__atomic_fetch_add_8'",
# from ld, blaming libggml-base), and a build that links no executable at all -- exactly the wheel
# build -- succeeds completely and fails at `import loom`, in `dlopen`, on a user's board.
#
# PROBED, NOT GATED ON THE ARCHITECTURE NAME. `check_c_source_compiles` compiles *and links*, so it
# asks the only question that matters -- does this toolchain resolve a 64-bit atomic on its own --
# and answers it for ARMv5, MIPS32, RISC-V rv32 and anything else with the same shape, without this
# file carrying a list. On every platform that inlines it, the probe passes and nothing is linked.
#
# PUBLIC and on `ggml-base` rather than on our own targets: the symbol is ggml's, so the DT_NEEDED
# belongs on the library that references it. Everything downstream -- loom_engine, the tools, the
# tests, loom-py's `_loom` -- then needs no change and cannot forget.
#
# Not asked under MSVC: it has no `__atomic` builtins, so the probe would fail to compile and the
# search for a libatomic that Windows has no use for would stop the configure. ggml's CPU backend
# spells its atomics through its own MSVC shim (`ggml-cpu.c`), which needs no library.
include(CheckCSourceCompiles)
if(MSVC)
    set(LOOM_HAVE_BUILTIN_ATOMIC64 TRUE)
else()
    check_c_source_compiles("
#include <stdint.h>
static uint64_t counter = 1;
int main(void) { return (int) __atomic_fetch_add(&counter, 1, __ATOMIC_RELAXED); }
" LOOM_HAVE_BUILTIN_ATOMIC64)
    if(NOT LOOM_HAVE_BUILTIN_ATOMIC64)
        find_library(LOOM_LIBATOMIC NAMES atomic libatomic.so.1)
        if(NOT LOOM_LIBATOMIC)
            message(FATAL_ERROR
                "This toolchain compiles a 64-bit __atomic_fetch_add into a libatomic call (no "
                "double-word exclusive on ${CMAKE_SYSTEM_PROCESSOR}) and libatomic was not found. "
                "Install it -- on Debian/Raspbian it is libatomic1 plus the gcc dev package. Without "
                "it the libraries still build and the first executable, or the first `dlopen`, does "
                "not.")
        endif()
        target_link_libraries(ggml-base PUBLIC ${LOOM_LIBATOMIC})
        message(STATUS "64-bit atomics need libatomic on this target: ${LOOM_LIBATOMIC}")
    endif()
endif()

# Which Lua runs the drivers (ADR-139). LuaJIT everywhere it can be built; PUC Lua 5.1 (+ LuaBitOp for
# `bit`) under emscripten, where LuaJIT has no target. `-DLOOM_LUA=puc` builds the PUC VM natively too,
# which is how the suite proves it runs every driver the way LuaJIT does.
if(EMSCRIPTEN)
    set(LOOM_LUA_DEFAULT puc)
else()
    set(LOOM_LUA_DEFAULT luajit)
endif()
set(LOOM_LUA ${LOOM_LUA_DEFAULT} CACHE STRING "The driver VM: luajit or puc (PUC Lua 5.1 + LuaBitOp)")
set_property(CACHE LOOM_LUA PROPERTY STRINGS luajit puc)
if(LOOM_LUA STREQUAL "puc")
    include(${CMAKE_CURRENT_LIST_DIR}/LuaPuc.cmake)
    return()  # the LuaJIT section below is the last thing in this file
elseif(NOT LOOM_LUA STREQUAL "luajit")
    message(FATAL_ERROR "LOOM_LUA=${LOOM_LUA}: luajit or puc")
elseif(EMSCRIPTEN)
    message(FATAL_ERROR "LOOM_LUA=luajit under emscripten: LuaJIT has no WebAssembly target; use puc")
endif()

# LuaJIT: embedded Lua VM for the procedural-generalization orchestration layer (see
# LOOM_PROCEDURAL_GENERALIZATION.md / LOOM_MIL_CONVERSION.md) -- replaces bespoke per-model C++ drivers
# with a data-driven Lua script embedded in each model's GGUF. LuaJIT has no upstream CMakeLists (it's a
# Makefile-based build using its own "minilua"/DynASM bootstrapping), so unlike ggml/nlohmann_json above
# we FetchContent_Populate (source only, no add_subdirectory) and drive `make` ourselves via a custom
# command, then wrap the resulting static library as a normal IMPORTED target (`luajit::luajit`).
#
# Pinned to a COMMIT, not to `v2.1`. Unlike ggml's `v0.16.0` and nlohmann/json's `v3.11.3`, LuaJIT's
# "v2.1" is a rolling BRANCH that still receives commits, so fetching it made every configure pull
# whatever it pointed at that day -- reproducible builds locally (where the fetch is cached) and a
# moving target in CI, which fetches fresh each run. This commit is v2.1.ROLLING-363; bump it
# deliberately, and re-run the suite when you do.
FetchContent_Declare(
    luajit
    GIT_REPOSITORY https://github.com/LuaJIT/LuaJIT.git
    GIT_TAG        faaf663340347a78b22ed94c63c24fe090bd9784
)
FetchContent_GetProperties(luajit)
if(NOT luajit_POPULATED)
    FetchContent_Populate(luajit)
endif()

set(LUAJIT_SRC_DIR ${luajit_SOURCE_DIR}/src)

# Windows (MSVC) builds LuaJIT's bootstrap as CMake targets instead of driving a Makefile; that file
# says why msvcbuild.bat is not the answer either. It defines the same `luajit::luajit`.
if(MSVC)
    include(${CMAKE_CURRENT_LIST_DIR}/LuaJitMsvc.cmake)
    return()
endif()

set(LUAJIT_LIBRARY ${LUAJIT_SRC_DIR}/libluajit.a)

include(ProcessorCount)
ProcessorCount(LUAJIT_NPROC)
if(LUAJIT_NPROC EQUAL 0)
    set(LUAJIT_NPROC 1)
endif()

# Plain `make` (not the GNU-make-only `$(MAKE)` recursive-invocation token) so this works regardless of
# the outer CMake generator (Ninja, etc.), at the cost of not sharing the outer build's job server --
# irrelevant here since LuaJIT itself builds in well under a minute.
# XCFLAGS=-DLUAJIT_DISABLE_FFI: no FFI, so a model's driver script cannot declare and call a C function
# (ADR-147). XCFLAGS reaches the host buildvm and the target alike, so both agree on the library list.
# XCFLAGS=-fPIC: loom_engine is built as a shared library (libloom_engine.so), so every statically-linked
# .o inside it (including LuaJIT's own) must be position-independent -- without this, linking fails with
# "relocation R_X86_64_TPOFF32 ... can not be used when making a shared object".
# macOS: the FIRST thing a Mac build hits, and it is a stop rather than a slowdown. LuaJIT's
# `src/Makefile` has a hard `$(error missing: export MACOSX_DEPLOYMENT_TARGET=XX.YY)` in its
# `ifeq (Darwin,$(TARGET_SYS))` arm, reached before any compilation -- and CMake does not put that
# variable into a custom command's environment, so the invocation below arrives with none at all.
#
# The value is not a local convention invented here: it is the same number that TAGS THE WHEEL, so
# one export does both jobs. cibuildwheel exports `MACOSX_DEPLOYMENT_TARGET`, which CMake reads into
# `CMAKE_OSX_DEPLOYMENT_TARGET`; when nothing set it we fall back to a per-arch platform minimum
# rather than to the BUILDING machine's macOS version, because a library tagged with the builder's
# OS refuses to load on any older one -- the AVX2-wheel defect (tests/ci/test_cpu_variants.py in
# loom-py) in a different spelling.
#
# THE FALLBACKS BELOW ARE PLATFORM MINIMA, NOT THE WHEEL'S FLOOR, and the two are deliberately
# allowed to differ. `loom-py` sets **14.0** for both architectures because ggml's BLAS backend needs
# Accelerate's new interface (macOS 13.3), rounded up to the next expressible wheel tag -- see
# Epic-08 §4.3. That is a packaging decision and belongs to the package; a bare engine build has no
# wheel to tag, and building LuaJIT against an older minimum than the rest of the tree is harmless
# because a lower deployment target is the more permissive one.
# THE OUTER MAKE'S JOBSERVER MUST NOT REACH THIS INNER ONE, and clearing it is not a macOS
# concern -- it is what makes the line below survive a `Unix Makefiles` generator anywhere. GNU make
# advertises its jobserver to sub-makes through `MAKEFLAGS` (`--jobserver-auth=R,W`), but only hands
# the file descriptors to a recipe it recognises as recursive, which means one spelled `$(MAKE)`.
# This one is deliberately plain `make` (see above: the generator may not be make at all), so LuaJIT
# starts, reads the inherited MAKEFLAGS, and tries to talk to descriptors that were never passed:
#
#     make[3]: warning: -jN forced in submake: disabling jobserver mode
#     make[3]: /bin/sh: Bad file descriptor
#     make[3]: *** write jobserver: Bad file descriptor.  Stop.
#
# Ninja has no jobserver of this kind, which is why the failure had never been seen: every build that
# matters -- CI, and scikit-build-core, which pulls ninja in as a build requirement -- uses it. A
# plain `cmake -B build && make -j` does not, on any platform.
#
# `MAKELEVEL=` as well as `MAKEFLAGS=`: it is MAKELEVEL that makes the inner make consider itself a
# submake and print the first of those three lines.
set(LUAJIT_MAKE_LAUNCHER ${CMAKE_COMMAND} -E env MAKEFLAGS= MAKELEVEL=)
if(APPLE)
    # universal2 is a declared non-goal (Epic-08 §4: two native wheels, not one fat one), and a
    # cross-arch build is a different job from this one -- LuaJIT bootstraps through `minilua` and
    # `buildvm`, which run on the HOST, so a target arch that is not the host arch needs a
    # HOST_CC/TARGET_CFLAGS split that nothing here sets up. Fail with the reason rather than
    # produce a library for the wrong architecture and let the link discover it.
    list(LENGTH CMAKE_OSX_ARCHITECTURES LUAJIT_NARCH)
    if(LUAJIT_NARCH GREATER 1)
        message(FATAL_ERROR
            "CMAKE_OSX_ARCHITECTURES='${CMAKE_OSX_ARCHITECTURES}': the vendored LuaJIT builds one "
            "architecture at a time, so a universal binary is not buildable here. Build each arch "
            "separately -- which is what this project ships anyway.")
    endif()
    if(CMAKE_OSX_ARCHITECTURES)
        set(LUAJIT_TARGET_ARCH ${CMAKE_OSX_ARCHITECTURES})
    else()
        set(LUAJIT_TARGET_ARCH ${CMAKE_HOST_SYSTEM_PROCESSOR})
    endif()
    if(NOT LUAJIT_TARGET_ARCH STREQUAL CMAKE_HOST_SYSTEM_PROCESSOR)
        message(FATAL_ERROR
            "Cross-compiling LuaJIT (host ${CMAKE_HOST_SYSTEM_PROCESSOR} -> target "
            "${LUAJIT_TARGET_ARCH}) is not wired up: its build runs minilua/buildvm on the host and "
            "would need a HOST_CC/TARGET_CFLAGS split. Build on a machine of the target arch.")
    endif()
    if(CMAKE_OSX_DEPLOYMENT_TARGET)
        set(LUAJIT_MACOS_TARGET ${CMAKE_OSX_DEPLOYMENT_TARGET})
    elseif(LUAJIT_TARGET_ARCH STREQUAL "arm64")
        set(LUAJIT_MACOS_TARGET "11.0")
    else()
        set(LUAJIT_MACOS_TARGET "10.13")
    endif()
    list(APPEND LUAJIT_MAKE_LAUNCHER MACOSX_DEPLOYMENT_TARGET=${LUAJIT_MACOS_TARGET})
    message(STATUS "LuaJIT: MACOSX_DEPLOYMENT_TARGET=${LUAJIT_MACOS_TARGET} (${LUAJIT_TARGET_ARCH})")
endif()

add_custom_command(
    OUTPUT ${LUAJIT_LIBRARY}
    COMMAND ${LUAJIT_MAKE_LAUNCHER} make -C ${LUAJIT_SRC_DIR} BUILDMODE=static "XCFLAGS=-fPIC -DLUAJIT_DISABLE_FFI" -j${LUAJIT_NPROC}
    WORKING_DIRECTORY ${LUAJIT_SRC_DIR}
    COMMENT "Building LuaJIT (static, via its own Makefile)"
    VERBATIM
)
add_custom_target(luajit_build DEPENDS ${LUAJIT_LIBRARY})

add_library(luajit::luajit STATIC IMPORTED GLOBAL)
set_target_properties(luajit::luajit PROPERTIES
    IMPORTED_LOCATION ${LUAJIT_LIBRARY}
    INTERFACE_INCLUDE_DIRECTORIES ${LUAJIT_SRC_DIR}
)
add_dependencies(luajit::luajit luajit_build)
# LuaJIT needs libm (math) and libdl (dynamic loading, its FFI/package.loadlib) on Linux.
target_link_libraries(luajit::luajit INTERFACE ${CMAKE_DL_LIBS} m)
add_library(loom::lua ALIAS luajit::luajit)
