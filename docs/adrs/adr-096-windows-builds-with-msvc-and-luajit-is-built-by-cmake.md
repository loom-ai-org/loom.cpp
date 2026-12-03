---
type: adr
status: accepted
date: 2026-11-06
tags: [packaging, windows, msvc, luajit, loom-py, ggml-patches]
supersedes: []
---

# ADR-096: Windows Builds With MSVC, and LuaJIT Is Built by CMake There

## Context

Windows was out of scope until 2026-11-06 (loom-py's `pyproject.toml` said so). The engine itself had
few POSIX dependencies: `backend.cpp` was already `__linux__`-guarded, and nothing else in `src/` calls
POSIX. The build did have them:

1. **LuaJIT is built by its own Makefile** (`cmake/Dependencies.cmake`, `make -C src`). There is no
   `make` on a Windows build machine, and LuaJIT's documented Windows route, `src/msvcbuild.bat`, has two
   problems of its own. It refuses to run outside a developer prompt (`if not defined INCLUDE goto
   :FAIL`), and under the Visual Studio generator a custom command does not inherit one. That is
   the generator scikit-build-core and cibuildwheel use on Windows. And its `static` mode compiles with
   no CRT flag, i.e. `/MT`, while everything else is `/MD`. The library ends up inside `loom_engine.dll`,
   so the DLL would carry two C runtimes, and the linker reports it only as warning LNK4098.
2. **ggml-0006 includes `<unistd.h>` unconditionally** in `ops.cpp`, for the conv1d budget's `sysconf`.
3. **A Windows DLL exports only what is marked**, and neither `loom_engine` nor ggml's private
   `ggml_graph_view` (used by `profile.cpp`) is marked.
4. Smaller: a GCC `format` attribute in `profile.cpp`, `M_PI` without `_USE_MATH_DEFINES`, UTF-8 sources
   read in the system codepage, and loom-py's wheel rule matching `*.so`/`*.dylib` only.

## Options

**1. MinGW-w64 / llvm-mingw.** LuaJIT's Makefile works there. Rejected: CPython on Windows is built
with MSVC. A pybind11 extension built against another C runtime is a supported-but-fragile
arrangement, and every Windows wheel on PyPI that a user mixes ours with is MSVC.

**2. clang-cl.** It is what llama.cpp's Windows releases use for CPU speed. But it still needs the MSVC
headers and libraries, and it does not remove the LuaJIT question. Left open as a later
speed item: it changes only the compiler, not anything decided here.

**3. MSVC, with `msvcbuild.bat`.** Rejected for the two reasons in Context.

**4. MSVC, with LuaJIT's bootstrap transcribed into CMake targets.**

## Decision

Option 4. `cmake/LuaJitMsvc.cmake` is `msvcbuild.bat`'s x64 path as targets: `minilua` → DynASM
(`vm_x64.dasc`, the .bat's flags) → `genversion.lua` → `buildvm` (`peobj` plus the five tables) → a
static `luajit_static` from `lj_*.c lib_*.c` and `lj_vm.obj`. It uses CMake's compiler and runtime, so
it works under every generator and is `/MD` like everything else. It defines the same `luajit::luajit`,
so nothing downstream changes. x64 only; ARM64 needs a cross-built host toolchain and nobody has asked.

The rest, each where it belongs:
* `ggml-0059-windows-msvc.patch`: the `<unistd.h>` guard, a `GetLogicalProcessorInformation` arm for
  the conv1d cache probe, and `GGML_API` on `ggml_graph_view`, which its neighbours in `ggml-impl.h`
  already have for the same cross-DLL reason. Upstream, the first two belong in PR 6.
* `loom_engine`: `WINDOWS_EXPORT_ALL_SYMBOLS` (inert unless SHARED), `/utf-8`, `_USE_MATH_DEFINES`.
* `backend.cpp`: a Windows physical-core count (`GetLogicalProcessorInformationEx`, process affinity,
  highest EfficiencyClass only), the Linux and Apple rules in Windows' vocabulary.
* loom-py: `$<0:>` on the output directories, so the VS generator does not append `Release/` (without
  it, the install rule copies `runtime/` and the wheel ships no DLLs), and `*.dll` in that rule.

## Consequences

* **Verified on a Celeron N4100 (Zotac ZBOX PI335, Windows 10 22H2, MSVC 19.44, CMake 4.4)**:
  `python -m build --wheel` with no developer prompt builds `loom_py_rt-…-win_amd64.whl` (5.1 MB, nine CPU
  variants) in 16 min and `loom_py_rt_vulkan-…-py3-none-win_amd64.whl` in 13 min. loom-py `tests/ci`: 182
  passed, 2 skipped, against the installed wheel. Exactly one CPU variant stays resident (`sse42` there), as
  on Linux. The Vulkan wheel finds the SDK's own headers (`VulkanToolchain.cmake`'s probe now looks where
  `find_package(Vulkan)` does) rather than fetching them.
* **Output matches Linux.** On 73 LibriSpeech clips, Citrinet-256 transcribes identically to Linux at F32 and
  Q8_0_PC, and Zipformer small identically at F32 (69/73 at Q8_0_PC, same WER). Speed on the N4100, 4 threads,
  mean of 3 interleaved launches (ASR: 110 s of audio; TTS: 3 sentences after a warm-up), Vulkan with the driver's
  shader cache warm:

  | RTF, F32 / Q8_0_PC | CPU | Vulkan (UHD 600) | Vulkan speed-up |
  |---|---|---|---|
  | Citrinet-256 | 0.179 / 0.109 | 0.089 / 0.081 | 2.00x / 1.35x |
  | Zipformer small | 0.520 / 0.449 | 0.285 / 0.294 | 1.83x / 1.53x |
  | VITS (miro) | 0.917 / 0.936 | 0.826 / 0.884 | 1.11x / 1.06x |
  | Matcha | 13.26 / 13.03 | 6.20 / 6.88 | 2.14x / 1.89x |

  Q8_0_PC gains little on the GPU: 1.10x on Citrinet, and it is slower than F32 on the other three.
  These CPU rows are before [ADR-105](adr-105-x86-without-avx2-sse-paths-and-runfast.md) (ggml-0060/0061),
  which took them to 0.042 / 0.040, 0.170 / 0.334, 0.304 / 0.306 and 3.78 / 4.60.
* **The first Vulkan run of a model compiles its shaders, and a SYSTEM process does that every launch.**
  ggml-vulkan creates each pipeline on first use and keeps no `VkPipelineCache`. Intel's Windows driver caches
  compiled pipelines per user on disk (`%USERPROFILE%\AppData\LocalLow\Intel\ShaderCache`), but writes
  nothing for SYSTEM, even when that directory exists. With an empty cache, VITS F32's first sentence took 20 s
  instead of 2.1 s, and each sentence that brought new shapes took about 3 s more.

  Proof: deleting the cache file brought the cost back on a user process, and the next process ran without
  it. A first benchmark run under schtasks as SYSTEM paid it every launch. That run inflated VITS F32 to RTF
  1.713, Zipformer Q8_0_PC to 0.337, Zipformer F32 to 0.303 and Matcha F32 to 6.41; the other arms moved less
  than 1.5%. Persisting a `VkPipelineCache` ourselves is a hub item.
* **MSVC's x86 ladder is nine rungs, not fourteen** (no zen4, sapphirerapids, ivybridge, piledriver,
  cooperlake). It starts at the same `x64` baseline.
* **loom's own x86 kernels were AVX2-only**, and MSVC defined none of the SSE macros ggml's SIMD paths
  need, so the `sse42` DLL ran mostly scalar. Fixed in [ADR-105](adr-105-x86-without-avx2-sse-paths-and-runfast.md),
  which took the clang-cl option's place.
* **Seeded output is not portable across C++ standard libraries.** The Lua bridge draws through
  `std::normal_distribution` / `std::uniform_real_distribution`, whose algorithms the standard leaves
  to the implementation. The same seed gives a different VITS duration on Windows than on Linux, and the
  TTS oracle WERs differ by one or two words in 80 for that reason alone. This predates the port (macOS's
  libc++ is a third implementation) and is tracked in the hub.
* **Vulkan builds and runs on the UHD 600, and its F32 output matches the CPU's** (VITS SNR >= 91.9 dB,
  Matcha >= 44.2 dB, ASR transcripts identical). At Q8_0_PC its ASR WER stays within 0.1 point of the CPU's
  (Citrinet 70/73, Zipformer 70/73 transcripts identical to Linux) and its TTS WER within one word in 80.
  It costs RAM: the peak working set is 60-390 MB above the CPU's for the same file, on a 4 GB box.
* **Vulkan on that box is stable on a correct supply.** On the first adapter, which did not match the box's
  5 V 4 A rating, sustained Vulkan load froze or switched off the machine seven times. That was independent of
  precision, heat, the display, memory, the GPU timeout and the driver version (31.0.101.2112, .2115). On a
  5 V 4 A supply (2026-11-10, driver .2140), all 38 Vulkan launches completed over about an hour of GPU load.
  The board peaked at 50 °C, and Windows applied no thermal limit.
* **Built in CI and published to PyPI from the release after 1.0.0** (2026-12-02; the 1.0.0 wheels were built by
  hand). loom-py's `wheels.yml` builds the base wheel for CPython 3.10-3.13 and the Vulkan wheel on `windows-2022`,
  which has the Visual Studio this ADR was verified with.
  * cibuildwheel's default `delvewheel` step is off. It renames the DLLs `_loom.pyd` imports, and the backend
    DLLs loaded at run time look for `ggml-base.dll` by name.
  * The wheel carries `msvcp140.dll`, used only on a PC without the Visual C++ Redistributable. Every release is
    checked in a Windows image without one.

## Related

* [Epic-08](../epics/epic-08-packaging-and-release.md) — packaging, and the macOS port this follows.
* `cmake/patches/UPSTREAM.md`, PR 6 — where ggml-0059's first half belongs upstream.
