---
type: adr
status: proposed
date: 2026-12-29
domain: backends
tags: [xdna2, npu, aie2p, amd, ryzen-ai, accel, bfp16, device-selection]
---

# ADR-154: The XDNA 2 NPU Is an Accelerator Beside the CPU

Serves [Epic-04](../epics/epic-04-backends-and-accelerators.md). Code: `backends/ggml-xdna2/`. It follows
[ADR-090](adr-090-the-pi-zero-qpus-are-an-accelerator-beside-the-cpu.md), which settled the same questions for
the Pi Zero's QPUs.

## Context

AMD's Strix, Strix Halo and Krackan processors carry an XDNA 2 NPU: eight columns of four AIE2P cores over the
CPU's own memory. Linux drives it with `amdxdna` (`/dev/accel/accel0`), in the mainline kernel. ggml has no
backend for it. The [ggml-xdna](https://github.com/jeff-roche/ggml-xdna) project has one, but its device
accepts no op itself: it works from inside a patched ggml-vulkan. Its driver code and its matrix-multiply
program do not depend on that, and its licence (MIT OR Apache-2.0) lets us use both.

The program multiplies in BFP16: eight values share an exponent and keep 8-bit mantissas. A Q8_0 weight goes
into it with little loss. Its shape is free at run time in steps of 64 inputs and 512 outputs.

## Decision

1. **`ggml-xdna2` is an ACCEL device over host memory**, rank 1. `"auto"` picks it where there is no GPU, and
   a split against the CPU copies nothing.
2. **It takes one op**: `MUL_MAT` of a Q8_0 weight in its own buffer by F32 activations, from 32 million
   multiplications up. Below that the CPU is done first. Sides that are not multiples of the program's are
   padded; a matrix that would be mostly padding is refused.
3. **It talks to the kernel driver directly.** `xdna2_driver.h` holds the ioctls, about 300 lines. There is no
   XRT, and nothing to install to build or to run.
4. **The program is a prebuilt binary in the repository** (193 KB, `kernels/`), embedded in the library. Its
   origin and hashes are in `kernels/README.md`.
5. **A weight is packed on first use and kept** until its buffer is freed or written. The buffer type exists
   to know when that is, so only a leaf in one of its buffers, marked as weights, is taken. A graph that writes
   to a weight is not seen. A model's Q8_0 matrices are then in memory twice.
6. **What the NPU cannot do goes to the CPU**, in the same call and with the host's thread count. A NaN or
   infinite activation sends that one product, a weight BFP16 cannot hold sends its own products. A driver
   error sends every product from then on, with one warning.
7. **Nothing is open across a fork.** The driver ties an open device to the memory of the process that opened
   it. A child that uses the one it inherited gets wrong results or hangs the NPU for the whole machine until
   the driver is reset, and Python forks by default before 3.14. So a fork closes the device first, and each process opens
   its own at its next product. The price is that the weights are packed again.
8. **It is off by default**: `-DLOOM_GGML_XDNA2=ON`, x86-64 Linux.

## Consequences

Ryzen AI 9 HX 370, 4 threads, Parakeet-TDT 0.6b v3 in Q8_0, 11 s of audio. "Busy" is while a 9B language model
writes on the GPU of the same chip.

| device | time | CPU time | time, busy |
|---|---|---|---|
| CPU | 0.46-0.47 s | 1.8 s | 0.73-1.21 s |
| XDNA2 + CPU | 0.29 s | 0.80 s | 0.37-0.40 s |
| Vulkan (Radeon 890M) | 0.14 s | 0.04 s | 0.50 s |

* The NPU is worth it over the CPU, and beside a GPU that has other work. An idle GPU is faster.
* One product is 2-6x faster than on four cores. The model gains 1.6x, because the additions, norms and
  convolutions between the products stay on the CPU.
* BFP16 is less exact than the CPU's product: a relative error of 0.009 against 0.005 on random data.
  On 73 LibriSpeech clips Parakeet makes 44 errors in 1,150 words (3.83 %) on either, and 72 texts are identical.
* The first product after a fork takes about 50 ms, because the device is opened and the weight is packed again.
* Power was not measured.

## Alternatives considered

* **ggml-xdna as it is.** It needs 15 patches to ggml-vulkan, and gives nothing to a build without Vulkan.
* **Its Rust driver as a dependency.** loom builds with a C++ compiler alone. The part we need is small.
* **XRT**, AMD's own runtime. It is a large system package that few distributions ship.
* **Building the program from source here.** It needs MLIR-AIE and Peano, several gigabytes, on every machine
  that builds loom.
* **A GPU-type device**, as ggml's other NPU backends are. That is for a device that runs whole graphs. This one
  runs products, and `"gpu"` must not resolve to it.
