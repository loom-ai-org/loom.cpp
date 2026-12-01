---
type: epic
status: active
domain: inference-engine
last_updated: 2026-11-30
---

# Epic-01: The Data-Driven ggml Inference Engine Core

## 1. Context and Scope

`loom.cpp` is the runtime: the `ggml` engine, its primitive registry, its Lua bridge, its caches and
its tokenizers. It targets edge devices, and the property that decides most of its design is that
**it hardcodes no model**.

In scope: graph construction and reuse, the primitive registry, memory/allocator behaviour, KV and
conv-state caches, per-*task* C++ (tokenizers, CTC decode, generation), the Lua bridge, and the pinned
`ggml` dependency.

Out of scope: anything per-*model*. That belongs to [Epic-02](epic-02-mil-exporter-and-compiler.md) —
see [ADR-003](../adrs/adr-003-per-model-complexity-in-the-exporter.md).

## 2. Architectural Overview

A model is one GGUF carrying its own **graph topologies** as JSON metadata and its own **driver
script** as embedded Lua, alongside the weights those describe. The engine parses them and builds the
`ggml` graph at run time.

* **Two contexts.** A persistent *model context* holds the weights, memory-mapped from the GGUF. An
  ephemeral *compute context* holds the DAG and its activations.
* **Symbol table.** `name → ggml_tensor*`, seeded with the weights and extended as nodes compute, so
  downstream nodes reference producers by name.
* **Primitive registry.** JSON op string → `ggml` call. A primitive may query the backend and emit
  either a native op or an exactly-equivalent composition
  ([ADR-007](../adrs/adr-007-backend-capability-negotiation.md)).
* **Dynamic axes, not dynamic shapes.** `ggml` has no dynamic dimensions, so a new sequence length is a
  new graph. `GraphBuilder` **retains the last graph** and returns it unchanged when the axes repeat —
  so an ODE solver's steps, an LSTM's timesteps or a decode loop build once, not once per iteration.
* **Allocation** uses `ggml_gallocr`'s two-pass strategy rather than hand-estimated byte sizes. The
  compute buffer is given back once eight consecutive calls, reuses included, each needed at most half
  of it. A single small call is not enough, because an alternating short/long workload would then free
  and refault it on every switch. A host can hold the buffer instead, or release it now
  ([ADR-072](../adrs/adr-072-the-compute-buffer-shrinks-after-a-window-of-under-use.md)).
* **Caches.** `KvCache` and `ConvStateCache` are attached per session;
  [ADR-016](../adrs/adr-016-kv-cache-shape.md) covers the KV cache's shape and its limits.
* **Orchestration is Lua** ([ADR-002](../adrs/adr-002-embedded-lua-drivers.md)); every model reaches
  inference through `infer`.

* **Retained outputs are the inter-module edge.** A module owns an `OutputStore`, and a driver hands
  the next graph `{from = 'module'}` rather than a Lua table, so an intermediate never becomes host
  doubles ([ADR-031](../adrs/adr-031-a-driver-edge-is-a-reference-unless-the-host-does-arithmetic.md)).
  On a CPU build it is not copied either: the consumer's declared input, and every view of it, points
  at the store for that call and is pointed back at the next `build()`
  ([ADR-073](../adrs/adr-073-a-referenced-input-is-read-in-place.md)). Three
  bindings write a store WITHOUT a build — `run_recurrent_and_retain`, `run_bi_recurrent_and_retain`
  and `expand_by_duration_and_retain`, which put a recurrence's sequence and a frame expansion there
  ([ADR-032](../adrs/adr-032-an-interleave-is-a-layout-a-concatenation-is-a-graph.md)).
* **Noise has two homes, both on the one `rng_` stream.** A sampler's starting state is drawn by
  `run_ode` from `n_elems`. Noise that a graph takes as an input is drawn by the driver with
  `loom.gaussian_array` / `uniform_array`, in the reference's order, and a caller may override either
  ([ADR-042](../adrs/adr-042-a-samplers-noise-is-the-engines-a-graph-inputs-noise-is-the-drivers.md)).
* **A driver can reach its file's vocabulary.** `loom.tokenize(text)` and `loom.detokenize(ids)` use the
  byte-level BPE of the model whose modules the bridge runs, loaded on first use. `detokenize` returns the
  vocabulary's bytes, an incomplete character included. They exist for a reference that holds text where a
  driver holds ids: Qwen3-ASR's stream re-encodes its last answer before cutting it
  ([ADR-121](../adrs/adr-121-qwen3-asr-streams-the-way-its-reference-does-re-encoding-only-what-changed.md)).

**Two gotchas worth knowing before changing anything here.** Graph reuse and length-dependent constants
interact: a constant folded into a retained graph at one length is wrong at another, and the failure is
silent — anything derived from an axis must be an input, not a baked constant. And a retained graph
ends in a `cpy` into the store's own tensors, so **a store reshaped by one of those non-build bindings
invalidates the cached graph**; `GraphBuilder` keys its cache on the store's `layout_epoch()` for
exactly that, and on a counter rather than the slot addresses because a freed store's address is handed
straight back ([Retro-045](../retros/retro-045-the-allocator-handed-the-same-address-back.md)).

## 3. Related Decisions and Artifacts

| | |
|---|---|
| Full design | [`docs/SPECIFICATION.md`](../SPECIFICATION.md) |
| KV cache | [`docs/KV-CACHE.md`](../KV-CACHE.md), [ADR-016](../adrs/adr-016-kv-cache-shape.md) |
| Compute buffer | [ADR-072](../adrs/adr-072-the-compute-buffer-shrinks-after-a-window-of-under-use.md) |
| Inputs by reference | [ADR-031](../adrs/adr-031-a-driver-edge-is-a-reference-unless-the-host-does-arithmetic.md), [ADR-073](../adrs/adr-073-a-referenced-input-is-read-in-place.md), [Retro-083](../retros/retro-083-a-pointer-swap-test-must-read-through-a-view.md) |
| Foundational | [ADR-001](../adrs/adr-001-data-driven-gguf-topologies.md), [ADR-002](../adrs/adr-002-embedded-lua-drivers.md), [ADR-003](../adrs/adr-003-per-model-complexity-in-the-exporter.md) |
| Verification | [ADR-015](../adrs/adr-015-ci-and-gate-test-classes.md) |
| Driver VM, draws | [ADR-139](../adrs/adr-139-the-engine-runs-in-a-browser-on-webgpu-or-the-cpu.md) (`LOOM_LUA=puc`: PUC Lua 5.1 + LuaBitOp where LuaJIT cannot go), [ADR-141](../adrs/adr-141-seeded-draws-are-the-same-numbers-on-every-standard-library.md) (seeded draws identical on every standard library), [ADR-147](../adrs/adr-147-a-models-scripts-run-in-a-sandbox.md) (a model's scripts run in a sandbox: no io, os, package, debug, FFI or bytecode) |
| Retros | [Retro-001](../retros/retro-001-layout-healing-heuristics.md), [Retro-003](../retros/retro-003-tdt-decoder-recomputed-its-prediction-network.md), [Retro-004](../retros/retro-004-luajit-array-limit-caps-prefill.md), [Retro-045](../retros/retro-045-the-allocator-handed-the-same-address-back.md) |
| Active tasks | [correctness](../backlog/active-index.md#engine--correctness) · [performance](../backlog/active-index.md#engine--performance) |

## 4. Standing Scope Limitations

These are deliberate boundaries, not defects. Each names what would have to change.


- **`KvCache` is single-sequence.** No multi-stream/multi-sequence support. A RING is the one second
  addressing policy (`loom.kv_cache_ring`, since 2026-10-02): position p in cell `p % kv_size`, which
  is a sliding window exactly when every cached layer has the same one
  ([ADR-066](../adrs/adr-066-a-uniform-sliding-window-is-a-ring-kv-cache.md), Kyutai STT). The
  `ggml_set_rows` index-tensor indirection this entry used to list alongside them **exists since
  P4.0.15** — writes are addressed by a cell-index tensor, and `KvCache::fill_cell_index` is the single
  place an addressing policy goes -- the ring is the second. Otherwise only the contiguous append
  `[n_past, n_past + n_tokens)` is written, reads are a plain view over `[0, n_kv)`, and there is one
  `kv_size` for every layer. **A model needing two independent sequences
  gets two CACHES**, which is how family 10's classifier-free guidance runs (a topology declaring
  `kv_cache_scope: "private"`, [ADR-023](../adrs/adr-023-a-second-stream-is-declared-not-derived.md)) --
  that is a workaround at the allocation level, not multi-sequence support, and it costs a full cache
  per stream.
- ~~**Decoding is greedy, always.**~~ **Closed by P4.24**, and extended for family 10:
  `loom.sample_row` draws with temperature/top-k/top-p, `lo`/`hi` restrict it to an id window, and
  `guidance` combines two modules' logits ([Epic-06 §4](epic-06-high-level-api-and-hosts.md),
  [ADR-024](../adrs/adr-024-guidance-belongs-in-the-sampler.md)). What is still greedy-only is
  `Generator::argmax` in `src/core/generation.cpp`, the legacy per-model driver path — see the entry
  below, which is that one and not this.
- **KV cache storage is always F32.** No quantized cache types (`Q8_0` etc.). Weight quantization is
  handled per-model by the MIL exporter's `quantize=` kwarg (LFM2, Qwen3) — KV-cache quantization is a
  separate, still-untouched runtime concern (different mechanism, different point in the inference
  pipeline; check how the KV cache is currently allocated/typed before assuming it's a trivial extension).
- **`Generator::argmax` is greedy argmax only** (`src/core/generation.cpp`). No temperature, top-k,
  top-p, or repetition penalty. It is the legacy per-model driver path rather than the bridge's, so it
  is a limitation of code that is on its way out rather than of the engine.
- **Only one level of `repeat_for` nesting** is supported in the JSON graph schema
  (`include/loom/core/graph_topology.h`'s `RepeatBlock::nodes` is a flat `vector<TopologyNode>`, not
  recursive).
- **`GgufModel::hparam_env()` only surfaces numeric scalar KV types** into the `SymbolEnv`; string, bool,
  and array-typed `loom.*` KVs are silently skipped.
- **No chunked/windowed inference for long CTC audio** — cost grows O(n²) with length (attention over the
  whole clip at once), per an explicit prior choice to defer this. Would need window size/overlap
  selection and stitching per-window CTC token sequences at the boundaries. It covers two families now,
  not one: family 1's Conformer-CTC, and family 4's wav2vec 2.0 / HuBERT / data2vec, which
  `transcribe` feeds in a single call for the same reason (`loom.clip_samples` is 0, so there is no
  window to seek). Family 4's export declares a 30-second `RangeDim` at trace time and nothing enforces
  it at run time; a longer clip does not fail, it costs quadratically.
- **Only the small (16-layer, `d_model=176`) Conformer-CTC checkpoint has been verified.** Larger variants
  should work unmodified (topology is generated entirely from `model_config.yaml`) but this is unexercised.
- **Remaining BPE pretokenizer families** beyond the ~40 already in `bpe_vocab.cpp`'s `pre_spec_table()`
  (CJK-script splitters, case-transition/camelCase shapes, `byte_encode=false` SPM-style-BPE families like
  gemma4/sarvam-moe) raise a named error rather than being supported — bounded, add one when a real model
  needs it, per `pre_spec_table()`'s own comment.
- **General multi-scheme quantization tool.** `tools/quantize/quantize_gguf_q8_0.py` is Q8_0-only,
  single-model-shaped. A model-agnostic tool covering more of ggml's quant families, plus a
  per-tensor-role policy (skip norm weights/embeddings) rather than blanket quantization, is unbuilt.
- **Attention-variant primitives beyond `ATTENTION`/`REL_POS_ATTENTION`** (e.g. a dedicated
  flash-attention op) — add only when a real model needs one, not speculatively. The Shaw family
  (`REL_POS_ATTENTION_SHAW`, `REL_TO_ABS_SHAW`, `ABS_TO_REL_SHAW`) and `loom.pad_crop_relative_embeddings`
  were retired on 2026-10-11. No exported topology used them: VITS and Supertonic trace their relative
  positions into ordinary ops.


## 5. The ggml Pin

The dependency is pinned in `cmake/GgmlPin.cmake` and carries loom's own patches
([ADR-014](../adrs/adr-014-patch-ggml-rather-than-write-kernels.md)). A bump is real work — v0.16.0 →
v0.19.0 was 154 upstream commits — and is filed as its own item so a behavioural change never rides
along with a correctness fix.


`cmake/GgmlPin.cmake` held `v0.16.0` (`524f974b`, 2026-07-10). Upstream master `8846b79e` (2026-08-12)
was **154 commits ahead**. Filed as its own item deliberately: it was discovered while asking whether
upstream had fixed the NPU device-type question (it had not — P4.8e), and **nothing in the gap changes
that design**, so tangling a pin bump into that work would have mixed a behavioural change into a
correctness fix.

**The target is a TAG, not master.** Three tags had shipped since the pin — v0.17.0, v0.18.0/1, v0.19.0
— and `v0.19.0` (`30bf8685`, tagged 2026-08-07) carries **153 of the 154 commits**, master being one
commit ahead of it. So the whole gap is available without pinning a moving branch, which the file's own
convention (a tag plus its commit, so a backend package cannot drift from the base) requires anyway.

What is known about the gap, from reading rather than building:

* **One new backend directory, `ggml-et`** — an accelerator platform requiring a proprietary SDK at
  `/opt/et` (`aifoundry-utils`), with a `GGML_ET_SYSEMU` mode that runs against an emulator instead of
  hardware. It returns `GGML_BACKEND_DEVICE_TYPE_GPU`, which is the third data point in P4.8e's
  argument. Unbuildable here; listed so the next backend survey does not rediscover it.
* **The device-type enum is byte-identical**, comments included, so `primary_rank` needs nothing.
* Not surveyed: op coverage changes, which is the part that could matter to P4.7d's support matrix and
  to the two remaining splits in the zoo (`ATAN`, Whisper's 400-wide reflect pad).

### The result: nothing moved, to every digit

Baselines were captured on the old pin first, because the thing to detect here does not fail a test —
a backend kernel that stops claiming an op raises the split count and only shows up as lost speed.

| | `ci` | `gate` | conformer | causal_lm_kv |
|---|---|---|---|---|
| CPU (dev box) | 58/58 | 82/82, 8 ran | — | — |
| Vulkan (dev box) | 58/58 | 82/82 | 2104 / 0, **1 split**, rel 3.520e-03, rms 4.292e-02 | **1 split**, 2034 / 0 |
| CUDA (workstation) | 58/58 | 82/82 | 2104 / 0, **1 split**, rel 3.492e-03, rms 4.188e-02 | **1 split**, 2034 / 0 |

Every one of those equals its pre-bump baseline exactly — same max delta, same element index `[9147]`,
same rms, same node and split counts, on both backends. That is stronger than "no regression": the
kernels compute **bit-identically** across 153 commits, so nothing changed a reduction order or a
kernel selection underneath us. The build itself was the other half of the evidence and passed
silently: no API breakage in the engine, no new warning from any file this repo owns.

**What this does NOT cover, since "82 tests" overstates the reach.** Only **8** gate tests actually
run: `v4` holds GGUFs, and most gate tests want PyTorch reference directories that are not in it. So
the zoo-wide split comparison this item asked for is really two models on two backends. The breadth
claim rests on the build and the ci suite; the numerical claim is narrow and should be quoted as such.

**`ggml-et`, the one new backend directory, was not built** — it needs a proprietary SDK at `/opt/et`.
It is read about in P4.8e, where its unconditional `GGML_BACKEND_DEVICE_TYPE_GPU` is the third data
point in that argument.

### A build trap that cost a wasted cycle, and it is about this LAN rather than about ggml

The first CUDA rebuild died with `ninja: error: manifest 'build.ninja' still dirty after 100 tries,
perhaps system time is not set`. The cause is that **the workstation's clock is ~290 s behind the dev
box**, and `rsync -a` preserves mtimes — so every synced file lands with an mtime in the workstation's
*future*. Editing `GgmlPin.cmake` made CMake re-run, and ninja then regenerated `build.ninja` in a loop
because its input was permanently newer than its output.

Same root cause as the stale-`.o` trap recorded in P4.8e, from the opposite direction. **The rule for
this LAN: `touch` the tree on the workstation after every rsync**, before building.

A second, unrelated self-inflicted wound worth naming because it hid the first: `pgrep -f "cmake
--build build-cuda"` run over ssh **matches its own shell**, whose command line contains the pattern.
It reported "still building" for a build that had already failed. Bracket the pattern (`[c]make`), or
watch the log for a terminal marker rather than watching for a process.


### v0.19.0 → v0.26.0 (2026-10-09): two patches gone, one numeric choice, the Vulkan alignment fix

544 upstream commits. Of loom's 27 patches, **two left because upstream now has them**: `ggml-0016`
(Metal leading pad, llama.cpp #29561) and `ggml-0025` (Metal norm, #26708). The other 25 were rebased
as a stack (the patch files are now regenerated from it), and several were re-ported by hand rather than
merged: upstream rewrote Vulkan's matmul pipeline setup into a keyed map (`ggml-0023` is now a
`prec_f32` key field), split the Metal shaders into per-op files (`0014`, `0015`, `0024` moved with
them), and took `FC_NORM`'s function-constant id that `0015` had used. Per-patch detail is in
[`cmake/patches/UPSTREAM.md`](../../cmake/patches/UPSTREAM.md). The engine needed two source changes:
`ggml_ssm_scan` gained a rollback depth `K` (1 is the old op), and `ggml_mul_mat_set_prec` became
`ggml_prec_set_acc`, which writes the same `op_params[0]` the GPU precision patches read.

**The bump is what fixed EnCodec and DAC on NVIDIA Vulkan.** llama.cpp #28253 (ggml `04d63b27`) binds
every binary op's descriptor at an aligned offset and passes the misalignment in push constants, which
is the `GET_ROWS` abort a 16-byte-aligned device hit. Gated as a control: the rc15 package on the same
5090 harness still aborts with `ggml-vulkan.cpp:11863 GGML_ASSERT(dst->op != GGML_OP_GET_ROWS || ...)`.

**One numeric choice, made by the user: `ggml-0011` keeps F32 on x86.** Upstream (#29806) now admits a
ragged `k` on x86 and finishes it with a masked vector load. Against f64 it is as accurate as 0011's
out-of-line scalar tail, as fast on aligned shapes and ~9% faster on a ragged one -- but the summation
order differs, and CosyVoice3's free-running waveform gate moved 10x on that alone (RMSE 2.7e-3 →
2.7e-2, bound 2e-2), every teacher-forced stage passing. With 0011 kept for F32, CosyVoice3 is
bit-identical to the v0.19.0 pin; upstream's tail serves only F16/BF16 there.

| | result |
|---|---|
| CPU, dev box | `ci` 114/114, `gate` 97/97 (29 ran) |
| Vulkan, Radeon Vega 3 | card gate 52/53 -- MOSS-TTS (16 GB) loses the device, identically on the rc15 package: this iGPU's limit, first tried here (rc15's sweep stopped at 2.6 GB) |
| Vulkan, RTX 5090 | card gate 52/53 -- EnCodec and DAC now pass, and so does MOSS-TTS; F5-TTS still clips at 1.2055, unchanged from rc15; fixed since by `ggml-0028` ([Retro-077](../retros/retro-077-a-gpus-f32-convolution-was-half-precision-too.md)) |
| CUDA, RTX 5090 (sm_120) | card gate **53/53**, F5-TTS included -- its clip is NVIDIA-Vulkan-only |
| Metal, M1 Pro | card gate 11/11 on `MTL0` and 11/11 on the Mac CPU: rc15's seven (SenseVoice is `0024`, Kokoro the norm upstream now owns) plus VITS, EnCodec, DAC, Soprano for the re-ported conv kernels (`0014`, `0015`) and upstream's pad |

**Two harness traps, both mine.** The dev box (33 GB) cannot hold the gate suite and a card sweep at
once; running them together got every background job killed for memory. And a GPU package must take its
`_loom` extension from the same release as its Python layer: a pre-rc15 extension under the current
engine segfaulted in `embed` on exactly the two cards whose door rc15 changed.
