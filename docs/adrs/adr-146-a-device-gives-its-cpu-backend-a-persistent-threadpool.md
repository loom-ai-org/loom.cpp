---
type: adr
status: accepted
date: 2026-11-28
domain: edge-performance
tags: [performance, threading, cpu, ggml, fork]
supersedes: []
---

# ADR-146: A Device Gives Its CPU Backend a Persistent Threadpool

Serves [Epic-05](../epics/epic-05-edge-performance.md). Follows
[ADR-136](adr-136-a-recurrent-sweep-runs-its-cells-on-one-thread.md), which took the case where creating
threads mattered most (a sweep's per-timestep graphs), and closes the hub item it left.

## Context

ggml's CPU backend holds no threadpool unless it is given one. Every graph compute then makes a disposable
pool: it creates N - 1 worker threads, runs the graph, and joins them (`ggml_graph_compute`). A model that
computes one graph per token or per frame pays that once per graph, and on the 24-core workstation a
compute creates 23 threads.

`ggml_backend_cpu_set_threadpool` lets a caller give the backend a pool made once
(`ggml_threadpool_new`). The CPU registry exports both, with `ggml_threadpool_free`, through its proc
address, so the `GGML_BACKEND_DL` build the wheels ship can reach them (Epic-05 §2).

A prototype of exactly that was measured twice before this ADR, both times without a gain:

* Pi 4, 4 threads, 3 paired rounds: VITS 0.993x, Moonshine 1.019x, Qwen3 decode 0.997x, Pocket TTS
  1.011x, Paradee 1.004x at poll 50; Qwen3 1.004x and Pocket 1.004x at poll 0.
* rawi on a Ryzen 3 3250U, 2 threads: 0.99-1.02x at poll 0 and 50
  ([ADR-144](adr-144-a-bilstm-stack-swept-a-layer-at-a-time-projects-every-layer.md)).

What the prototype did not handle is `fork()`. A pool's workers are threads, and a forked child has only
the thread that called `fork`. Its first compute on the parent's pool waits at ggml's barrier for workers
that do not exist, and never returns. Python's `multiprocessing` forks by default on Linux before 3.14, so
for loom-py this is ordinary use. The disposable pool never had the problem, because its threads do not
outlive a compute.

## Decision

1. **Every CPU backend a `Device` opens gets one persistent pool**: the primary when it is the CPU, and
   the CPU fallback of a GPU primary. The pool is made with `ggml_threadpool_params_default(n)`, the same
   parameters the disposable pool uses (poll 50, inherited affinity), at the Device's thread count. A
   graph that asks for fewer threads (ADR-136's one-thread sweeps, through `ScopedCpuThreads`) runs on the
   pool's first workers, and ggml leaves the rest waiting.
2. **On by default.** `LOOM_CPU_POOL=0` turns it off. `LOOM_CPU_POOL_POLL` (0-100) sets ggml's `poll`.
   There is no pool at one thread, which has no workers to keep, and none in the browser build, whose
   workers come from emscripten's own pool and which was not measured. `loom::persistent_cpu_threadpool()`
   says whether a Device opened now would have one.
3. **A fork keeps working.** A `pthread_atfork` handler detaches every pool from its backend before the
   fork, which also pauses it (`ggml_backend_cpu_set_threadpool` pauses the pool it replaces), and
   reattaches it in the parent, where a paused pool resumes at its next compute. In the child the backends
   stay detached and compute on disposable pools, as before this ADR. The child never frees the parent's
   pools, because freeing a pool joins its workers.
4. **A one-thread scope takes the pool off its backend.** `ScopedCpuThreads(backend, 1)` detaches the
   pool for its lifetime and reattaches it after. A one-thread compute on a pool still takes the pool's
   mutex and wakes its workers, and a disposable pool of one thread creates none. Without this, rawi's
   per-step sweep (about 210 one-thread cell graphs a sentence) was 1-4% slower with the pool.
5. **The Device owns the pools** and frees them before its backends, so a pool leaves the fork registry
   before the backend it names is freed.

## Measurements

rawi ensemble, 934 sentences, AMD Ryzen 3 3250U, 2 threads (the default there), F32. The default against
`LOOM_CPU_POOL=0`, three interleaved rounds, each value the median per-sentence ratio of off over on
(above 1 means the pool is faster):

| | round 1 | round 2 | round 3 |
| :--- | ---: | ---: | ---: |
| per-step, pool attached in the sweeps | 0.993 | 0.985 | 0.964 |
| per-step, detached in one-thread scopes (decision 4) | 0.993 | 0.987 | 1.013 |
| projected, detached in one-thread scopes | 1.002 | 1.004 | 0.989 |

The output is bit-identical in every arm. With decision 4 the pool is within noise on this machine, as the
prototype was on the Pi 4.

The 24-core workstation (Intel Core Ultra 9 285K: P-cores 0-7, E-cores 8-23), 2026-11-29, CPU only, F32.
One build, the default against `LOOM_CPU_POOL=0`, three ABBA rounds per cell, the threads set with
`LOOM_N_THREADS` (24 is the default there). Each value is the ratio of off over on per round (above 1
means the pool is faster). The timings are end to end, so they include the driver's host work while the
pool's workers poll:

| threads | Moonshine tiny, jfk | Pocket TTS, 60 frames | VITS (miro) | Qwen3-0.6B, 64 tokens of decode |
| ---: | :--- | :--- | :--- | :--- |
| 24 | 5.58, 4.76, 6.14 | 2.82, 2.25, 4.02 | 2.53, 2.29, 2.27 | 1.08, 1.04, 1.04 |
| 22 | 3.93, 3.93, 4.07 | 1.33, 1.90, 1.35 | 1.96, 1.98, 1.84 | 1.07, 1.06, 1.03 |
| 16 | 2.90, 2.91, 2.93 | 1.25, 1.27, 1.24 | 1.50, 1.48, 1.50 | 1.06, 1.04, 1.06 |
| 8 | 1.84, 1.86, 1.75 | 0.93, 0.89, 0.93 | 1.13, 1.14, 1.14 | 0.93, 0.92, 0.94 |

With the pool, Moonshine takes 0.054 s at 24 threads, against 0.264 s without. Every arm returned the same
transcript, checksum or token hash. The off arm is the noisy one, since thread creation varies from run
to run (Pocket's off times at 24 threads ranged 0.51-1.28 s).

The two losses at 8 threads come from where the workers run, not from the pool. The likely mechanism:
on this hybrid CPU a fresh thread lands on an idle P-core, while a worker that persists and sleeps can be
woken on an E-core. Pinned with `taskset`, two ABBA rounds each, the pool wins:

| 8 threads, pinned | Pocket TTS | Qwen3 decode |
| :--- | :--- | :--- |
| P-cores 0-7 | 6.49, 1.41 (on 0.386 s) | 1.55, 1.01 (on 2.12 s) |
| E-cores 8-23 | 1.19, 1.18 | 1.04, 1.03 |

The pinned pool on the P-cores is faster than either unpinned arm (Pocket 0.465 s on and 0.420 s off
unpinned; Qwen3 2.27 s and 2.14 s). The pool stays on by default: at the default thread count it is
1.04-6x faster, and it is neutral on the 2-core and 4-core machines.

## Options not taken

* **Keep the disposable pool.** It is what the engine did, and on the two machines measured it costs
  nothing. It is not chosen because a pool made once is the shape ggml provides for a caller that computes
  many graphs, and it removes thread creation from every compute on machines with many cores, where the
  hub item left the cost unmeasured.
* **One pool shared by every Device in the process.** A ggml pool is not reentrant: two Devices computing
  at once on two host threads would share one barrier. Sleeping workers cost little, so each CPU backend
  gets its own.
* **Recreating the pool in the child on first use.** The engine has no single point before every compute
  where it could check the process id, and ggml's compute reads the backend's pool directly. Detaching
  before the fork needs no such point.
* **`poll = 0` by default.** It changes how workers wait inside a graph, which the disposable pool does at
  50. The two measured the same on the Pi 4 and on rawi, so the default stays ggml's, and
  `LOOM_CPU_POOL_POLL` is there to A/B it.

## Consequences

* A process with a Device keeps N - 1 worker threads per CPU backend for the Device's lifetime. They
  sleep after ggml's bounded poll, so an idle process uses no CPU.
* `test_cpu_threadpool` checks that the workers outlive a compute, that results do not change (also on one
  thread), that `LOOM_CPU_POOL=0` and one thread turn the pool off, and that a child forked after a compute
  computes twice and exits. With the fork handlers removed, the child is stuck at the barrier until the
  test's alarm kills it, and the test fails.
* A fork while another thread is inside a compute is not supported, as before.
* Windows has no `fork`, so the handlers are not built there.
* On a hybrid CPU run with fewer threads than it has cores, the OS can wake the pool's workers on E-cores:
  Qwen3 decode and Pocket TTS measured 7% slower unpinned at 8 of 24 threads. `taskset` onto the P-cores
  (or `LOOM_CPU_POOL=0`) recovers it.
