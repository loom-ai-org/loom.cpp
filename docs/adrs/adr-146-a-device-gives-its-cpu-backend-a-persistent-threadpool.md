---
type: adr
status: accepted
date: 2026-11-28
domain: edge-performance
tags: [performance, threading, cpu, ggml, fork]
supersedes: []
---

# ADR-146: Above Eight Threads, a Device Gives Its CPU Backend a Persistent Threadpool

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

1. **A `Device` that runs more than 8 threads gives every CPU backend it opens one persistent pool**: the
   primary when it is the CPU, and the CPU fallback of a GPU primary. The pool is made with
   `ggml_threadpool_params_default(n)`, the same parameters the disposable pool uses (poll 50, inherited
   affinity), at the Device's thread count. A graph that asks for fewer threads (ADR-136's one-thread
   sweeps, through `ScopedCpuThreads`) runs on the pool's first workers, and ggml leaves the rest waiting.
2. **The default follows the thread count** (`LOOM_N_THREADS`, else the physical cores): on above 8, off
   at 8 or fewer. `LOOM_CPU_POOL=1` turns it on at any count above one and `LOOM_CPU_POOL=0` turns it
   off; any other value, empty included, leaves the default. `LOOM_CPU_POOL_POLL` (0-100) sets ggml's
   `poll`. There is no pool at one thread, which has no workers to keep, and none in the browser build,
   whose workers come from emscripten's own pool and which was not measured.
   `loom::persistent_cpu_threadpool()` says whether a Device opened now would have one. From 10 threads
   up the pool was never slower for any model measured, and at 24 it is up to 6x faster. At 8 two
   models were up to 7% slower, and on the 2- and 4-thread machines it was within noise while its
   workers' polling between graphs still costs CPU. The cutoff sits between the last count that lost
   (8) and the first that did not (10); 9 was not measured.
3. **A fork keeps working.** A `pthread_atfork` handler takes every attached pool off its backend before
   the fork and reattaches it in the parent. In the child the backends stay detached and compute on
   disposable pools, as before this ADR. The child never frees the parent's pools, because freeing a pool
   joins its workers.
4. **The fork handler resumes the pool it takes off.** `ggml_backend_cpu_set_threadpool` pauses the pool
   it replaces. If another thread is inside a compute on that pool, a worker can see the pause before it
   sees the graph (`ggml_graph_compute_thread_ready` checks `pause` first), go to sleep, and leave the
   compute waiting at the barrier forever. Resuming the pool wakes it, and it finds the graph. ggml does
   not export `ggml_threadpool_pause`/`resume` through the proc address, so ggml-0066 adds them
   ([UPSTREAM.md PR 61](../../cmake/patches/UPSTREAM.md)). Without the resume, forking every 0.5-3 ms
   while another thread computed hung at 4 and at 24 threads (Measurements).
5. **A one-thread scope takes the pool off its backend.** `ScopedCpuThreads(backend, 1)` detaches the
   pool for its lifetime and reattaches it after, and the fork handlers leave such a pool alone. A
   one-thread compute on a pool still takes the pool's mutex and wakes its workers, and a disposable pool
   of one thread creates none. Without this, rawi's per-step sweep (about 210 one-thread cell graphs a
   sentence) was 1-4% slower with the pool.
6. **The Device owns the pools** and frees them before its backends, so a pool leaves the fork registry
   before the backend it names is freed.

## Measurements

**Small machines.** rawi ensemble, 934 sentences, Ryzen 3 3250U, 2 threads (the default there), F32,
pool against none, three interleaved rounds, each value the median per-sentence ratio of off over on
(above 1 means the pool is faster):

| | round 1 | round 2 | round 3 |
| :--- | ---: | ---: | ---: |
| per-step, pool attached in the sweeps | 0.993 | 0.985 | 0.964 |
| per-step, detached in one-thread scopes (decision 5) | 0.993 | 0.987 | 1.013 |
| projected, detached in one-thread scopes | 1.002 | 1.004 | 0.989 |

The output is bit-identical in every arm. With decision 5 the pool is within noise there, as the
prototype was on the Pi 4.

**Speed on 24 cores.** Intel Core Ultra 9 285K (P-cores 0-7, E-cores 8-23), 2026-11-29, CPU only, F32.
Pool against none, three ABBA rounds per cell, the threads set with `LOOM_N_THREADS` (24 is the default
there), ratio of off over on per round. End to end, so the driver's host work between graphs is in:

| threads | Moonshine tiny, jfk | Pocket TTS, 60 frames | VITS (miro) | Qwen3-0.6B, 64 tokens of decode |
| ---: | :--- | :--- | :--- | :--- |
| 24 | 5.58, 4.76, 6.14 | 2.82, 2.25, 4.02 | 2.53, 2.29, 2.27 | 1.08, 1.04, 1.04 |
| 22 | 3.93, 3.93, 4.07 | 1.33, 1.90, 1.35 | 1.96, 1.98, 1.84 | 1.07, 1.06, 1.03 |
| 16 | 2.90, 2.91, 2.93 | 1.25, 1.27, 1.24 | 1.50, 1.48, 1.50 | 1.06, 1.04, 1.06 |
| 12 | 2.52, 2.47, 2.51 | 1.19, 1.17, 1.13 | 1.39, 1.35, 1.35 | 1.02, 1.02, 1.02 |
| 10 | 2.01, 2.16, 1.98 | 1.12, 1.08, 1.06 | 1.21, 1.28, 1.27 | 1.00, 1.02, 1.02 |
| 8 | 1.84, 1.86, 1.75 | 0.93, 0.89, 0.93 | 1.13, 1.14, 1.14 | 0.93, 0.92, 0.94 |

The 12 and 10 rows were measured on 2026-11-30, with `LOOM_CPU_POOL=1` against `=0`, and the 8 row again
beside them: Moonshine 1.78, 1.83, 1.96; Pocket 1.00, 0.94, 0.93; VITS 1.25, 1.15, 1.09; Qwen3 0.96, 0.93,
0.96. Moonshine takes 0.054 s at 24 threads with the pool, against 0.264 s without. Every arm returned the
same transcript, checksum or token hash.

The two losses at 8 threads come from where the workers run, not from the pool. The likely mechanism:
on this hybrid CPU a fresh thread lands on an idle P-core, while a worker that persists and sleeps can be
woken on an E-core. Pinned with `taskset`, two ABBA rounds each, the pool wins:

| 8 threads, pinned | Pocket TTS | Qwen3 decode |
| :--- | :--- | :--- |
| P-cores 0-7 | 6.49, 1.41 (on 0.386 s) | 1.55, 1.01 (on 2.12 s) |
| E-cores 8-23 | 1.19, 1.18 | 1.04, 1.03 |

**What the workers cost between graphs** (same machine, 2026-11-30, `scripts/pool_probe.cpp spin`). A
512x128x8 matmul graph, then a busy wait standing in for the driver's host work, 1500-4000 times, median
of two ABBA pairs. The CPU column is all threads' CPU time per graph:

| threads | host work | on: per graph, CPU | off: per graph, CPU |
| ---: | ---: | :--- | :--- |
| 24 | 0 | 5 us, 0.12 ms | 4.2 ms, 76 ms |
| 24 | 2 ms | 2.0 ms, 48 ms | 6.8 ms, 87 ms |
| 8 | 0 | 3 us, 0.02 ms | 0.61 ms, 3.2 ms |
| 8 | 0.5 ms | 0.50 ms, 4.0 ms | 1.21 ms, 4.2 ms |
| 8 | 2 ms | 2.0 ms, 16 ms | 2.55 ms, 4.7 ms |

While the host works the pool's workers poll, so every core it owns stays busy (23.98 of 24, 7.99 of 8).
At 24 threads that is still less CPU than creating 23 threads per graph. At 8 threads with 2 ms of host
work between graphs it is 3.4x the CPU of the disposable pool, for a graph 1.27x faster. After the last
graph the workers poll once more and then sleep: 2.2 CPU-s at 24 threads (0.5-0.6 at 8) in the first 2 s,
then 0.0000 s over the next 8 s. An idle process costs nothing.

**Neighbours.** A scalar burner on 8 threads for 12 s, beside Pocket TTS (40 calls) started with it.
Beside Pocket at 16 threads (24 threads in all) the burner kept 98-103% of its solo rate in both arms.
Beside Pocket at 24 threads (32 in all) it kept 93% and 103% with the pool, 101% without. Pocket kept its
solo speed with the pool (0.126 s per call, against 0.129 s alone) and lost some without it (0.39-0.51 s,
against 0.21-0.38 s alone).

**Several Devices in one process**, each on its own host thread, Pocket TTS 8 calls and VITS 20 calls
each, slowest Device's seconds per call, median of two per arm:

| Devices x threads | Pocket on | Pocket off | VITS on | VITS off |
| :--- | ---: | ---: | ---: | ---: |
| 1 x 24 | 0.129 | 0.222 | 0.030 | 0.063 |
| 2 x 12 | 0.220 | 0.273 | 0.044 | 0.060 |
| 4 x 6 | 0.440 | 0.452 | 0.077 | 0.080 |
| 2 x 24 | 81.6 | 190.6 | 12.0 | 28.8 |

Every run gave the same checksum. **Two Devices that each take every core collapse, in both arms**:
Pocket 630x (on) and 860x (off) slower than one Device, VITS 400x and 460x. ggml's workers spin at every
node's barrier, and with twice as many spinning threads as cores, a descheduled worker holds every other
one at the next barrier.
The pool does not cause this and makes it less bad. Split the cores between the Devices and the pool is
1.0-1.4x faster.

**Fork.** A thread computes a matmul in a loop while the main thread forks every 0.5-3 ms and each child
computes twice (`pool_probe fork`, 60 s, 4 and 24 threads, pool on and off): 21,952 forks during 1.86M
parent computes at 4 threads and 191 during 214k at 24, every child and every parent result right, no
hang. Without decision 4 it hung in 4 of 14 runs of 2-20 s, about once per 30 s at ggml's poll 50. The
race is between the kickoff publishing a graph and a worker polling for it, and a worker that slept
after the last graph is slow to poll: at poll 0 the build without the resume hung 6 runs of 6 within
2 s, and the build with it ran 3 x 20 s (27,114 forks) at 4 threads and 252 forks at 24 with no hang.
A child's fork-to-exit at 24 threads is 0.39 s median with the pool against 0.044 s without, because the
parent, no longer creating threads, computes 60 times as often and the child's 24 disposable threads
compete with the parent's 23 workers.

**loom-py** (the `GGML_BACKEND_DL` build), Pocket TTS, each case a fresh interpreter with a 180 s
deadline, both arms: exit with a model alive, `del` then exit, `sys.exit` and `os._exit` while a daemon
thread computes, two models on two threads (12 threads each), and a `multiprocessing` fork pool of 4
mapping 16 syntheses of the inherited model while a thread computes in the parent (4 threads each). All
exit 0 with the right results in both arms. The binding holds the GIL through a compute, so a Python fork
never lands inside one; the C++ test above is what covers that.

## Options not taken

* **On at every thread count.** It was this ADR's first decision. Not chosen, because at 8 threads and
  below it buys nothing measured and costs something: two models 7% slower at 8 on a hybrid CPU, every
  owned core polling while the driver does host work (3.4x the CPU per graph at 8 threads with 2 ms
  gaps), and no gain on the 2- and 4-thread machines, which are where loom's edge targets are.
* **Off by default, opt-in only.** It was the decision between the two. The pool's costs it was meant to
  avoid were measured and are small or not the pool's (idle CPU, neighbours, several Devices), and the
  fork hang it guarded against is fixed and tested (decision 4). Off by default would leave 1.0-6x on the
  table on every many-core machine for users who never find the switch.
* **Keep only the disposable pool.** It costs nothing on the small machines measured. Not chosen,
  because on many cores it is up to 6x slower at the default thread count, and the pool is the shape ggml
  provides for a caller that computes many graphs.
* **A cutoff per machine, measured at run time.** It would place the boundary exactly, but a Device
  would have to time thread creation before its first compute, and the boundary moved little across the
  four models here. A fixed count, with `LOOM_CPU_POOL` to override it, is simpler to reason about.
* **One pool shared by every Device in the process.** A ggml pool is not reentrant: two Devices computing
  at once on two host threads would share one barrier. Sleeping workers cost little, so each CPU backend
  gets its own.
* **Recreating the pool in the child on first use.** The engine has no single point before every compute
  where it could check the process id, and ggml's compute reads the backend's pool directly. Detaching
  before the fork needs no such point.
* **Leaving the pool paused in the fork handler**, as `set_threadpool` does. That hangs a compute in
  flight on another thread (decision 4).
* **`poll = 0` by default.** It changes how workers wait inside a graph, which the disposable pool does at
  50. The two measured the same on the Pi 4 and on rawi, so the default stays ggml's, and
  `LOOM_CPU_POOL_POLL` is there to A/B it.

## Consequences

* With the pool on, a process keeps N - 1 worker threads per CPU backend for the Device's lifetime. They
  sleep after ggml's bounded poll, so an idle process uses no CPU.
* `test_cpu_threadpool` checks the default on both sides of the cutoff (off at 4 and 8 threads, on at 9
  and 24), that `1` and `0` force it either way and any other value is the default, that the workers
  outlive a compute when it is on, that results do not change (also on one thread), that one
  thread turns it off, that a child forked after a compute computes twice and exits, and that 2 s of
  forks while another thread computes on a poll-0 pool neither hangs nor changes a result. Without the
  fork handlers the child is stuck at the barrier until the test's alarm kills it. Without the resume the
  compute thread hangs and the test's deadline fails it, 5 runs of 5 on the workstation. At poll 50 the
  same test passed 6 runs of 6 without the resume, which is why it uses poll 0.
* A fork can still in principle land while another thread holds ggml's critical-section mutex
  (`ggml_critical_section_start`, taken briefly in every `ggml_init`), and a child that then calls
  `ggml_init` would wait forever. That is so with or without the pool. 0 of about 51,000 forks hit it.
* Windows has no `fork`, so the handlers are not built there.
* Devices whose threads add up to more than the cores collapse whether or not the pool is on. A host
  that runs several Devices should split the cores with `LOOM_N_THREADS`.
* On a hybrid CPU run with far fewer threads than it has cores, the OS can wake the pool's workers on
  E-cores: Qwen3 decode and Pocket TTS measured 7% slower unpinned at 8 of 24 threads, which the cutoff
  leaves off. A host that forces the pool on there should `taskset` onto the P-cores, which recovers it.
* The default changes with the machine: the same program gets a pool on a 16-core server and none on a
  Pi. `persistent_cpu_threadpool()` reports which.
