---
type: adr
status: accepted
date: 2026-12-22
domain: edge-performance
tags: [performance, threading, cpu, ggml, host-api]
supersedes: []
---

# ADR-153: A Device Keeps Its Own CPU Thread Count

Serves [Epic-05](../epics/epic-05-edge-performance.md). Fixes
[loom.cpp#164](https://github.com/loom-ai-org/loom.cpp/issues/164). Amends
[ADR-136](adr-136-a-recurrent-sweep-runs-its-cells-on-one-thread.md), whose `ScopedCpuThreads` put the count
back from the environment, and [ADR-146](adr-146-a-device-gives-its-cpu-backend-a-persistent-threadpool.md),
whose pool read it there too. Takes the second option of the hub's thread-budget item.

## Context

A process had one CPU thread count: `$LOOM_N_THREADS`, else the physical cores. `Device::open` read it, and
so did `~ScopedCpuThreads` when a recurrent sweep's one-thread scope ended. A host that set
`LOOM_N_THREADS=1` only around one model's load got one thread until that model's first sweep, then every
core. The variable could not be set per model at all, since there is one environment.

A voice assistant runs a VAD, a wake word and a speech recognizer in one process. The first two are graphs
of microseconds. At every core they wait at ggml's barrier for the slowest thread, and a core busy
elsewhere makes that thread slow. Elapsed time as a share of the audio, from the issue (Raspberry Pi 4,
loom-py-rt 1.0.0, one `while True: pass` beside it):

| Model | 1 thread, one core busy | 4 threads, idle | 4 threads, one core busy |
| :--- | ---: | ---: | ---: |
| Silero VAD v6, 256 ms per push | 3.2 % | 3.3 % | 93.9 % |
| Precise `hey_mycroft`, 50 ms frames | 3.8 % | 5.6 % | 412.5 % |

Reproduced on a Ryzen 3 3250U (two physical cores) with the released wheel: Silero, 256 ms per push, 0.8 %
on one thread busy or not, 1.1 % on two idle and 6.7 % on two with one core busy. And the first half:
500 pushes of 32 ms took 0.39 s of CPU in 0.39 s with `LOOM_N_THREADS=1` for the whole process, and 0.68 s of
CPU in 0.49 s with it set only for the load.

## Decision

1. **`Device::open(spec, weight_bytes, n_threads)`.** The argument first, then `$LOOM_N_THREADS`, then the
   physical cores: the order this project uses for anything the machine can answer. 0 means not given; a
   negative count throws. It is resolved once, at open, and kept: `Device::cpu_threads()` reports it.
2. **It is the count of every CPU backend the Device opens**, the CPU itself or the CPU fallback of a GPU
   primary, and of the persistent pool ADR-146 gives one above 8 threads.
3. **`Backends` carries it** (`Backends::cpu_threads`), and `ScopedCpuThreads(backend, n, restore)` puts
   back `restore`. The sweep passes the Device's count. A `restore` of 0, a host's own backend with no
   Device behind it, keeps the old behaviour: the engine's count, read when the scope ends.
4. **`loom_cli --threads N`.** loom-py's `n_threads=` follows with its vendor bump.

## Options not taken

* **Read the backend's count before changing it.** ggml has no getter for it, so this needs a ggml patch
  to report a value the engine already chose.
* **A process-wide table from backend to count.** Global state keyed by a pointer, which has to be erased
  before the backend is freed or a new backend at the same address inherits it. `Backends` is already the
  value every graph, cache and bridge holds.
* **A count declared by the model file.** The right count depends on the machine and on what else runs
  beside it, which only the host knows.
* **The hub item's process-wide budget**, which hands each new Device what earlier ones left. It stays
  open, for hosts that do not split the cores themselves; this gives the ones that do a way to.

## Consequences

* A count set in the environment for one Device's open now lasts that Device's life. A host that changed
  `$LOOM_N_THREADS` after open and relied on a sweep to pick it up no longer gets that, which was the bug.
* Two Devices in one process can run different counts side by side. Together they can still add up to
  more than the cores, which collapses as before; splitting is now the host's to do, per Device.
* `persistent_cpu_threadpool()` describes a Device opened with no count of its own.
* The browser build without pthreads keeps one thread whatever `n_threads` says.
* `test_device_cpu_threads` reads the count from the backend itself, through a custom op that records the
  `nth` ggml hands it: the resolution order, two Devices side by side, a scope's restore with and without a
  count, a real recurrent sweep over the GRU fixture with `$LOOM_N_THREADS` changed after open, and the
  pool's size. Putting back the environment's count fails the scope and sweep checks (5 threads, want 1
  and 3), and sizing the pool from the environment fails the pool check.
