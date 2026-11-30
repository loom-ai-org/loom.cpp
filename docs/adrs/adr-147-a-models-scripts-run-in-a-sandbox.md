---
type: adr
status: accepted
date: 2026-11-30
domain: engine-core
tags: [security, lua, luajit, sandbox, driver, phonemizer]
supersedes: []
---

# ADR-147: A Model's Scripts Run in a Sandbox

Serves [Epic-01](../epics/epic-01-inference-engine-core.md). Sits beside
[ADR-148](adr-148-a-model-file-is-checked-against-its-signature-before-it-is-parsed.md): that one says who
published a file, this one limits what the file can do.

## Context

A loom GGUF carries code: its driver (`model.driver_script`) and, for a phoneme voice, its phonemizer
(`loom.phonemizer.script`, ADR-145). Whoever publishes a file writes that code, and anyone can publish one on
the Hub.

The driver's Lua state was opened with `luaL_openlibs`, the full standard library, and the LuaJIT build kept
its FFI. A probe GGUF (2026-11-30) showed what a driver could do from loom-py: `io.open` wrote a file, and
`os.execute`, `require("ffi")`, `debug` and `load` were all reachable. Through `os.execute` or the FFI, a
model file could run any command and call any C function with the user's rights, just by being loaded.
`luaL_loadstring` also accepted precompiled bytecode, which can escape any Lua sandbox.

The phonemizer's state (ADR-145) already left out `io`, `os`, `package` and `debug`, but kept `load` and
`loadstring`, and through them bytecode.

What the zoo needs from the standard library was measured, not assumed: every driver and phonemizer script in
307 GGUFs on disk (the published `hf-models` tree, the v5 fixtures, the Hugging Face cache; 109 distinct
scripts) and every Lua template in loom-exporter, searched for `io.`, `os.`, `require`, `ffi`, `debug.`,
`load`, `loadstring`, `dofile`, `loadfile`, `package.`, `jit.`, `setfenv`/`getfenv`, `string.dump`,
`collectgarbage` and `print`. The only use is `local bit = require("bit")`, in loom-exporter's
`aten_randn.lua`: 7 published files (AuroraTTS and others that draw torch's noise).

## Options

* **Keep the full library and rely on signatures (ADR-148).** A signature says who published a file, not
  that the file is harmless. Unsigned and third-party files exist, and a stolen key signs anything. Rejected
  as the only defence.
* **Run the driver in another process.** It would contain native bugs too, but every `loom.*` call crosses
  into the graph builder, thousands of times per synthesis. Rejected for its cost on the boards this engine
  targets.
* **Restrict the Lua states.** Chosen.

## Decision

1. **One sandbox for both states** (`src/core/lua_sandbox.cpp`), opened in place of `luaL_openlibs`:
   * base, coroutine, table, string, math and `bit`;
   * under LuaJIT also `jit`, because opening it is what switches the trace compiler on
     (`luaopen_jit` calls `jit_init`). Without it every driver would run interpreted;
   * no `io`, `os`, `package` or `debug`;
   * the base library without `dofile`, `loadfile`, `load` and `loadstring`;
   * a `require` that returns only those libraries (`bit`, `coroutine`, `math`, `string`, `table`), which keeps
     `aten_randn.lua` working, and refuses any other name with a message that lists them.
2. **Text only.** `load_sandboxed_chunk` refuses a chunk whose first byte is ESC, the mark of bytecode in both
   VMs (`"\033Lua"`, `"\033LJ"`). It is one check for both, since PUC 5.1's `luaL_loadbuffer` has no mode
   argument.
3. **LuaJIT without its FFI.** It is built with `-DLUAJIT_DISABLE_FFI`, through the Makefile's `XCFLAGS` and the
   MSVC build's definitions. The library list leaves `ffi` out already; this takes the code out of the binary
   as well, so a future change to the list cannot bring it back.

## Measured

| Check | Result |
| :--- | :--- |
| `test_lua_sandbox` (ci) | 19 checks: 12 capabilities closed, `bit`, `string`, `table`, `math` and `coroutine` work, the `require` message, the JIT on (LuaJIT), and both VMs' bytecode refused |
| Sabotage: `main`'s `lua_bridge.cpp` (full library, bytecode allowed) | 14 of 19 checks fail |
| `libluajit.a` after the rebuild | `luaopen_ffi` absent |
| Speed, the same `libloom_engine.so` built with LuaJIT's FFI and without, interleaved ABBA, dev box | AuroraTTS 100K, 12.8 s of audio (noise drawn in Lua with `bit`): mean 534 ms with FFI, 535 ms without, 16 runs each, ranges overlapping, output byte-identical. Qwen3-0.6B, 32 tokens: 6.417 s and 6.398 s, 6 runs each. The FFI is only reached by a script that calls it, and the JIT stays on |
| AuroraTTS 100K F32 (`require("bit")`), seed 0, `loom_cli` on this branch against loom-py on `main` | 25,856 samples each, at most 1 LSB apart in the 16-bit WAV (the two writers round differently) |
| `ctest -L ci` | 166/166 |
| `ctest -L gate`, v5 fixtures | stopped for memory after 2 of 124 tests, both passed: CosyVoice3's real driver end to end (927 s) |

## Consequences

* **Positive:** loading a model no longer gives its publisher a shell. A driver reaches the graph builder
  (`loom.*`) and pure Lua, and nothing else.
* **Positive:** the same sandbox covers the phonemizer state, which closes its `load`/`loadstring` gap.
* **Negative:** a driver that needs another library has to wait for a change here. The list is in one place,
  and the refusal names it.
* **Limits:**
  * A script can still loop forever or allocate without bound, which would hang or exhaust its host.
    An instruction-count hook is a separate item.
  * The sandbox does not protect against bugs in the engine's own C++ that a crafted file could trigger,
    including ggml's GGUF parser. ADR-148 checks a file's signature before it is parsed, which narrows what
    reaches the parser.
