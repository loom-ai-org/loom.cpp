#pragma once

// The Lua a model file brings runs in a sandbox (ADR-147). A GGUF's driver script and its phonemizer script
// come from whoever published the file, so neither may reach the file system, the process, the host's memory
// or the VM's internals. Both Lua states are opened with `open_sandboxed_libs` and load their scripts with
// `load_sandboxed_chunk`.

#include <string>

struct lua_State;

namespace loom::lua_sandbox {

// Opens base (without `dofile`, `loadfile`, `load` and `loadstring`), coroutine, table, string, math and `bit`,
// and, under LuaJIT, `jit`, whose opening is what turns the JIT compiler on. Not `io`, `os`, `package`,
// `debug` or LuaJIT's `ffi`. `require` is replaced by one that returns only those libraries
// (`require("bit")` is how `aten_randn.lua` spells it) and refuses any other name.
void open_sandboxed_libs(lua_State* L);

// Compiles `source` as a Lua TEXT chunk and leaves it on the stack, as `luaL_loadbuffer` does; returns its
// status (0 on success, with the error message on the stack otherwise). Precompiled bytecode, PUC's or
// LuaJIT's, is refused: a crafted bytecode chunk escapes a Lua sandbox, and no exporter writes one.
int load_sandboxed_chunk(lua_State* L, const std::string& source, const char* chunk_name);

} // namespace loom::lua_sandbox
