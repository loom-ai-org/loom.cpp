#include "lua_sandbox.h"

extern "C" {
#include <lauxlib.h>
#include <lua.h>
#include <lualib.h>
}

// LuaBitOp's opener under PUC Lua (cmake/LuaPuc.cmake, ADR-139); LuaJIT's own `bit` library under LuaJIT.
// Both register the global `bit`.
extern "C" int luaopen_bit(lua_State* L);

namespace loom::lua_sandbox {

namespace {

// The libraries `require` may hand out: exactly those opened below. A name outside this list is an error,
// so a script learns at once that it asked for something a model file may not have.
constexpr const char* kRequirable[] = {"bit", "coroutine", "math", "string", "table"};

int l_require(lua_State* L) {
    const char* name = luaL_checkstring(L, 1);
    for (const char* allowed : kRequirable) {
        if (std::string(name) == allowed) {
            lua_getglobal(L, name);
            return 1;
        }
    }
    return luaL_error(L, "module '%s' is not available to a model's script (ADR-147): only bit, coroutine, "
                         "math, string and table are",
                      name);
}

} // namespace

void open_sandboxed_libs(lua_State* L) {
    const struct {
        const char* name;
        lua_CFunction open;
    } libs[] = {
        {"", luaopen_base},
        {LUA_TABLIBNAME, luaopen_table},
        {LUA_STRLIBNAME, luaopen_string},
        {LUA_MATHLIBNAME, luaopen_math},
        {"bit", luaopen_bit},
#ifndef LOOM_LUA_PUC
        // Not for the script's sake: LuaJIT's `luaopen_jit` is where the trace compiler is switched on
        // (`jit_init`). A state without it interprets every driver. Its global `jit` only reaches
        // on/off/flush/status; `jit.util` and `jit.profile` need the `require` this sandbox does not give.
        {LUA_JITLIBNAME, luaopen_jit},
#endif
    };
    for (const auto& lib : libs) {
        lua_pushcfunction(L, lib.open);
        lua_pushstring(L, lib.name);
        lua_call(L, 1, 0);
    }
    // The base library's loaders: two read files, and two compile strings, which would take bytecode.
    for (const char* name : {"dofile", "loadfile", "load", "loadstring"}) {
        lua_pushnil(L);
        lua_setglobal(L, name);
    }
    lua_pushcfunction(L, &l_require);
    lua_setglobal(L, "require");
}

int load_sandboxed_chunk(lua_State* L, const std::string& source, const char* chunk_name) {
    // Both VMs mark a binary chunk with ESC as its first byte (LUA_SIGNATURE "\033Lua", LuaJIT "\033LJ") and
    // decide text or binary on that byte alone, so this one check covers both. PUC 5.1 has no `mode`
    // argument to ask for text only.
    if (!source.empty() && source[0] == '\033') {
        lua_pushfstring(L, "%s: precompiled bytecode is refused; a model's script must be Lua source (ADR-147)",
                        chunk_name);
        return LUA_ERRSYNTAX;
    }
    return luaL_loadbuffer(L, source.data(), source.size(), chunk_name);
}

} // namespace loom::lua_sandbox
