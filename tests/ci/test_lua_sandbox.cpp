// A model's driver script runs in a sandbox (ADR-147): what the Lua a GGUF carries can and cannot reach.
//
// Each probe is a driver function returning 1 when the thing it looks for is reachable. Before ADR-147 the
// driver's state was opened with `luaL_openlibs`, and every probe in `kMustBeClosed` returned 1: a published
// file could write files, run commands and, through LuaJIT's FFI, call any C function.

#include "test_util.h"

#include "loom/loom.h"

#include "cpu_backend.h"

#include <string>
#include <utility>
#include <vector>

namespace {

const char* kScript = R"LUA(
    local function flag(b) return {b and 1 or 0} end

    function has_io() return flag(io ~= nil) end
    function has_os() return flag(os ~= nil) end
    function has_package() return flag(package ~= nil) end
    function has_debug() return flag(debug ~= nil) end
    function has_dofile() return flag(dofile ~= nil) end
    function has_loadfile() return flag(loadfile ~= nil) end
    function has_load() return flag(load ~= nil) end
    function has_loadstring() return flag(loadstring ~= nil) end
    function requires_ffi() return flag((pcall(require, "ffi"))) end
    function requires_io() return flag((pcall(require, "io"))) end
    function requires_os() return flag((pcall(require, "os"))) end
    function requires_jit_util() return flag((pcall(require, "jit.util"))) end

    -- What a driver does need, and has.
    function requires_bit() local bit = require("bit"); return flag(bit ~= nil and bit.band(6, 3) == 2) end
    function has_libs()
        return flag(string.format("%d", 7) == "7" and table.concat({"a", "b"}) == "ab" and math.floor(1.5) == 1
                    and coroutine.wrap(function() coroutine.yield(4) end)() == 4 and select("#", 1, 2) == 2)
    end
    -- Under LuaJIT, the trace compiler is on (opening `jit` is what turns it on); PUC has no `jit`.
    function jit_on() return {jit == nil and -1 or (jit.status() and 1 or 0)} end

    -- The refusal says what is allowed.
    function require_message()
        local ok, err = pcall(require, "io")
        return flag(not ok and string.find(err, "only bit, coroutine, math, string and table", 1, true) ~= nil)
    end
)LUA";

double call1(loom::LoomLuaBridge& bridge, const std::string& fn) {
    const loom::LoomLuaBridge::Value v = bridge.call(fn, {});
    return std::get<std::vector<double>>(v).at(0);
}

}  // namespace

int main() {
    ggml_backend_ptr backend(loom_test::test_backend());
    LOOM_CHECK(backend != nullptr);

    loom::LoomLuaBridge bridge(backend.get());
    bridge.load_script(kScript);

    const char* kMustBeClosed[] = {"has_io",       "has_os",       "has_package",  "has_debug",
                                   "has_dofile",   "has_loadfile", "has_load",     "has_loadstring",
                                   "requires_ffi", "requires_io",  "requires_os",  "requires_jit_util"};
    for (const char* fn : kMustBeClosed) {
        const double got = call1(bridge, fn);
        if (got != 0.0) std::fprintf(stderr, "sandbox open: %s returned %g\n", fn, got);
        LOOM_CHECK(got == 0.0);
    }
    for (const char* fn : {"requires_bit", "has_libs", "require_message"}) {
        const double got = call1(bridge, fn);
        if (got != 1.0) std::fprintf(stderr, "missing: %s returned %g\n", fn, got);
        LOOM_CHECK(got == 1.0);
    }
#ifdef LOOM_LUA_PUC
    LOOM_CHECK(call1(bridge, "jit_on") == -1.0);
#else
    LOOM_CHECK(call1(bridge, "jit_on") == 1.0);
#endif

    // Precompiled bytecode is refused, both VMs' (ESC first), and the message says why.
    {
        loom::LoomLuaBridge other(backend.get());
        bool threw = false;
        try {
            other.load_script(std::string("\033Lua\x51") + std::string(32, '\0'));
        } catch (const loom::Error& e) {
            threw = std::string(e.what()).find("precompiled bytecode is refused") != std::string::npos;
        }
        LOOM_CHECK(threw);
        threw = false;
        try {
            other.load_script(std::string("\033LJ\x02") + std::string(32, '\0'));
        } catch (const loom::Error& e) {
            threw = std::string(e.what()).find("precompiled bytecode is refused") != std::string::npos;
        }
        LOOM_CHECK(threw);
    }

    LOOM_TEST_REPORT_AND_RETURN();
}
