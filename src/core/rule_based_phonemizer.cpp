#include "loom/core/rule_based_phonemizer.h"

#include "loom/core/lua_bridge.h"
#include "loom/core/unicode.h"
#include "loom/loom_errors.h"
#include "lua_sandbox.h"

#include <algorithm>
#include <cmath>

extern "C" {
#include <lauxlib.h>
#include <lua.h>
#include <lualib.h>
}

namespace loom {

namespace {

void push_codepoints(lua_State* L, const std::string& utf8) {
    const std::vector<char32_t> cps = utf8_decode(utf8);
    lua_createtable(L, static_cast<int>(cps.size()), 0);
    for (size_t i = 0; i < cps.size(); ++i) {
        lua_pushnumber(L, static_cast<lua_Number>(cps[i]));
        lua_rawseti(L, -2, static_cast<int>(i + 1));
    }
}

// An array of codepoints at `index` as UTF-8; nil reads as empty, which is how an optional result is absent.
std::string read_codepoints(lua_State* L, int index, const char* what) {
    if (lua_isnil(L, index)) return {};
    if (!lua_istable(L, index)) throw Error(std::string("phonemizer: ") + what + " is not an array of codepoints");
    std::vector<char32_t> cps(lua_objlen(L, index));
    for (size_t i = 0; i < cps.size(); ++i) {
        lua_rawgeti(L, index, static_cast<int>(i + 1));
        const bool is_number = lua_type(L, -1) == LUA_TNUMBER;
        const lua_Number value = is_number ? lua_tonumber(L, -1) : 0;
        lua_pop(L, 1);
        // The range test comes first: a cast of NaN, an infinity or a huge value is undefined.
        if (!is_number || !(value >= 0 && value <= 0x10FFFF) || value != std::floor(value) ||
            (value >= 0xD800 && value <= 0xDFFF)) {
            throw Error(std::string("phonemizer: ") + what + " entry " + std::to_string(i + 1) +
                        " is not a codepoint (an integer from 0 to U+10FFFF, not a surrogate)");
        }
        cps[i] = static_cast<char32_t>(value);
    }
    return utf8_encode(cps);
}

std::string pop_error(lua_State* L) {
    std::string message = lua_tostring(L, -1) ? lua_tostring(L, -1) : "(no message)";
    lua_pop(L, 1);
    return message;
}

// The host functions a script can name in `loom.phonemizer.requires` (ADR-152).
constexpr const char* kHostFunctions[] = {"phonemizer_data", "phonemizer_model"};

// The table at `index` (absolute) as the named inputs of a driver call. False with `error` set for a name
// that is not a string, or a value that is not a number or an array of numbers. Raises no Lua error.
bool read_inputs(lua_State* L, int index, std::unordered_map<std::string, LoomLuaBridge::Value>& inputs,
                 std::string& error) {
    lua_pushnil(L);
    while (lua_next(L, index) != 0) {
        if (lua_type(L, -2) != LUA_TSTRING) {
            error = "an input name is not a string";
        } else if (lua_type(L, -1) == LUA_TNUMBER) {
            inputs[lua_tostring(L, -2)] = static_cast<double>(lua_tonumber(L, -1));
        } else if (lua_istable(L, -1)) {
            std::vector<double> values(lua_objlen(L, -1));
            for (size_t i = 0; i < values.size() && error.empty(); ++i) {
                lua_rawgeti(L, -1, static_cast<int>(i + 1));
                if (lua_type(L, -1) == LUA_TNUMBER) {
                    values[i] = static_cast<double>(lua_tonumber(L, -1));
                } else {
                    error = std::string("input '") + lua_tostring(L, -3) + "' entry " + std::to_string(i + 1) +
                            " is not a number";
                }
                lua_pop(L, 1);
            }
            if (error.empty()) inputs[lua_tostring(L, -2)] = std::move(values);
        } else {
            error = std::string("input '") + lua_tostring(L, -2) + "' is not a number or an array of numbers";
        }
        if (!error.empty()) {
            lua_pop(L, 2);
            return false;
        }
        lua_pop(L, 1);
    }
    return true;
}

} // namespace

std::unique_ptr<RuleBasedPhonemizer> RuleBasedPhonemizer::load(const GgufModel& model) {
    if (!model.has_kv("loom.phonemizer.kind")) return nullptr;
    const std::string kind = model.kv_str("loom.phonemizer.kind");
    if (kind != "lua") throw LoadError("RuleBasedPhonemizer: loom.phonemizer.kind is '" + kind + "', not 'lua'");
    if (model.has_kv("loom.phonemizer.requires")) {
        for (const auto& name : model.kv_arr_str("loom.phonemizer.requires")) {
            if (std::find(std::begin(kHostFunctions), std::end(kHostFunctions), name) == std::end(kHostFunctions)) {
                throw LoadError("RuleBasedPhonemizer: the script requires the host function '" + name +
                                "', which this engine does not have");
            }
        }
    }

    std::unique_ptr<RuleBasedPhonemizer> self(new RuleBasedPhonemizer());
    self->languages_ = model.kv_arr_str("loom.text.languages");
    for (const auto& code : self->languages_) {
        const std::string key = "loom.phonemizer.data." + code;
        self->data_.push_back(model.has_kv(key) ? model.kv_str(key) : std::string());
    }
    if (model.has_kv("loom.phonemizer.ruleset")) self->ruleset_ = model.kv_str("loom.phonemizer.ruleset");

    self->L_ = luaL_newstate();
    if (self->L_ == nullptr) throw LoadError("RuleBasedPhonemizer: luaL_newstate() failed (out of memory)");
    lua_State* L = self->L_;
    lua_sandbox::open_sandboxed_libs(L);
    lua_pushlightuserdata(L, self.get());
    lua_pushcclosure(L, &RuleBasedPhonemizer::l_phonemizer_data, 1);
    lua_setglobal(L, "phonemizer_data");

    if (model.has_kv("loom.phonemizer.models")) self->models_ = model.kv_arr_str("loom.phonemizer.models");
    for (size_t i = 0; i < self->models_.size(); ++i) {
        const auto first = self->models_.begin();
        if (std::find(first, first + i, self->models_[i]) != first + i) {
            throw LoadError("RuleBasedPhonemizer: model '" + self->models_[i] + "' is listed twice");
        }
    }
    lua_pushlightuserdata(L, self.get());
    lua_pushcclosure(L, &RuleBasedPhonemizer::l_phonemizer_model, 1);
    lua_setglobal(L, "phonemizer_model");

    const std::string script = model.kv_str("loom.phonemizer.script");
    if (lua_sandbox::load_sandboxed_chunk(L, script, "=loom.phonemizer.script") != 0 ||
        lua_pcall(L, 0, 0, 0) != 0) {
        throw LoadError("RuleBasedPhonemizer: the script failed to load: " + pop_error(L));
    }
    lua_getglobal(L, "phonemize");
    const bool has_phonemize = lua_isfunction(L, -1);
    lua_pop(L, 1);
    if (!has_phonemize) throw LoadError("RuleBasedPhonemizer: the script defines no global function 'phonemize'");
    return self;
}

RuleBasedPhonemizer::~RuleBasedPhonemizer() {
    if (L_ != nullptr) lua_close(L_);
}

int RuleBasedPhonemizer::l_phonemizer_data(lua_State* L) {
    const auto* self = static_cast<const RuleBasedPhonemizer*>(lua_touserdata(L, lua_upvalueindex(1)));
    const lua_Number index = luaL_checknumber(L, 1);
    const bool valid = index >= 0 && index < static_cast<lua_Number>(self->data_.size()) &&
                       index == std::floor(index);
    const std::string* data = valid ? &self->data_[static_cast<size_t>(index)] : nullptr;
    if (data == nullptr || data->empty()) {
        lua_pushnil(L);
    } else {
        lua_pushlstring(L, data->data(), data->size());
    }
    return 1;
}

void RuleBasedPhonemizer::bind_models(LoomLuaBridge& bridge) {
    for (const auto& name : models_) {
        if (!bridge.has_function(name)) {
            throw LoadError("RuleBasedPhonemizer: model '" + name +
                            "' of loom.phonemizer.models is not a function of the driver script");
        }
    }
    const std::lock_guard<std::mutex> lock(mutex_);
    bridge_ = &bridge;
}

int RuleBasedPhonemizer::l_phonemizer_model(lua_State* L) {
    const auto* self = static_cast<const RuleBasedPhonemizer*>(lua_touserdata(L, lua_upvalueindex(1)));
    luaL_checkstring(L, 1);
    luaL_checktype(L, 2, LUA_TTABLE);
    // lua_error runs no destructor, so every C++ object of the call is in this block.
    bool failed = false;
    {
        const std::string name = lua_tostring(L, 1);
        std::string error;
        std::unordered_map<std::string, LoomLuaBridge::Value> inputs;
        LoomLuaBridge::Value result;
        if (std::find(self->models_.begin(), self->models_.end(), name) == self->models_.end()) {
            error = "'" + name + "' is not in loom.phonemizer.models";
        } else if (self->bridge_ == nullptr) {
            error = "the host gave '" + name + "' no driver to run on";
        } else if (read_inputs(L, 2, inputs, error)) {
            try {
                result = self->bridge_->call(name, inputs);
            } catch (const std::exception& e) {
                error = e.what();
            }
        }
        if (!error.empty()) {
            error = "phonemizer_model: " + error;
            lua_pushlstring(L, error.data(), error.size());
            failed = true;
        } else if (const double* number = std::get_if<double>(&result)) {
            lua_pushnumber(L, *number);
        } else {
            const auto& values = std::get<std::vector<double>>(result);
            lua_createtable(L, static_cast<int>(values.size()), 0);
            for (size_t i = 0; i < values.size(); ++i) {
                lua_pushnumber(L, values[i]);
                lua_rawseti(L, -2, static_cast<int>(i + 1));
            }
        }
    }
    if (failed) return lua_error(L);
    return 1;
}

void RuleBasedPhonemizer::check_lang(int lang) const {
    if (lang < 0 || lang >= static_cast<int>(languages_.size())) {
        throw Error("RuleBasedPhonemizer: language index " + std::to_string(lang) + " is outside the " +
                    std::to_string(languages_.size()) + " languages of loom.text.languages");
    }
}

RuleBasedPhonemizer::Result RuleBasedPhonemizer::phonemize(const std::string& text, int lang) {
    check_lang(lang);
    const std::lock_guard<std::mutex> lock(mutex_);
    lua_State* L = L_;
    lua_getglobal(L, "phonemize");
    push_codepoints(L, text);
    lua_pushnumber(L, lang);
    if (lua_pcall(L, 2, 2, 0) != 0) throw Error("RuleBasedPhonemizer: phonemize: " + pop_error(L));
    Result result;
    try {
        result.ipa = read_codepoints(L, -2, "phonemize's first result");
        result.dropped = read_codepoints(L, -1, "phonemize's second result");
    } catch (...) {
        lua_pop(L, 2);
        throw;
    }
    lua_pop(L, 2);
    return result;
}

void RuleBasedPhonemizer::set_lexicon(int lang, const std::vector<std::pair<std::string, std::string>>& entries) {
    check_lang(lang);
    const std::lock_guard<std::mutex> lock(mutex_);
    lua_State* L = L_;
    lua_getglobal(L, "set_lexicon");
    if (!lua_isfunction(L, -1)) {
        lua_pop(L, 1);
        throw Error("RuleBasedPhonemizer: the script defines no 'set_lexicon'");
    }
    lua_pushnumber(L, lang);
    lua_createtable(L, static_cast<int>(entries.size()), 0);
    for (size_t i = 0; i < entries.size(); ++i) {
        lua_createtable(L, 2, 0);
        push_codepoints(L, entries[i].first);
        lua_rawseti(L, -2, 1);
        push_codepoints(L, entries[i].second);
        lua_rawseti(L, -2, 2);
        lua_rawseti(L, -2, static_cast<int>(i + 1));
    }
    if (lua_pcall(L, 2, 0, 0) != 0) throw Error("RuleBasedPhonemizer: set_lexicon: " + pop_error(L));
}

} // namespace loom
