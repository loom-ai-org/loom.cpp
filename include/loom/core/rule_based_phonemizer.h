#pragma once

// A rule-based phonemizer that a file carries as a script plus data (ADR-145). The engine runs the script
// in a Lua state of its own, opened without `io`, `os` or file loaders, through a fixed contract:
//
//   phonemize(codepoints, lang) -> ipa_codepoints[, dropped_codepoints]
//   set_lexicon(lang, {{word_codepoints, ipa_codepoints}, ...})          (optional)
//
// and one host function the script calls for its data: phonemizer_data(lang) -> string | nil, the value
// of `loom.phonemizer.data.<code>` for the language at 0-based index `lang` in `loom.text.languages`.
// IPA to ids is not done here: that is the voice's `PhonemeVocab`. Hosts reach it through `loom::Tokenizer`,
// which maps a language code to the index. `phonemize` and `set_lexicon` lock one mutex, because the
// Lua state is shared: calls from several threads run one at a time.
//
// A second host function runs a model of the same file (ADR-152): phonemizer_model(name, inputs) -> a number
// or an array of numbers. `name` is an entry of `loom.phonemizer.models` and a global function that the
// file's driver script defines. `inputs` is a table of named values, each a number or an array of numbers. The call
// runs on the bridge that `bind_models` gives. `loom.phonemizer.requires` lists the host functions the script
// needs, and load refuses a file that names one this engine does not have.

#include "loom/core/gguf_model.h"

#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

struct lua_State;

namespace loom {

class LoomLuaBridge;

class RuleBasedPhonemizer {
public:
    struct Result {
        std::string ipa;
        // What the script could not read, in text order with repeats, for the caller to warn about.
        std::string dropped;
    };

    // Null when the file declares no phonemizer (`loom.phonemizer.kind` absent). Throws LoadError for a
    // kind other than "lua", for a script that fails to load or does not define `phonemize`, for a required
    // host function this engine does not have, and for a model listed twice.
    static std::unique_ptr<RuleBasedPhonemizer> load(const GgufModel& model);
    ~RuleBasedPhonemizer();
    RuleBasedPhonemizer(const RuleBasedPhonemizer&) = delete;
    RuleBasedPhonemizer& operator=(const RuleBasedPhonemizer&) = delete;

    // UTF-8 in and out. Throws Error for a `lang` outside `languages()`, an error in the script, or a
    // result entry that is not an integer codepoint (0 to U+10FFFF, no surrogate).
    Result phonemize(const std::string& text, int lang);

    // A run-time overlay of word -> IPA entries for one language. Throws Error when the script does not
    // define `set_lexicon`. The ruleset does not cover an overlay: a caller records it itself.
    void set_lexicon(int lang, const std::vector<std::pair<std::string, std::string>>& entries);

    const std::vector<std::string>& languages() const { return languages_; }
    const std::string& ruleset() const { return ruleset_; }

    // The models the script can call, the entries of `loom.phonemizer.models`. Empty for most files.
    const std::vector<std::string>& models() const { return models_; }
    // The bridge that runs them. Throws LoadError when a model is not a function of the bridge's driver
    // script. `bridge` is not owned and must outlive this object. Until a host binds one, a call of
    // phonemizer_model is an error in the script.
    void bind_models(LoomLuaBridge& bridge);

private:
    RuleBasedPhonemizer() = default;
    static int l_phonemizer_data(lua_State* L);
    static int l_phonemizer_model(lua_State* L);
    void check_lang(int lang) const;

    std::mutex mutex_;
    lua_State* L_ = nullptr;
    std::vector<std::string> languages_;
    std::vector<std::string> data_;  // by language index; empty when the file has no key for it
    std::string ruleset_;
    std::vector<std::string> models_;
    LoomLuaBridge* bridge_ = nullptr;
};

} // namespace loom
