// Tests the model call of a rule-based phonemizer (src/core/rule_based_phonemizer.cpp, ADR-152) against the
// toy driver of tests/fixtures/make_phonemizer_model_gguf.py: the values that go to a driver function and
// come back, the calls the engine refuses, and the three files that load or the bind must refuse.

#include "test_util.h"

#include "loom/loom.h"

#include "cpu_backend.h"

int main() {
    const auto backend = loom_test::cpu_backend();
    auto path = [](const char* name) { return std::string(LOOM_TEST_FIXTURE_DIR) + "/" + name; };

    auto model = loom::GgufModel::load(path("phonemizer_model_test.gguf"), backend);
    auto tok = loom::Tokenizer::load(*model);
    LOOM_CHECK(tok != nullptr && tok->has_phonemizer());

    // The message of the error that `phonemize` throws, or empty when it does not throw.
    auto refusal = [](loom::Tokenizer& t, const char* text) -> std::string {
        try {
            t.phonemize(text);
        } catch (const loom::Error& e) {
            return e.what();
        }
        return {};
    };
    auto says = [](const std::string& message, const char* part) { return message.find(part) != std::string::npos; };

    // Before a host binds a driver, a model call is an error, not a wrong answer.
    LOOM_CHECK(says(refusal(*tok, "ab"), "the host gave 'tag' no driver to run on"));

    loom::Session session(*model, backend);
    tok->bind_models(session.bridge());

    // `tag` gets ids = {97, 98} and scale = 2 and returns {194, 97.5, 196, 98.5}; `count` returns 2.
    // "!" would mean a wrong length, a wrong count or a second value that is not id + 0.5.
    LOOM_CHECK(tok->phonemize("ab").ipa == "ÂÄ");
    LOOM_CHECK(tok->encode(tok->phonemize("ba").ipa) == std::vector<int32_t>({1, 4, 3, 2}));

    // A function the list does not name, a model that fails, and three inputs the bridge cannot carry.
    // Each check reads the message, because a wrong call can also fail later for another reason.
    LOOM_CHECK(says(refusal(*tok, "1a"), "'infer' is not in loom.phonemizer.models"));
    LOOM_CHECK(says(refusal(*tok, "2a"), "the model failed"));
    LOOM_CHECK(says(refusal(*tok, "3a"), "input 'ids' is not a number or an array of numbers"));
    LOOM_CHECK(says(refusal(*tok, "4a"), "an input name is not a string"));
    LOOM_CHECK(says(refusal(*tok, "5a"), "input 'ids' entry 2 is not a number"));
    LOOM_CHECK(tok->phonemize("ab").ipa == "ÂÄ");  // the state is still usable after a refusal

    // A host with no weights reads the list and gets the same error from a call.
    auto meta = loom::RuleBasedPhonemizer::load(*loom::GgufModel::load_metadata(path("phonemizer_model_test.gguf")));
    LOOM_CHECK(meta->models() == std::vector<std::string>({"tag", "count", "fail"}));
    LOOM_CHECK_THROWS(meta->phonemize("ab", 0), loom::Error);
    LOOM_CHECK_THROWS(meta->phonemize("1a", 0), loom::Error);

    auto load = [&](const char* name) {
        return loom::RuleBasedPhonemizer::load(*loom::GgufModel::load_metadata(path(name)));
    };
    LOOM_CHECK_THROWS(load("phonemizer_model_requires.gguf"), loom::LoadError);
    LOOM_CHECK_THROWS(load("phonemizer_model_twice.gguf"), loom::LoadError);
    auto absent = load("phonemizer_model_absent.gguf");
    LOOM_CHECK_THROWS(absent->bind_models(session.bridge()), loom::LoadError);

    LOOM_TEST_REPORT_AND_RETURN();
}
