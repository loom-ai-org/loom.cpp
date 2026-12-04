// Tests the grapheme reading of a phoneme voice (loom::GraphemeVocab, ADR-150) against token ids that
// the phoonnx PhoneVITS tokenizer produced for two real voice configs (tests/fixtures/
// phonevits_parity.json, written into the fixtures by make_grapheme_vocab_gguf.py).
//
// The reference ids come from the tokenizer called on each text as written, with no text preparation,
// so the engine gets the same text. Number expansion and casing are the caller's (ADR-150) and are not
// in these rows.

#include "test_util.h"

#include "loom/loom.h"

#include "cpu_backend.h"

#include <set>
#include <sstream>

namespace {

using Ids = std::vector<int32_t>;

Ids parse_ids(const std::string& csv) {
    Ids ids;
    std::stringstream in(csv);
    for (std::string item; std::getline(in, item, ',');) ids.push_back(std::stoi(item));
    return ids;
}

std::string show(const Ids& ids) {
    std::string out = "[";
    for (size_t i = 0; i < ids.size(); ++i) out += (i ? ", " : "") + std::to_string(ids[i]);
    return out + "]";
}

// The ADR's declared differences ("Measured"), by exact text (NFC and NFD spellings differ): phoonnx reads
// an unknown uppercase letter in a span as its lowercase, and splits an unknown precomposed character in a
// span with NFD when every part is a phone. The engine skips an unknown symbol in a span.
struct Declared {
    const char* text;
    Ids engine;
    size_t unknown;
    const char* reason;
};
const std::vector<Declared> kDeclared = {
    {"[[BOM]]", {1, 2}, 3, "uppercase fallback in a span: B, O, M are not phones"},
    {"[[b\u00E3o]]", {1, 11, 0, 21, 2}, 1, "NFD split in a span: precomposed a-tilde is not a phone"},
    {"[[BA\u0303O]]", {1, 29, 2}, 3, "uppercase fallback in a span: B, A, O are not phones"},
    // phoonnx gives [1, 11, 0, 21, 2], which drops the vowel: a known phoonnx defect, and the row may change.
    {"[[B\u00C3O]]", {1, 2}, 3, "uppercase fallback in a span, and a known phoonnx defect in the reference"},
};

// The `default` config's ids, by name.
constexpr int32_t kBlank = 0, kBos = 1, kEos = 2, kSpace = 3;
constexpr int32_t kPhA = 10, kPhB = 11;
constexpr int32_t kA = 41, kB = 42, kEAcute = 59;

} // namespace

int main() {
    ggml_backend_ptr backend(loom_test::cpu_backend());
    LOOM_CHECK(backend != nullptr);
    auto load = [&backend](const char* name) {
        return loom::GgufModel::load(std::string(LOOM_TEST_FIXTURE_DIR) + "/" + name, backend.get());
    };

    // Parity: every reference row of both configs.
    for (const char* file : {"phonevits_default.gguf", "phonevits_lower.gguf", "phonevits_nfd_default.gguf",
                             "phonevits_nfd_lower.gguf"}) {
        auto model = load(file);
        LOOM_CHECK(model != nullptr);
        const auto tok = loom::Tokenizer::load(*model);
        LOOM_CHECK(tok && tok->has_graphemes());
        const auto texts = model->kv_arr_str("test.parity.texts");
        const auto expected = model->kv_arr_str("test.parity.ids");
        LOOM_CHECK(!texts.empty() && expected.size() == texts.size());
        size_t identical = 0, declared = 0;
        for (size_t i = 0; i < texts.size(); ++i) {
            size_t unknown = 0;
            const Ids got = tok->encode_graphemes(texts[i], &unknown);
            const Ids want = parse_ids(expected[i]);
            const Declared* diff = nullptr;
            for (const auto& d : kDeclared) {
                if (texts[i] == d.text) diff = &d;
            }
            if (diff != nullptr) {
                ++declared;
                LOOM_CHECK(got != want);
                LOOM_CHECK(got == diff->engine && unknown == diff->unknown);
                std::printf("%s: declared difference \"%s\" (%s): phoonnx %s, engine %s\n", file,
                            texts[i].c_str(), diff->reason, show(want).c_str(), show(got).c_str());
                continue;
            }
            if (got == want) {
                ++identical;
            } else {
                std::fprintf(stderr, "%s: \"%s\" got %s, phoonnx %s\n", file, texts[i].c_str(),
                             show(got).c_str(), show(want).c_str());
            }
            LOOM_CHECK(got == want);
        }
        std::printf("%s: %zu rows, %zu identical, %zu declared differences\n", file, texts.size(), identical,
                    declared);
        LOOM_CHECK(identical + declared == texts.size());
    }

    auto model = load("phonevits_default.gguf");
    const auto tok = loom::Tokenizer::load(*model);
    auto enc = [&tok](const std::string& text, size_t expect_unknown) {
        size_t unknown = 99;
        const Ids ids = tok->encode_graphemes(text, &unknown);
        LOOM_CHECK(unknown == expect_unknown);
        return ids;
    };

    // `encode` on the same file still reads phones.
    LOOM_CHECK(tok->encode("ab") == Ids({kBos, kPhA, kBlank, kPhB, kBlank, kEos}));

    // An unclosed `[[` is text: its two `[` are not graphemes.
    LOOM_CHECK(enc("a [[b", 2) == Ids({kBos, kA, kSpace, kB, kEos}));
    // A `]]` with no `[[` before it is text too.
    LOOM_CHECK(enc("a]]b", 2) == Ids({kBos, kA, kB, kEos}));
    // An empty span gives nothing, and nothing goes around it.
    LOOM_CHECK(enc("a[[]]b", 0) == Ids({kBos, kA, kB, kEos}));
    // A span with no known symbol gives nothing, and each symbol counts.
    LOOM_CHECK(enc("a[[§ž]]b", 2) == Ids({kBos, kA, kB, kEos}));
    // Adjacent spans: a blank only between two symbols of one span.
    LOOM_CHECK(enc("[[ab]][[b]]", 0) == Ids({kBos, kPhA, kBlank, kPhB, kPhB, kEos}));
    LOOM_CHECK(enc("[[ab]] [[b]]", 0) == Ids({kBos, kPhA, kBlank, kPhB, kSpace, kPhB, kEos}));
    // No blank on either side of a grapheme between two spans.
    LOOM_CHECK(enc("[[a]]b[[b]]", 0) == Ids({kBos, kPhA, kB, kPhB, kEos}));
    // A span is not normalized: NFD `e` + U+0301 reads `e`, then skips the lone accent.
    LOOM_CHECK(enc("[[e\xCC\x81]]", 1) == Ids({kBos, 14, kEos}));

    // Every whitespace codepoint of the ADR's list gives `space_id`.
    std::vector<char32_t> spaces;
    for (char32_t cp = 0x09; cp <= 0x0D; ++cp) spaces.push_back(cp);
    for (char32_t cp = 0x1C; cp <= 0x20; ++cp) spaces.push_back(cp);
    for (char32_t cp : {0x85, 0xA0, 0x1680}) spaces.push_back(cp);
    for (char32_t cp = 0x2000; cp <= 0x200A; ++cp) spaces.push_back(cp);
    for (char32_t cp : {0x2028, 0x2029, 0x202F, 0x205F, 0x3000}) spaces.push_back(cp);
    LOOM_CHECK(spaces.size() == 29);
    for (char32_t cp : spaces) {
        const Ids ids = enc("a" + loom::utf8_encode({cp}) + "b", 0);
        if (ids != Ids({kBos, kA, kSpace, kB, kEos})) {
            std::fprintf(stderr, "U+%04X is not read as whitespace\n", static_cast<unsigned>(cp));
        }
        LOOM_CHECK(ids == Ids({kBos, kA, kSpace, kB, kEos}));
    }
    // U+200B (zero width space) is not whitespace to `str.isspace()`: it is an unknown character.
    LOOM_CHECK(enc("a\xE2\x80\x8B" "b", 1) == Ids({kBos, kA, kB, kEos}));

    // NFD outside a span composes to the table's precomposed entry.
    LOOM_CHECK(enc("e\xCC\x81", 0) == Ids({kBos, kEAcute, kEos}));
    // Unknown characters are skipped and counted, one per codepoint whatever its byte length.
    LOOM_CHECK(enc("az漢b", 2) == Ids({kBos, kA, kB, kEos}));
    // Case is not changed: `B` is a grapheme of its own, `D` is in no table.
    LOOM_CHECK(enc("BD", 1) == Ids({kBos, 36, kEos}));

    // `loom.text.default_input`, and its absence.
    LOOM_CHECK(loom::ModelContract::read(*model).default_input == "graphemes");
    LOOM_CHECK(loom::ModelContract::read(*load("phonevits_lower.gguf")).default_input == "phonemes");

    // A file with no grapheme table: the call throws, and `encode` is unchanged.
    {
        auto phones_only = load("phoneme_vocab_test.gguf");
        const auto t = loom::Tokenizer::load(*phones_only);
        LOOM_CHECK(t && !t->has_graphemes());
        LOOM_CHECK_THROWS(t->encode_graphemes("a"), loom::Error);
    }

    // Refused at load: a grapheme id inside the phone range, and a space id that is not a phone id.
    LOOM_CHECK_THROWS(loom::Tokenizer::load(*load("phonevits_low_first_id.gguf")), loom::LoadError);
    LOOM_CHECK_THROWS(loom::Tokenizer::load(*load("phonevits_bad_space_id.gguf")), loom::LoadError);

    LOOM_TEST_REPORT_AND_RETURN();
}
