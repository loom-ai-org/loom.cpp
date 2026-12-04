#include "loom/core/grapheme_vocab.h"

#include "loom/core/unicode.h"
#include "loom/loom_errors.h"

namespace loom {

std::unique_ptr<GraphemeVocab> GraphemeVocab::load(const GgufModel& model, const PhonemeVocab& phones) {
    if (!model.has_kv("tokenizer.ggml.grapheme.tokens")) return nullptr;

    std::unique_ptr<GraphemeVocab> vocab(new GraphemeVocab(phones));
    vocab->first_id_ = model.kv_i32("tokenizer.ggml.grapheme.first_id", -1);
    vocab->space_id_ = model.kv_i32("tokenizer.ggml.grapheme.space_id", -1);
    const auto n_phones = static_cast<int32_t>(phones.size());
    if (vocab->first_id_ < n_phones) {
        throw LoadError("tokenizer.ggml.grapheme.first_id " + std::to_string(vocab->first_id_) +
                        " is below the phone table size " + std::to_string(n_phones));
    }
    if (vocab->space_id_ < 0 || vocab->space_id_ >= n_phones) {
        throw LoadError("tokenizer.ggml.grapheme.space_id " + std::to_string(vocab->space_id_) +
                        " is not a phone id");
    }

    const auto tokens = model.kv_arr_str("tokenizer.ggml.grapheme.tokens");
    for (size_t i = 0; i < tokens.size(); ++i) {
        const auto cps = utf8_decode(tokens[i]);
        if (cps.size() != 1) {
            throw LoadError("tokenizer.ggml.grapheme.tokens[" + std::to_string(i) + "] is not one codepoint");
        }
        vocab->ids_.emplace(cps[0], vocab->first_id_ + static_cast<int32_t>(i));
    }
    return vocab;
}

void GraphemeVocab::read_text(const std::string& part, std::vector<int32_t>& out, size_t& dropped) const {
    for (char32_t cp : utf8_decode(nfc_normalize(part))) {
        // The voice was trained with Python's `str.isspace()` as the whitespace test.
        if (is_python_space(cp)) {
            out.push_back(space_id_);
            continue;
        }
        const auto found = ids_.find(cp);
        if (found == ids_.end()) {
            ++dropped;
            continue;
        }
        out.push_back(found->second);
    }
}

void GraphemeVocab::read_span(const std::string& span, std::vector<int32_t>& out, size_t& dropped) const {
    size_t span_dropped = 0;
    const auto ids = phones_.lookup(span, &span_dropped);
    dropped += span_dropped;
    const bool blank = phones_.interleave_blank() && phones_.blank_id() >= 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0 && blank) out.push_back(phones_.blank_id());
        out.push_back(ids[i]);
    }
}

std::vector<int32_t> GraphemeVocab::encode(const std::string& text, size_t* unknown) const {
    std::vector<int32_t> out;
    size_t dropped = 0;
    if (phones_.bos_id() >= 0) out.push_back(phones_.bos_id());

    size_t pos = 0;
    while (pos < text.size()) {
        const size_t open = text.find("[[", pos);
        const size_t close = open == std::string::npos ? std::string::npos : text.find("]]", open + 2);
        if (close == std::string::npos) {
            read_text(text.substr(pos), out, dropped);
            break;
        }
        read_text(text.substr(pos, open - pos), out, dropped);
        read_span(text.substr(open + 2, close - open - 2), out, dropped);
        pos = close + 2;
    }

    if (phones_.eos_id() >= 0) out.push_back(phones_.eos_id());
    if (unknown != nullptr) *unknown = dropped;
    return out;
}

} // namespace loom
