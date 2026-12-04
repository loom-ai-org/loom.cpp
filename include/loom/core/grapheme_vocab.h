#pragma once

// The written-character table of a phoneme voice trained on graphemes too (phoonnx PhoneVITS, ADR-150).
//
// The phone table (`tokenizer.ggml.tokens`) keeps the phones only, so phone input reads as before. The
// graphemes sit in a second table whose ids follow the phone ids in the same embedding. Written text
// reads one id per codepoint; a `[[...]]` span in it is phones, read through the phone table.

#include "loom/core/gguf_model.h"
#include "loom/core/phoneme_vocab.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace loom {

class GraphemeVocab {
public:
    // Null when the file has no `tokenizer.ggml.grapheme.tokens`. Throws LoadError when `first_id` is
    // below the phone table size or `space_id` is not a phone id. `phones` must outlive the result.
    static std::unique_ptr<GraphemeVocab> load(const GgufModel& model, const PhonemeVocab& phones);

    // Written text to model-ready ids (ADR-150, "The grapheme reading"). `unknown` counts the skipped
    // codepoints outside spans and the skipped symbols inside them.
    std::vector<int32_t> encode(const std::string& text, size_t* unknown = nullptr) const;

    size_t size() const { return ids_.size(); }
    int32_t first_id() const { return first_id_; }
    int32_t space_id() const { return space_id_; }

private:
    explicit GraphemeVocab(const PhonemeVocab& phones) : phones_(phones) {}

    void read_text(const std::string& part, std::vector<int32_t>& out, size_t& dropped) const;
    void read_span(const std::string& span, std::vector<int32_t>& out, size_t& dropped) const;

    const PhonemeVocab& phones_;
    std::unordered_map<char32_t, int32_t> ids_;
    int32_t first_id_ = 0;
    int32_t space_id_ = 0;
};

} // namespace loom
