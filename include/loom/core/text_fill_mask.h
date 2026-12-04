#pragma once

// A masked language model's two doors (ADR-151): the likeliest tokens for each [MASK] in a text, and the
// encoder's rows as embeddings. Both take token ids, encoded by the file's own vocabulary.
//
// What the engine owns is what `text_classify.h` gives as its reason to exist: one reading of the driver's
// flat answer, so two hosts cannot cut it differently. Which tokens are masks is the file's declared
// `tokenizer.ggml.mask_token_id`, never a spelling.

#include "loom/core/gguf_model.h"
#include "loom/core/lua_bridge.h"
#include "loom/core/model_contract.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace loom {
namespace text {

struct MaskCandidate {
    int32_t token = 0;
    // Softmax over the whole vocabulary, so the candidates of one mask sum to less than 1.
    double probability = 0.0;
};

struct MaskFill {
    size_t position = 0; // index into the tokens that were passed in
    std::vector<MaskCandidate> candidates; // best first
};

// The `top_k` likeliest tokens for each [MASK] in `tokens`, in order. Each mask is filled on its own:
// with two masks, the second's candidates do not depend on what was chosen for the first. Throws when
// `tokens` holds no mask, or when the file is not a masked language model.
std::vector<MaskFill> fill_mask(LoomLuaBridge& bridge, const GgufModel& model,
                                const std::vector<int32_t>& tokens, uint32_t top_k = 5);

struct TokenEmbeddings {
    uint32_t n_rows = 0; // one per token, the framing tokens included
    uint32_t dim = 0;
    std::vector<float> values; // row-major, [n_rows, dim]
};

// The encoder's last hidden state, one row per token, for a file that answers `text2embeddings`. Pooling
// the rows into one vector is the caller's: these encoders are not trained for any one pooling.
TokenEmbeddings embed(LoomLuaBridge& bridge, const GgufModel& model, const std::vector<int32_t>& tokens);

} // namespace text
} // namespace loom
