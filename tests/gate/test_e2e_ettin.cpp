// Ettin (ModernBERT), both halves of the suite against transformers on the real 17M checkpoints (ADR-151).
//
// **Every prompt is 200 tokens, because the local window is 64.** Below the window a banded mask and a full
// one are the same mask, so a file that lost its windows passes any short prompt: ettin-decoder-17m exported
// without them matched transformers to 5e-5 over the first 64 positions and picked another token at 90 of
// the next 176.
//
// The expectations are transformers 4.57.6's, in float32. The prompt is synthetic, `(i * 37 + 101) % 50000`,
// framed as the tokenizer frames it.
//
// LOOM_ETTIN_ENCODER_GGUF, LOOM_ETTIN_ENC_FROM_DEC_GGUF and LOOM_ETTIN_DECODER_GGUF: exports of
// jhu-clsp/ettin-encoder-17m, -enc-from-dec-17m and -decoder-17m. Each alone runs its part.

#include "test_util.h"
#include "fixtures.h"

#include "loom/loom.h"

#include "cpu_backend.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr int kSkipReturnCode = 77;
constexpr int32_t kCls = 50281, kSep = 50282, kMask = 50284;

std::vector<int32_t> synthetic(int n) {
    std::vector<int32_t> ids;
    for (int i = 0; i < n; ++i) ids.push_back((i * 37 + 101) % 50000);
    return ids;
}

using Candidates = std::vector<std::pair<int32_t, double>>;

// `want` is transformers' top five at the row that predicts the masked word.
void check_fill(loom::Session& session, const loom::GgufModel& model, const std::vector<int32_t>& ids,
                const Candidates& want) {
    const auto fills = loom::text::fill_mask(session.bridge(), model, ids, 5);
    LOOM_CHECK(fills.size() == 1 && fills[0].position == 150 && fills[0].candidates.size() == 5);
    for (size_t i = 0; i < want.size(); ++i) {
        const auto& got = fills[0].candidates[i];
        std::fprintf(stderr, "  %d %.6f (transformers %d %.6f)\n", got.token, got.probability, want[i].first,
                     want[i].second);
        LOOM_CHECK(got.token == want[i].first);
        LOOM_CHECK(std::abs(got.probability - want[i].second) < 2e-6);
    }
}

std::vector<int32_t> masked_prompt() {
    std::vector<int32_t> ids = synthetic(198);
    ids.insert(ids.begin(), kCls);
    ids.push_back(kSep);
    ids[150] = kMask;
    return ids;
}

// Retrained from the decoder, it predicts a masked word one row early: these are transformers' numbers at
// row 149, and the file's driver is what says to read there.
void check_encoder_from_decoder(const char* path, ggml_backend_t backend) {
    auto model = loom::GgufModel::load(path, backend);
    LOOM_CHECK(model != nullptr);
    loom::Session session(*model, backend);
    check_fill(session, *model, masked_prompt(),
               {{260, 0.025388}, {394, 0.02515}, {270, 0.021388}, {256, 0.018623}, {383, 0.012912}});
    // With nothing before the mask there is no row to read.
    LOOM_CHECK_THROWS(loom::text::fill_mask(session.bridge(), *model, {kMask, 15, kSep}), loom::Error);
}

void check_encoder(const char* path, ggml_backend_t backend) {
    auto model = loom::GgufModel::load(path, backend);
    LOOM_CHECK(model != nullptr);
    loom::Session session(*model, backend);

    const std::vector<int32_t> ids = masked_prompt();
    check_fill(session, *model, ids,
               {{90, 0.026369}, {270, 0.021505}, {31, 0.018106}, {42999, 0.016421}, {334, 0.012495}});

    // Rows on both sides of the window and at the end: the embeddings door, same encoder.
    const auto rows = loom::text::embed(session.bridge(), *model, ids);
    LOOM_CHECK(rows.n_rows == 200 && rows.dim == 256);
    const std::vector<std::pair<uint32_t, std::vector<float>>> hidden = {
        {0, {0.1713f, 3.0681f, -0.5994f, -0.6270f}},
        {100, {0.2433f, -0.0275f, 0.3188f, 0.0550f}},
        {199, {0.0102f, 0.0352f, -0.0376f, 0.0012f}}};
    for (const auto& [row, values] : hidden) {
        for (size_t k = 0; k < values.size(); ++k) {
            LOOM_CHECK(std::abs(rows.values[row * rows.dim + k] - values[k]) < 2e-4f);
        }
    }

    // The tokenizer's half of the door: the space before [MASK] goes with it.
    const auto vocab = loom::BpeVocab::load(*model);
    LOOM_CHECK((vocab->encode("The capital of France is [MASK].") ==
                std::vector<int32_t>{kCls, 510, 5347, 273, 6181, 310, kMask, 15, kSep}));
}

void check_decoder(const char* path, ggml_backend_t backend) {
    auto model = loom::GgufModel::load(path, backend);
    LOOM_CHECK(model != nullptr);
    loom::Session session(*model, backend);

    std::vector<int32_t> prompt = synthetic(199);
    prompt.insert(prompt.begin(), kCls);
    loom::text::GenerateOptions options;
    options.max_new_tokens = 16;
    const auto got = loom::text::generate(session.bridge(), *model, prompt, options);
    const std::vector<int32_t> want = {394, 312, 13, 253, 1072, 310, 2032, 273,
                                       253, 1072, 1436, 15, 380, 1072, 310, 2032};
    for (size_t i = 0; i < got.size(); ++i) std::fprintf(stderr, " %d", got[i]);
    std::fprintf(stderr, "\n");
    LOOM_CHECK(got == want);

    // No [SEP]: a decoder continues its prompt.
    const auto vocab = loom::BpeVocab::load(*model);
    LOOM_CHECK((vocab->encode("Hello world") == std::vector<int32_t>{kCls, 12092, 1533}));
}

} // namespace

int main() {
    const char* encoder = loom_test::fixture_env("LOOM_ETTIN_ENCODER_GGUF");
    const char* decoder = loom_test::fixture_env("LOOM_ETTIN_DECODER_GGUF");
    const char* converted = loom_test::fixture_env("LOOM_ETTIN_ENC_FROM_DEC_GGUF");
    if (encoder == nullptr && decoder == nullptr && converted == nullptr) {
        std::fprintf(stderr, "skipping: set LOOM_ETTIN_ENCODER_GGUF / LOOM_ETTIN_ENC_FROM_DEC_GGUF / "
                             "LOOM_ETTIN_DECODER_GGUF to exports of jhu-clsp/ettin-encoder-17m / "
                             "-enc-from-dec-17m / -decoder-17m\n");
        return kSkipReturnCode;
    }
    ggml_backend_ptr backend(loom_test::cpu_backend());
    LOOM_CHECK(backend != nullptr);
    if (encoder != nullptr) check_encoder(encoder, backend.get());
    if (converted != nullptr) check_encoder_from_decoder(converted, backend.get());
    if (decoder != nullptr) check_decoder(decoder, backend.get());
    LOOM_TEST_REPORT_AND_RETURN();
}
