// A masked language model's two doors (ADR-151): which tokens are masks, how the driver's flat answer is
// cut into candidates per mask and rows per token, and what is refused. The fixture's driver answers from
// the ids alone, so no graph is involved; `loom.top_k_row`, which a real driver answers with, is tested in
// test_sample_row.cpp over a real one.

#include "test_util.h"

#include "loom/loom.h"

#include "cpu_backend.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

std::unique_ptr<loom::GgufModel> load(const std::string& name, ggml_backend_t backend) {
    return loom::GgufModel::load(std::string(LOOM_TEST_FIXTURE_DIR) + "/" + name, backend);
}

template <typename Fn>
std::string error_of(Fn&& fn) {
    try {
        fn();
    } catch (const loom::Error& e) {
        return e.what();
    }
    return {};
}

bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

} // namespace

int main() {
    ggml_backend_ptr backend(loom_test::cpu_backend());
    LOOM_CHECK(backend != nullptr);

    auto model = load("masked_lm.gguf", backend.get());
    const loom::ModelContract contract = loom::ModelContract::read(*model);
    LOOM_CHECK(contract.task == loom::task_names::FILL_MASK);
    LOOM_CHECK(contract.output_granularity == loom::granularity::MASK);
    // One pair, two interfaces: the second is the `embed` entry point plus the width it declares.
    LOOM_CHECK(contract.interface_name() == "text2class");
    LOOM_CHECK((contract.interfaces() == std::vector<std::string>{"text2class", "text2embeddings"}));
    LOOM_CHECK(contract.answers("text2embeddings") && !contract.answers("text2text"));

    loom::Session session(*model, backend.get());
    {
        const auto fills = loom::text::fill_mask(session.bridge(), *model, {101, 7, 103, 8, 103, 102}, 3);
        LOOM_CHECK(fills.size() == 2);
        LOOM_CHECK(fills[0].position == 2 && fills[1].position == 4);
        for (const auto& fill : fills) LOOM_CHECK(fill.candidates.size() == 3);
        // The fixture's candidates name the mask's own 1-based position, so a cut that slid by one mask
        // or one pair is a different id.
        LOOM_CHECK(fills[0].candidates[0].token == 3001 && fills[0].candidates[2].token == 3003);
        LOOM_CHECK(fills[1].candidates[0].token == 5001);
        LOOM_CHECK(std::abs(fills[1].candidates[2].probability - 0.25) < 1e-12);
    }
    {
        const auto rows = loom::text::embed(session.bridge(), *model, {101, 7, 102});
        LOOM_CHECK(rows.n_rows == 3 && rows.dim == 3 && rows.values.size() == 9);
        LOOM_CHECK(rows.values[0] == 101.25f && rows.values[3] == 7.25f && rows.values[8] == 102.75f);
    }

    // Refusals, each naming what is wrong.
    LOOM_CHECK(has(error_of([&] { loom::text::fill_mask(session.bridge(), *model, {101, 7, 102}); }),
                   "no mask token"));
    LOOM_CHECK(has(error_of([&] { loom::text::fill_mask(session.bridge(), *model, {103}, 0); }), "top_k is 0"));
    LOOM_CHECK(has(error_of([&] { loom::text::embed(session.bridge(), *model, {}); }), "no tokens"));
    // Not one class per token: the token classifier's door says whose this is.
    LOOM_CHECK(has(error_of([&] { loom::text::classify(session.bridge(), *model, {101, 103}); }),
                   "once per [MASK]"));
    {
        auto bare = load("masked_lm_no_mask_id.gguf", backend.get());
        loom::Session s(*bare, backend.get());
        LOOM_CHECK(has(error_of([&] { loom::text::fill_mask(s.bridge(), *bare, {103}); }), "mask_token_id"));
    }
    {
        // A declared width alone is not a second interface; the driver has to have the entry point.
        auto one = load("masked_lm_no_embed.gguf", backend.get());
        LOOM_CHECK(loom::ModelContract::read(*one).interfaces().size() == 1);
        loom::Session s(*one, backend.get());
        LOOM_CHECK(has(error_of([&] { loom::text::embed(s.bridge(), *one, {7}); }), "no text embeddings"));
    }
    {
        auto tagger = load("classify_driver.gguf", backend.get());
        LOOM_CHECK((loom::ModelContract::read(*tagger).interfaces() == std::vector<std::string>{"text2class"}));
        loom::Session s(*tagger, backend.get());
        LOOM_CHECK(has(error_of([&] { loom::text::fill_mask(s.bridge(), *tagger, {103}); }),
                       "not a masked language model"));
    }

    std::printf("test_text_fill_mask: OK\n");
    LOOM_TEST_REPORT_AND_RETURN();
}
