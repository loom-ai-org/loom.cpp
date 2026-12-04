#include "loom/core/text_fill_mask.h"

#include "loom/loom_errors.h"

#include <string>
#include <unordered_map>

namespace loom {
namespace text {
namespace {

std::vector<double> run(LoomLuaBridge& bridge, const GgufModel& model, const char* entry,
                        std::unordered_map<std::string, LoomLuaBridge::Value> args, const char* door) {
    if (!model.has_kv("model.driver_script")) {
        throw LoadError(std::string(door) + ": model carries no driver_script; it can be inspected but "
                        "not run.");
    }
    const LoomLuaBridge::Value result = bridge.call(entry, args);
    if (!std::holds_alternative<std::vector<double>>(result)) {
        throw Error(std::string(door) + ": the driver returned a single number where an array was "
                    "expected.");
    }
    return std::get<std::vector<double>>(result);
}

} // namespace

std::vector<MaskFill> fill_mask(LoomLuaBridge& bridge, const GgufModel& model,
                                const std::vector<int32_t>& tokens, uint32_t top_k) {
    const ModelContract contract = ModelContract::read(model);
    if (contract.output_granularity != granularity::MASK) {
        throw Error("fill_mask: this model declares " +
                    (contract.declared() ? contract.task : std::string("no contract")) +
                    ", not a masked language model.");
    }
    if (top_k == 0) throw Error("fill_mask: top_k is 0; it is how many candidates to return per mask.");
    const int32_t mask_id = model.kv_i32("tokenizer.ggml.mask_token_id", -1);
    if (mask_id < 0) {
        throw LoadError("fill_mask: this file declares no `tokenizer.ggml.mask_token_id`, so its masks "
                        "cannot be found.");
    }
    std::vector<MaskFill> fills;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == mask_id) fills.push_back({i, {}});
    }
    if (fills.empty()) {
        throw Error("fill_mask: the text has no mask token (id " + std::to_string(mask_id) +
                    "), so there is nothing to fill.");
    }

    const std::vector<double> raw =
        run(bridge, model, "infer",
            {{"tokens", std::vector<double>(tokens.begin(), tokens.end())},
             {"top_k", static_cast<double>(top_k)}},
            "fill_mask");
    // (id, probability) pairs, the same number for every mask: `top_k`, or the whole vocabulary if smaller.
    if (raw.empty() || raw.size() % (2 * fills.size()) != 0) {
        throw Error("fill_mask: the driver returned " + std::to_string(raw.size()) +
                    " numbers, which is not (id, probability) pairs for " + std::to_string(fills.size()) +
                    " mask(s).");
    }
    const size_t per_mask = raw.size() / (2 * fills.size());
    for (size_t m = 0; m < fills.size(); ++m) {
        for (size_t c = 0; c < per_mask; ++c) {
            const size_t at = 2 * (m * per_mask + c);
            fills[m].candidates.push_back({static_cast<int32_t>(raw[at]), raw[at + 1]});
        }
    }
    return fills;
}

TokenEmbeddings embed(LoomLuaBridge& bridge, const GgufModel& model, const std::vector<int32_t>& tokens) {
    const ModelContract contract = ModelContract::read(model);
    if (!contract.answers("text2embeddings") || contract.embedding_dim == 0) {
        throw Error("embed: this model declares " +
                    (contract.declared() ? contract.interface_name() : std::string("no contract")) +
                    " and no text embeddings.");
    }
    if (tokens.empty()) throw Error("embed: no tokens. There is nothing to embed in an empty text.");
    // A file whose one job is embeddings answers from `infer`, like every other single-door file.
    const char* entry = contract.output_kind == modality::EMBEDDINGS ? "infer" : "embed";
    const std::vector<double> raw =
        run(bridge, model, entry, {{"tokens", std::vector<double>(tokens.begin(), tokens.end())}}, "embed");
    TokenEmbeddings out;
    out.dim = contract.embedding_dim;
    out.n_rows = static_cast<uint32_t>(tokens.size());
    if (raw.size() != tokens.size() * out.dim) {
        throw Error("embed: the driver returned " + std::to_string(raw.size()) + " numbers for " +
                    std::to_string(tokens.size()) + " tokens of the declared width " +
                    std::to_string(out.dim) + ".");
    }
    out.values.assign(raw.begin(), raw.end());
    return out;
}

} // namespace text
} // namespace loom
