#pragma once

#include "loom/core/backend.h"
#include "loom/core/model_trust.h"
#include "loom/core/symbol_table.h"

#include <ggml-cpp.h>

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace loom {

// The persistent "Model Context" half of the engine's two-context paradigm (see SPECIFICATION.md §1):
// loads a .gguf file's weights into a real ggml_backend_buffer (so the same loader works unmodified
// whichever backend is passed in), builds the Symbol Table mapping weight names to their tensors, and
// exposes the embedded JSON graph-topology string plus the model's scalar hyperparameters.
class GgufModel {
public:
    // Loads `path`. Weight tensor data is copied into a buffer allocated on `backends.primary` --
    // a Vulkan/CUDA/Metal device as readily as the CPU, since every write goes through
    // ggml_backend_tensor_set rather than a memcpy into `tensor->data`. Throws loom::LoadError if the
    // file can't be opened/parsed, is missing the "model.graph_topology" KV, or a tensor's data can't be
    // read -- or BEFORE allocating anything, if the primary is a device with its own memory that reports
    // less free than the weights need. That refusal is the only clear error such a device gets: past
    // its capacity, RADV accepts the allocation and the run later dies as `ErrorDeviceLost` (see
    // Device::open(spec, weight_bytes)). A device that reports no memory is not checked.
    //
    // Before any of that, the file is checked against its signature (ADR-148) under `verify`, the host's
    // policy for this load, or `LOOM_VERIFY` when it gives none.
    static std::unique_ptr<GgufModel> load(const std::string& path, Backends backends,
                                           std::optional<trust::Policy> verify = std::nullopt);

    // Looks up a weight tensor by its GGUF name (e.g. "blk.0.attn_q.weight"). Throws loom::LoadError if
    // not present -- callers that want a non-throwing check should use has_weight() first.
    ggml_tensor* weight(const std::string& name) const;
    bool has_weight(const std::string& name) const;

    // **The same file, KV TABLE ONLY: no backend, no weights, no read of the tensor data.**
    //
    // `load` above allocates a backend buffer for every tensor and streams the file into it, which for
    // a 6.4 GB model is 6.4 GB and several seconds. A caller that only wants to know *what a file is* --
    // its task, its modality pair, its declared hparams -- pays all of that for a handful of strings
    // sitting in the header, ahead of the tensor data it never touches. That is not a hypothetical
    // caller: it is every host deciding whether a GGUF is the one it wants before committing to it,
    // and it is what the declared contract (ADR-013) exists to be asked.
    //
    // Everything metadata-shaped works on the result -- `kv_*`, `hparam_*`, `topology_json`,
    // `ModelContract::read`. **`weight()` and `has_weight()` throw**, naming this loader, because a
    // half-loaded model whose tensors have null data is a segfault waiting for the first caller who
    // forgets. That is the whole of what makes this safe to hand out.
    //
    // The signature check, and `verify`, are `load`'s.
    static std::unique_ptr<GgufModel> load_metadata(const std::string& path,
                                                    std::optional<trust::Policy> verify = std::nullopt);

    // What the weights occupy, summed over every tensor -- the same on a `load_metadata` model, which is
    // what it is for: the size to pass to Device::open(spec, weight_bytes) before choosing where to load.
    // It is ggml_nbytes per tensor, so a backend's per-tensor alignment can add a little on top.
    size_t weight_bytes() const;

    // Whether this model carries its weights, i.e. came from `load` rather than `load_metadata`.
    bool has_weights() const { return weights_buf_ != nullptr; }

    // Read-only view of every loaded weight, for seeding a per-call SymbolTable in GraphBuilder.
    const SymbolTable& weights() const { return symbols_; }

    // The raw JSON text stored under the bare "model.graph_topology" GGUF string KV -- the common case
    // for single-topology files (every model before Whisper's own multi-topology GGUF, see
    // LOOM_PROCEDURAL_GENERALIZATION.md). Throws loom::LoadError if this file has no BARE topology (e.g.
    // it only has named "model.graph_topology.<name>" KVs -- use topology_json(name) instead).
    const std::string& topology_json() const;

    // A NAMED topology from a multi-topology file: reads "model.graph_topology.<name>" (e.g. "encoder",
    // "decoder" -- LoomLuaBridge::register_module registers each against the SAME GgufModel instance).
    // Throws loom::LoadError if absent.
    const std::string& topology_json(const std::string& name) const;
    bool has_topology(const std::string& name) const;

    // Returns a list of all named sub-graph topologies present in this GGUF file.
    std::vector<std::string> topology_names() const;

    // Scalar hyperparameters are stored as typed GGUF KVs under a "loom." namespace (e.g.
    // "loom.n_layer", "loom.rms_norm_eps") -- mirrors how llama.cpp stores its own "llama.*" hparams as
    // first-class KVs rather than burying them in the topology JSON. Throws loom::LoadError if `key`
    // (with "loom." prepended) is absent or has the wrong GGUF value type.
    uint32_t hparam_u32(const std::string& key) const;
    float hparam_f32(const std::string& key) const;
    std::string hparam_str(const std::string& key) const;

    // Convenience: "loom.architecture" string KV.
    std::string architecture() const { return hparam_str("architecture"); }

    // Builds a SymbolEnv pre-populated with every scalar "loom.*" hparam this model exposes (any integer
    // or float width, and a bool as 1 or 0), keyed by their bare name (e.g. "n_layer", not
    // "loom.n_layer") -- used by GraphBuilder to resolve "$"-prefixed attribute expressions in the graph
    // topology. A string or array KV has no value there, but a lookup of it names the KV and its type.
    SymbolEnv hparam_env() const;

    // Generic KV accessors, unlike hparam_*() these take the FULL key verbatim (no "loom." prefix) --
    // used for namespaces outside "loom.*", e.g. llama.cpp's "tokenizer.ggml.*" vocab schema (see Vocab).
    bool has_kv(const std::string& full_key) const;
    std::string kv_str(const std::string& full_key) const;
    bool kv_bool(const std::string& full_key, bool default_value) const;
    int32_t kv_i32(const std::string& full_key, int32_t default_value) const;
    std::vector<std::string> kv_arr_str(const std::string& full_key) const;
    std::vector<float> kv_arr_f32(const std::string& full_key) const;
    std::vector<int32_t> kv_arr_i32(const std::string& full_key) const;
    std::vector<uint8_t> kv_arr_u8(const std::string& full_key) const;

    ggml_backend_t backend() const { return backend_; }

    // **Weights in ggml's `CPU_REPACK` buffer type** (opt-in: `LOOM_CPU_REPACK=1`, CPU primary only;
    // `LOOM_CPU_REPACK=kleidiai` uses `CPU_KLEIDIAI` instead, in a `GGML_CPU_KLEIDIAI=ON` build).
    //
    // ggml's CPU backend can re-lay a Q4_0 / Q8_0 matrix as interleaved blocks at upload and run its
    // `mul_mat` through dedicated int8 GEMMs (repack.cpp: Q4_0 for AVX2, NEON dotprod and i8mm; Q8_0 for
    // dotprod and i8mm). `scripts/bench_xnnpack.cpp` measured 1.6-2.3x on the M1 at the GEMM. ggml picks
    // that path from the WEIGHT's buffer type alone, so the weight has to be uploaded there.
    //
    // The catch is that a repacked tensor is no longer a Q4_0 / Q8_0 tensor to anything but a direct
    // `mul_mat`: GET_ROWS on a tied embedding, ggml-0013's dequantize of a folded conv kernel, or a view
    // would read interleaved blocks as if they were plain ones, silently; a `mul_mat` whose activation is
    // not F32 or is 4-D aborts. A weight's consumers are only known once a graph exists, so `load` places
    // every eligible weight in the repack buffer and `route_repacked_uses` -- called on every graph
    // before it is allocated -- points each consumer ggml's repack cannot serve at a PLAIN copy of that
    // weight, re-read from the file the first time one is needed. That makes it correct whatever the
    // topology does, at the cost of a second copy of exactly those mixed-use weights.
    void route_repacked_uses(ggml_cgraph* gf);
    size_t repacked_count() const { return repacked_.size(); }
    size_t plain_copy_count() const;

    GgufModel(const GgufModel&) = delete;
    GgufModel& operator=(const GgufModel&) = delete;

private:
    GgufModel() = default;

    gguf_context_ptr gguf_ctx_;
    ggml_context_ptr meta_ctx_;          // holds the ggml_tensor structs (no_alloc during gguf parse)
    ggml_backend_buffer_ptr weights_buf_; // real backing storage for all weight tensors
    ggml_backend_t backend_ = nullptr;    // not owned by GgufModel
    SymbolTable symbols_;
    // Bare "model.graph_topology" is stored under the key "" ; named "model.graph_topology.<name>" KVs
    // are stored under "<name>". A file always has at least one entry after a successful load() (empty
    // would have thrown LoadError instead).
    std::unordered_map<std::string, std::string> topologies_;

    // Extra-buffer placement (see route_repacked_uses). Empty unless LOOM_CPU_REPACK is set or, on ARMv6
    // or an AArch64 core without DOTPROD, the file lists per-channel int8 weights for CPU_ARMV6_I8 or
    // CPU_NEON_I8 (ADR-079 P4.33, P4.37).
    struct Repacked {
        size_t file_offset = 0;      // where the tensor's raw bytes sit in `path_`
        ggml_tensor* plain = nullptr; // the plain copy, once a consumer needed one
        ggml_tensor* primary = nullptr; // the copy in the primary's extra buffer type (P4.45)
        bool primary_failed = false;    // that buffer could not hold it: the CPU keeps the uses
    };
    ggml_tensor* plain_copy(ggml_tensor* w);
    // P4.45: beside a host-memory primary that offers an extra buffer type of its own (ggml-vc4's
    // VC4_Q8), a MUL_MAT over a repacked weight that the primary would take with the weight there is
    // given a copy there instead (P4.46: a CONV_2D too); null when that buffer cannot hold it.
    bool primary_takes(const ggml_tensor* node, const ggml_tensor* w) const;
    ggml_tensor* primary_copy(ggml_tensor* w);
    ggml_backend_buffer_type_t primary_extra_buft_ = nullptr;
    // Where the weights went (weights_buffer_type, P4.47): the primary's own buffer type, or the host
    // buffer type of a primary whose kernels read weights through their own copies. Plain copies too.
    ggml_backend_buffer_type_t weights_buft_ = nullptr;
    ggml_backend_buffer_ptr primary_probe_buf_;
    std::vector<ggml_backend_buffer_ptr> primary_bufs_;
    // The CPU backend whose extra buffer types hold `repacked_`: the primary, or the CPU fallback beside
    // a host-memory primary (P4.44). Null when nothing may be repacked.
    ggml_backend_t repack_backend_ = nullptr;
    std::string path_;
    ggml_backend_buffer_ptr repack_buf_;
    std::unordered_map<const ggml_tensor*, Repacked> repacked_;
    std::vector<ggml_context_ptr> plain_ctxs_;
    std::vector<ggml_backend_buffer_ptr> plain_bufs_;
    std::mutex repack_mutex_;
};

} // namespace loom
