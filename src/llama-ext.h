#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// One request per active sequence. pos is the position of the anchor after rollback.
struct llama_dfly_request {
    llama_seq_id seq_id;
    llama_token  anchor;
    llama_pos    pos;
    std::vector<llama_token> tokens;
    std::vector<float> confidence;
};

LLAMA_API bool llama_dfly_draft(llama_context * ctx, std::vector<llama_dfly_request> & requests, int32_t n_draft);

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into libllama
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a llama_batch_ext_add() error code or -4 (allocation failed)
LLAMA_API int32_t llama_batch_ext_add_embd_tensor(
        llama_batch_ext * batch,
        llama_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
LLAMA_API uint32_t llama_model_n_layer_offload(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// --moe-expert-cache*: release / re-reserve the MoE expert cache's device pool
// so its VRAM can serve another consumer (e.g. the mmproj) and be restored
// afterwards. suspend() must be called with no graph in flight. Both are no-ops
// that return false when the cache is disabled. budget_bytes() and device()
// describe the pool (0 / null when disabled) for the caller's fit check.
LLAMA_API bool         llama_moe_cache_suspend      (struct llama_context * ctx);
LLAMA_API bool         llama_moe_cache_resume       (struct llama_context * ctx);
LLAMA_API uint64_t     llama_moe_cache_budget_bytes (const struct llama_context * ctx);
LLAMA_API ggml_backend_dev_t llama_moe_cache_device (const struct llama_context * ctx);

struct llama_expert_cache_stats {
    bool     enabled = false;
    bool     active  = false;
    uint64_t residents        = 0;
    uint64_t capacity         = 0;
    uint64_t resident_bytes   = 0;
    uint64_t locked_bytes     = 0;
    uint64_t pool_bytes       = 0;
    uint64_t budget_bytes     = 0;
    uint64_t route_hits       = 0;
    uint64_t route_misses     = 0;
    uint64_t route_routed     = 0;
    uint64_t assigned_routes  = 0;
    uint64_t unassigned_routes = 0;
    uint64_t fills            = 0;
    uint64_t base_routes      = 0;
    uint64_t base_experts_used = 0;
    uint64_t resident_changes = 0;
    uint64_t uploads_queued   = 0;
    uint64_t uploads_succeeded = 0;
    uint64_t uploads_failed   = 0;
    uint64_t rebalances       = 0;
    // cache-aware opportunistic dropping (--disk-stage-drop-fraction): routed experts
    // skipped instead of read from disk, and the disk bytes those reads would have cost
    uint64_t dropped_routes   = 0;
    uint64_t dropped_bytes    = 0;
    // substitution (--disk-stage-drop-substitute-rel/pool): cold routed experts
    // served by a nearby resident one instead of a disk read
    uint64_t substituted_routes = 0;
    uint64_t substituted_bytes  = 0;
};

struct llama_expert_l2_stats {
    bool     enabled = false;
    bool     warm    = false;
    uint64_t entries          = 0;
    uint64_t capacity         = 0;
    uint64_t hits             = 0;
    uint64_t misses           = 0;
    uint64_t cold_lookups     = 0;
    uint64_t hit_bytes        = 0;
    uint64_t promotions       = 0;
    uint64_t promotion_bytes  = 0;
    uint64_t evictions        = 0;
    uint64_t demotions        = 0;
    // subset of entries/capacity backed by the permanent (prefill-surviving)
    // L2 pool (--disk-stage-l2-permanent-mib)
    uint64_t permanent_entries  = 0;
    uint64_t permanent_capacity = 0;
    uint64_t decode_fill_calls       = 0;
    uint64_t decode_fill_bytes       = 0;
    uint64_t decode_fill_microseconds = 0;
};

struct llama_expert_stats {
    bool     dio_active = false;
    uint64_t routed_experts = 0;
    uint64_t decode_tokens  = 0;
    uint64_t experts_seen   = 0;

    llama_expert_cache_stats decode_cache;
    llama_expert_l2_stats    disk_l2;
    llama_expert_cache_stats vram_cache;
};

LLAMA_API llama_expert_stats llama_get_expert_stats(const struct llama_context * ctx);
// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// max number of spans pooled in one batch
#define LLAMA_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
