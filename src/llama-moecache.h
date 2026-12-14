#pragma once

// GPU-resident cache for the HOTTEST MoE experts, layered on top of the host
// hot-expert cache (see llama-hot-experts.h). Both tiers are driven by ONE
// global ranked set: the hot-expert cache's decayed per-(layer, expert) routing
// counts. The VRAM tier copies the very top of that ranking into device memory
// so their host reads are skipped entirely during decode; the hot-expert cache
// mlock's the next ranks in place and prefetches the rest. The VRAM tier only
// needs the ranking, not the pinning: with --pin-hot-experts off, llama_context
// still spins up the observation engine (n_pin_experts = 0) so nothing is
// mlock'd but the counts above are maintained.
//
// With a recent window (--moe-expert-cache-decay-tokens), the VRAM tier instead
// ranks by a second, VRAM-only count table halved every N decode tokens, so it
// can follow a topic change within a prompt while the RAM/disk tier keeps the
// long-term counts. In dio mode the upload also sources from the disk stage's L2
// pool when the target is not a filled RAM resident, since the RAM pool is full
// and the recent experts live in the L2.
//
// Lifecycle:
//  - requested via llama_context_params (CLI --moe-expert-cache-budget-mib +
//    --moe-expert-cache-inserts). Requires the hot-expert ranking engine (the
//    counts live there).
//  - reserved up-front at context creation (reserve()): the whole byte budget is
//    allocated as ONE device pool, so whether it fits is decided at load time,
//    not after generation started. The per-layer slot counts are still sized
//    lazily on the first single-token decode ubatch once enough routing has been
//    observed (maybe_activate): the budget is then handed to the experts with
//    the highest counts, so hot layers get many slots and cold layers get none
//    (top-heavy, not uniform), and the cache tensors are bound into the pool.
//  - content is maintained in batches at rebalance boundaries (every
//    rebalance interval of content tokens): each cached layer holds the top
//    C_l of the CURRENT ranking; losers are evicted back to the RAM tier (the
//    hot cache re-mlock's them) and winners are uploaded asynchronously and
//    published between graphs. The LRU-free design means a super-expert that
//    keeps being routed is never displaced by a merely-recent one.
//  - a new prompt (llama_context detects the decode -> prefill transition)
//    decays the shared ranking by 4x and re-arms the profile window; once the
//    new prompt produced its own 512 decode tokens the whole LAYOUT is rebuilt
//    (maybe_activate re-runs the sizing + carving: residents return to the RAM
//    pin tier, per-layer slot counts are re-derived from the new ranking, and
//    the decode graphs are rebuilt via the layout generation), so a prompt with
//    a different topic can re-shape which layers/experts get VRAM slots.
//  - between prompt rebuilds the layout is re-checked at each content rebalance
//    boundary (--moe-expert-cache-drift-percent): when its per-layer slot counts
//    drift past the threshold from the ideal composition of the current ranking,
//    the layout is rebuilt exactly like a prompt rebuild (residents return to
//    the RAM tier, the pool is re-carved and the experts re-uploaded) so a
//    shifted routing mix can re-shape the cache mid-prompt. 0 = never rebuild
//    mid-prompt (the default keeps the per-prompt once-at-100-tokens rebuild)
//
// Memory accounting: budget_bytes is the exact total device footprint of the
// cache (expert slots + the per-layer device tables). The budget hand-out
// (llama_hot_expert_cache::assign_global_capacity) charges the one-time
// per-layer cost when a layer's first slot is granted, so whatever the routing
// profile decides, the resulting layout always fits inside the pool.
//
// Mechanism (no custom kernels):
//  - per cached layer, companion tensors in the device buffer type of that
//    layer's router (ffn_gate_inp), with ne[2] == slots:
//      fused gate_up layout : c_gate (one tensor covering gate+up)
//      separate gate/up      : c_gate + c_up
//    plus c_down for the down projection.
//  - an I32 table[1, n_expert] maps expert id -> slot, or slot 0 when not
//    resident. Device copy (ggml_get_rows remaps ids for the cache-side
//    mul_mat_id chain) + host copy (CPU mul_mat_id skip via src[3], which keeps
//    the `slots` sentinel).
//  - an F32 mask[1, n_expert] is 1 for a resident and 0 otherwise. The cache
//    chain multiplies the activation by the gathered mask, so a non-resident
//    reads slot 0 but contributes exactly zero: no zero-weight sentinel row.
//  - host and device down projections are summed: residents contribute 0 via
//    the CPU chain (skip) and non-residents contribute 0 via the cache chain
//    (mask), so the merge is exact by construction.
//  - decode-only (n_tokens == 1); prefill/batch ubatches build the stock graph.

#include "ggml-backend.h"
#include "llama-ext.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;
struct ggml_tensor;
class llama_hot_expert_cache;
class llama_disk_stage;

// per-layer view read by the graph builder (build_moe_ffn)
struct llama_moe_cache_layer {
    int il = -1;

    int32_t n_slots = 0; // slot capacity

    // layout: fused = one gate+up tensor (gate_src == up_src), else separate
    bool fused = false;

    const ggml_tensor * gate_src = nullptr; // authoritative host tensor (ffn_gate_up_exps or ffn_gate_exps)
    const ggml_tensor * up_src   = nullptr; // ffn_up_exps, or the fused tensor again
    const ggml_tensor * d_src    = nullptr; // host authoritative down weights

    // device cache tensors, ne[2] == n_slots
    ggml_tensor * c_gate  = nullptr; // fused: the gate+up tensor; separate: gate tensor
    ggml_tensor * c_up    = nullptr; // separate layout only (null when fused)
    ggml_tensor * c_down  = nullptr;

    ggml_tensor * dev_table  = nullptr; // I32 [1, n_expert] on the device: expert id -> slot, or 0 when not resident
    ggml_tensor * dev_mask   = nullptr; // F32 [1, n_expert] on the device: 1 = resident, 0 = not resident
    ggml_tensor * host_table = nullptr; // same slots in host memory (CPU mul_mat_id skip via src[GGML_MUL_MAT_ID_SRC_MOE_SKIP]); non-resident = n_slots
};

class llama_moe_cache {
  public:
    // hot:      ranking source (must outlive this object; the hot cache itself is
    //           kept by llama_context, destroyed after this)
    // budget_bytes: total device memory of the whole cache, reserved up-front as
    //           a single pool at context creation (see reserve()). When the
    //           requested budget does not fit, 25 MiB are shaved off this base
    //           and the allocation retried. The per-layer
    //           layout is carved from it once routing has been observed, and the
    //           budget hand-out guarantees the layout always fits (device tables
    //           included). 0 = disabled
    // max_inserts: max expert uploads queued to the async upload worker at once,
    //           GLOBAL across all cached layers (0 = default 2). The worker
    //           uploads continuously while experts are pending, so this caps
    //           the queue depth, not the per-step upload rate
    // drift_percent: rebuild the per-layer layout when its slot counts differ
    //           from the ideal composition for the current ranking by more than
    //           this percent (0 = disabled: keep the layout fixed between prompts)
    // rebalance_tokens: content tokens between content rebalances: the ranking
    //           snapshot is refreshed and the residents reconciled every N decode
    //           tokens, so this bounds how fast the VRAM set can follow a topic
    //           change (0 = default 256). VRAM-only; the RAM/L2/disk tiers do not
    //           read it
    llama_moe_cache(const llama_model & model, llama_hot_expert_cache * hot,
                    uint64_t budget_bytes, int32_t max_inserts, float drift_percent,
                    uint64_t rebalance_tokens);
    ~llama_moe_cache();

    llama_moe_cache(const llama_moe_cache &) = delete;
    llama_moe_cache & operator=(const llama_moe_cache &) = delete;

    bool is_active() const;

    // attach the direct-read disk stage (--load-mode dio). Must be called before
    // reserve(). In this mode the host source of an upload is the disk decode
    // cache's RAM slot, and a published resident's RAM slot is freed for the
    // next promotion (the two tiers never hold the same expert). No-op if the
    // disk stage is null or one was already attached
    void set_disk_stage(llama_disk_stage * disk);

    // called once at context creation (after the model, KV and graph buffers
    // are in place): scans the host-resident MoE layers and reserves the device
    // pool of budget_bytes from the layer routers' device, so whether the
    // requested budget fits is answered here instead of mid-generation. No-op
    // when disabled or already reserved; marks the cache failed (with a
    // warning) when no cacheable layer exists or when the pool cannot be
    // allocated even after shaving the base budget to 25 MiB
    void reserve();

    // add the device bytes reclaimed from the prefill compute buffer to the
    // decode-time budget. The --moe-expert-cache-budget-mib value stays the
    // prefill-safe base. Returns whether the value changed (llama_context calls
    // it again once the active decode graph has been measured)
    bool set_decode_budget_extra(uint64_t extra_bytes);

    // shave one 25 MiB step off the base budget so the next resume() leaves the
    // compute buffers more room (called when a decode graph could not be
    // allocated with the cache active). Returns false at the floor
    bool shrink_decode_budget();

    // called before every decode ubatch until activated: sizes the per-layer
    // capacities from the observed routing profile and binds the cache tensors
    // into the pool reserved by reserve(). Also called once per new prompt once
    // the prompt's own first kMinProfileContentTokens decode tokens refreshed
    // the ranking: the layout is then fully rebuilt from the new profile (same
    // sizing + carving as the initial activation) so a change of prompt topic
    // can re-shape which layers/experts get VRAM slots. The old layout keeps
    // serving until the rebuild (llama_context re-arms the profile window with
    // on_prompt_begin()).
    void maybe_activate();

    // a new prompt has begun (called by llama_context at the decode -> prefill
    // transition of the ubatch stream): start a fresh 512-token profile window
    // for this prompt. The existing layout keeps serving normally until the
    // window elapses and maybe_activate() rebuilds it from the new ranking.
    void on_prompt_begin();

    // release the device pool so another consumer (e.g. the mmproj) can use the
    // VRAM, and later re-reserve it. suspend() hands every published resident
    // back to the RAM/disk tier and drops the layout; resume() reallocates the
    // same budget and rebuilds the layout from the ranking observed so far, so
    // the cache does not wait for a new profile window. The caller must ensure
    // no graph referencing the cache tensors is in flight. Both are no-ops (and
    // return false) when the cache is disabled; resume() shaves the base budget
    // like reserve() and returns false when no pool can be allocated even at
    // the floor, leaving the cache suspended (decode falls back to the host
    // chain)
    bool suspend();
    bool resume();

    // resume() at the base budget only, ignoring the reclaimed decode extra.
    // Used on the first decode so the CUDA scratch can grow into the released
    // compute region before its peak (and the real decode extra) is known
    bool resume_base();

    // total device bytes of the pool (0 when disabled): the load-time gate for
    // the mmproj hot swap compares this against the mmproj worst-case usage
    uint64_t budget_bytes() const;

    // device the pool is allocated from (null when disabled): the mmproj hot
    // swap only makes sense when the mmproj lives on the same device
    ggml_backend_dev_t device() const;

    // number of layout builds so far (initial activation + per-prompt rebuilds).
    // Decode graphs embed the cache tensors (and the per-layer slot counts), so
    // the graph-reuse check compares this generation to force a decode graph
    // rebuild whenever the layout changed (see llm_graph_params).
    uint32_t layout_generation() const;

    // cache layer of transformer layer `il`, or nullptr when the cache is
    // inactive or the layer has no slots. Keyed on the layer id, not the gate
    // tensor: in dio mode the disk pool tensors are shared across layers, so the
    // tensor no longer identifies a layer
    const llama_moe_cache_layer * lookup(int il) const;

    // device copy of the host expert weight `w` (gate/up/down), or nullptr when the
    // layer is not cached. The Hadamard graph check registers these copies so a
    // folded expert weight is verified on the cache path too
    const ggml_tensor * get_experts(const ggml_tensor * w) const;

    // called between graph executions (after each ubatch): publishes completed
    // uploads and periodically rebalances content against the current ranking
    void tick(int64_t n_content_tokens);

    // print the periodic stats report via LLAMA_LOG_INFO (verbosity 4): a header
    // line plus one themed line each for the slots, hit rate (cumulative and
    // since the previous report), churn, uploads and the per-layer breakdown.
    // Called by llama_context at the shared --experts-stats-interval cadence;
    // also refreshes the interval snapshots.
    void print_stats();

    // Aggregate counters and current state for the server metrics exporter.
    void stats_snapshot(llama_expert_stats & out) const;

    // llama_hot_expert_cache::vram_query_fn-compatible: returns the layer's
    // per-expert 0/1 residency table (n_expert bytes), or null when the layer
    // has no device cache. The RAM tier uses it to skip double-covering
    // residents and to feed this cache's decode-time hit/miss stats (see
    // vram_stats_snapshot). The pointer is read in place, so the observation does
    // not copy the table once per layer per token.
    static const uint8_t * vram_resident_cb(void * ud, int il);

  private:
    struct impl;
    std::unique_ptr<impl> pimpl;

    // size the per-layer capacities from the current ranking and carve the
    // layout into the reserved pool. relayout = true tears the old layout down
    // first (per-prompt rebuild, resume) and keeps the cache serving when the
    // profile gives no layer a slot; false is the initial activation
    void activate(bool relayout);

    // rebuild the per-layer ranked expert lists from the shared ranking. Called
    // by rebalance() so apply_target() can top the upload queue up every tick
    // without re-scanning and re-sorting the whole ranking
    void refresh_ranking();

    // fill every empty VRAM slot with the hottest expert that can be uploaded
    // right now (already served from VRAM, or a filled RAM resident) and evict
    // residents that fell out of the target. Runs every decode token while the
    // cache is not full; returns true when it queued candidates, so the caller
    // knows it must wake the upload worker
    bool apply_target();

    // full rebalance: refresh the ranking snapshot, then reconcile content with
    // it. Returns true when the pass queued candidates
    bool rebalance();

    // size the per-layer slot counts the current ranking would carve from the
    // pool. Shared by activate() and the periodic drift check so both compare
    // against the same ideal. Returns false when the ranking gives no layer a slot
    bool compute_layout_caps(std::vector<int32_t> & caps) const;

    // fraction of the layout's slots that differ from the ideal composition for
    // the current ranking, or -1 when there is nothing to compare. 0 = the
    // current layout matches the ideal, 1 = no slot overlaps
    float layout_drift() const;

    // move pending experts to the upload worker's queue, one per layer per pass,
    // up to max_inserts queued. Owns its locks: takes impl::mtx for the slot
    // reservation and impl::wmtx only for the queue push, so the dio snapshot
    // copy runs with no lock held. Called by the upload worker only.
    static bool fill_upload_queue(impl * p);
};
