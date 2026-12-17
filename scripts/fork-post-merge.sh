#!/usr/bin/env bash
# Run after an upstream merge. Drops the upstream features that duplicate fork ones.
# See "Fork merge policy" in AGENTS.md.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

# upstream GPU MoE expert cache (the fork uses src/llama-moecache.*)
git rm -q -f src/llama-moe-cache.cpp src/llama-moe-cache.h 2>/dev/null || true
git rm -q -f docs/moe-cache.md scripts/moe-cache-tune.py tests/test-moe-cache-ops.cpp 2>/dev/null || true

# upstream server disk prompt cache duplicates --cache-disk from the fork checkpoint store
git rm -q -f tools/server/tests/unit/test_cache_disk.py 2>/dev/null || true

# both classes are named llama_moe_cache, so also match the upstream-only members
leftovers="moe_cache_size|moe_cache_slru|moe_cache_cpu_share|llama_moe_cache_ptr|get_slot_map"
leftovers+="|llama_moe_cache_layer_experts|llama_moe_cache_same_layout|llama_moe_cache_is_host_weight"
leftovers+="|llama-moe-cache|build_moe_cache_slots|moe-cache-mib|moe-cache-cpu-share|docs/moe-cache|moe-cache-tune|test-moe-cache-ops|MOE_CACHE"
leftovers+="|moe_cache_fit|common_moe_cache_fit|moe-cache-fit|MOE_CACHE_FIT"
leftovers+="|moe_cache_borrow|borrow_active|borrow_backends|borrow_n_tokens|borrow_invalidate|borrow_need|build_borrow|set_matmul_backend|get_experts_all"
leftovers+="|sched_shareable|llama_get_compute_shareable|compute_shareable|shares_compute|ctx_paired"
leftovers+="|llama_get_memory_available|llama_model_lazy_size|model_lazy|llama_state_seq_compat_id"
leftovers+="|server_prompt_cache_disk|cache_disk_max_size|cache_disk_min_tokens|CACHE_DISK_MAX_SIZE|CACHE_DISK_MIN_TOKENS|test_cache_disk"
leftovers+="|prompt-cache-disk|cache-disk-max-size|cache-disk-min-tokens"

if git grep -n -E "$leftovers" -- common src include tests tools examples; then
    echo "error: upstream MoE cache leftovers found, strip them before committing" >&2
    exit 1
fi

echo "ok: no upstream MoE cache leftovers"
