// src/modules/qwen4/shared_kv_pool.hpp - qwen4 私有共享分页 KV 池接口（类型在 strata/core/block_types.hpp）。
#pragma once
#include "strata/core/geometry.hpp"
#include "strata/core/shared_kv_plan.hpp"
#include "strata/core/block_types.hpp"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace strata::core {

struct QsaState;
struct SessionState;

/// Opt-in gate: STRATA_SHARED_KV_POOL=1 (default: off).
bool shared_kv_pool_enabled();
/// Opt-in gate: STRATA_PREFIX_COW=1 (defaults to true when STRATA_SHARED_KV_POOL=1 unless explicitly set to 0).
bool prefix_cow_enabled();
/// Optional pool size override in cells: STRATA_SHARED_KV_CELLS=N (0 = auto).
int64_t shared_kv_pool_cells_env();

/// Allocate a SharedKvArena on `device` for `n_qsa_layers` layers holding `total_cells` pooled cells.
/// `enable_idx_pool`: allows STRATA_SHARED_IDX_POOL=1 to carve pooled CoW idx_pooled inside this arena
/// (pass false for arenas that have no QSA indexer, e.g. MTP drafter).
std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot, int device,
                                                      std::string& err, bool enable_idx_pool = true);

/// Create a per-session binding backed by `dev_page_table` (length `max_pages` int32s in device memory).
std::shared_ptr<SharedKvBinding> shared_kv_create_binding(const std::shared_ptr<SharedKvArena>& arena,
                                                          int32_t* dev_page_table, int64_t max_pages,
                                                          std::string& err);

/// Release all logical pages >= `first_logical_page`, decrementing refcounts and returning 0-ref pages to free_list.
void shared_kv_release_from(SharedKvBinding& b, int64_t first_logical_page, void* stream = nullptr);

/// Truncate a binding's or session's shared KV pages past `upto_cells` (keeps logical pages [0, ceil(upto_cells / page_size))).
void shared_kv_truncate(SharedKvBinding& b, int64_t upto_cells, void* stream = nullptr);
void shared_kv_truncate(SessionState& s, int64_t upto_cells, void* stream = nullptr);

/// Exact physical pages `shared_kv_prepare_write` would allocate for [pos0, pos0 + n_tokens), or 0 if not shared.
int64_t shared_kv_estimate_write_pages(const SharedKvBinding& b, int64_t pos0, int64_t n_tokens);
int64_t shared_kv_estimate_write_pages(const SessionState& s, int64_t pos0, int64_t n_tokens);

/// Count of physical pages currently held exclusively (refcount == 1) by `b` or `s`.
int64_t shared_kv_exclusive_pages(const SharedKvBinding& b);
int64_t shared_kv_exclusive_pages(const SessionState& s);

/// Largest contiguous mapped prefix cell count `<= upto_cells` in `b` (all logical pages `[0, ceil(res/ps))` >= 0).
int64_t shared_kv_mapped_prefix_cells(const SharedKvBinding& b, int64_t upto_cells);

/// Ensure every logical page covering [pos0, pos0 + n_tokens) is mapped with refcount == 1 (alloc / CoW).
bool shared_kv_prepare_write(SharedKvBinding& b, int64_t pos0, int64_t n_tokens, void* stream, std::string& err);
bool shared_kv_prepare_write(SessionState& s, int64_t pos0, int64_t n_tokens, void* stream, std::string& err);

/// Zero-copy CoW prefix sharing: `to` shares physical pages [0, ceil(upto_cells / page_size)) of `from` (refcount++).
bool shared_kv_share_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err);

/// Physical D2D page clone (used when STRATA_SHARED_KV_POOL=1 and STRATA_PREFIX_COW=0 for A/B).
bool shared_kv_clone_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err);

/// Save/restore one layer's logical pages [0, n_pages) through `st.shared_kv` (coalesced contiguous runs).
bool shared_kv_save_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
                                std::string& err);
bool shared_kv_restore_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                   const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
                                   std::string& err);

/// B2 (STRATA_SHARED_IDX_POOL=1): save/restore completed idx_pooled rows [0, n_completed_blocks) via host_page_table.
bool shared_kv_save_idx_pooled(const SharedKvBinding& b, int64_t local_layer, int64_t n_completed_blocks,
                               const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
                               std::string& err);
bool shared_kv_restore_idx_pooled(const SharedKvBinding& b, int64_t local_layer, int64_t n_completed_blocks,
                                  const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
                                  std::string& err);

}  // namespace strata::core
