#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "beryl_metal/metal_runtime.hpp"
#include "embedded_shaders.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace beryl::metal {
namespace {

uint64_t align16(uint64_t bytes) noexcept { return (bytes + 15u) & ~uint64_t{15u}; }

std::string read_text_file(const std::string &path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("beryl-metal: failed to open file: " + path);
  }
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

id<MTLBuffer> alloc_shared_zero(id<MTLDevice> dev, size_t bytes, const char *label) {
  const size_t alloc_bytes = std::max<size_t>(bytes, 16u);
  id<MTLBuffer> buf = [dev newBufferWithLength:static_cast<NSUInteger>(alloc_bytes)
                                       options:MTLResourceStorageModeShared];
  if (buf == nil || [buf contents] == nullptr) {
    throw std::runtime_error(std::string("beryl-metal: failed to allocate shared MTLBuffer for ") +
                             label);
  }
  std::memset([buf contents], 0, alloc_bytes);
  return buf;
}

id<MTLBuffer> alloc_shared_bytes(id<MTLDevice> dev, const void *data, size_t bytes,
                                 const char *label) {
  if (data == nullptr || bytes == 0u) {
    throw std::invalid_argument(std::string("beryl-metal: invalid data/size for shared MTLBuffer ") +
                                label);
  }
  id<MTLBuffer> buf = [dev newBufferWithBytes:data
                                       length:static_cast<NSUInteger>(bytes)
                                      options:MTLResourceStorageModeShared];
  if (buf == nil || [buf contents] == nullptr) {
    throw std::runtime_error(std::string("beryl-metal: failed to allocate shared MTLBuffer for ") +
                             label);
  }
  return buf;
}

id<MTLComputePipelineState> build_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib,
                                           const char *fn_name) {
  NSError *err = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
  if (!fn) {
    throw std::runtime_error(std::string("beryl-metal: missing Metal kernel function: ") + fn_name);
  }
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) {
    const std::string detail = err ? std::string([[err localizedDescription] UTF8String]) : "unknown";
    throw std::runtime_error(std::string("beryl-metal: pipeline creation failed for ") + fn_name +
                             ": " + detail);
  }
  return pso;
}

struct BrlBlockLayout {
  uint8_t op_kind = BERYL_BRL_OP_LOWRANK_SILU;
  uint16_t rank = 0;
  uint64_t mat_a_offset = 0; // LOWRANK_SILU: B [rank, hidden]; ORTHO_ROT: Q_T [rank, hidden]
  uint64_t aux_offset = 0;   // LOWRANK_SILU: b [rank]; ORTHO_ROT: M [rank, rank]
  uint64_t mat_b_offset = 0; // LOWRANK_SILU: U_T [rank, hidden]; ORTHO_ROT: unused
};

struct AsyncCbState {
  uint64_t token = 0u;
  id<MTLCommandBuffer> cb = nil;
  id<MTLBuffer> row_slots_buf = nil;
  id<MTLBuffer> is_boundary_buf = nil;
  id<MTLBuffer> route_scores_buf = nil;
  uint64_t snapshot_epoch = 0u;
  uint32_t snapshot_rows = 0u;
  uint32_t route_scores_rows = 0u;
};

// Shared between MetalRuntime::Impl and Metal completion-handler blocks so async
// completions remain safe even if the runtime is destroyed while GPU work finishes.
struct AsyncTracker {
  std::mutex mu;
  uint64_t next_token = 1u;
  uint64_t in_flight = 0u;
  std::unordered_map<uint64_t, const void *> tracked_tokens;
  std::vector<int32_t> pending_free_slots;

  id<MTLBuffer> brl_slot_latched_buf = nil;
  uint32_t max_slots = 0u;
  bool brl_has_autoroute = false;

  bool runtime_alive = true;
  std::vector<int32_t> *runtime_free_slots = nullptr;
  std::unordered_map<const void *, AsyncCbState> *runtime_cb_states = nullptr;

  void complete_token_locked(uint64_t token) {
    auto tok_it = tracked_tokens.find(token);
    if (tok_it == tracked_tokens.end()) return;
    const void *cb_key = tok_it->second;
    tracked_tokens.erase(tok_it);

    if (runtime_alive && runtime_cb_states != nullptr) {
      auto cb_it = runtime_cb_states->find(cb_key);
      if (cb_it != runtime_cb_states->end() && cb_it->second.token == token) {
        runtime_cb_states->erase(cb_it);
      }
    }
    if (in_flight > 0u) --in_flight;

    if (in_flight == 0u && !pending_free_slots.empty()) {
      const int32_t reset_val = brl_has_autoroute ? 0 : 1;
      auto *latched = (brl_slot_latched_buf != nil)
                          ? static_cast<int32_t *>([brl_slot_latched_buf contents])
                          : nullptr;
      for (int32_t slot : pending_free_slots) {
        if (latched != nullptr && slot >= 0 && static_cast<uint32_t>(slot) < max_slots) {
          latched[slot] = reset_val;
        }
        if (runtime_alive && runtime_free_slots != nullptr) {
          runtime_free_slots->push_back(slot);
        }
      }
      pending_free_slots.clear();
    }
  }

  // Reap command buffers that have already finished on GPU even if Metal's async
  // completion-handler dispatch queue has not yet invoked the block.
  void drain_completed_locked() {
    if (!runtime_alive || runtime_cb_states == nullptr || runtime_cb_states->empty()) return;
    std::vector<uint64_t> done_tokens;
    for (const auto &kv : *runtime_cb_states) {
      if (kv.second.cb != nil && [kv.second.cb status] >= MTLCommandBufferStatusCompleted) {
        done_tokens.push_back(kv.second.token);
      }
    }
    for (uint64_t tok : done_tokens) {
      complete_token_locked(tok);
    }
  }
};

struct StagedTableState {
  HostBgaTable table;

  id<MTLBuffer> bga_slab_buf = nil;
  id<MTLBuffer> bga_agg_accum_buf = nil;
  id<MTLBuffer> bga_tg_buf = nil;

  id<MTLBuffer> bop_vecs_buf = nil;
  id<MTLBuffer> bop_scores_buf = nil;
  std::vector<std::vector<uint32_t>> bop_site_probes;
  uint32_t bop_first_site = std::numeric_limits<uint32_t>::max();

  id<MTLBuffer> brl_weights_buf = nil;
  id<MTLBuffer> brl_row_slots_buf = nil;
  id<MTLBuffer> brl_is_boundary_buf = nil;
  id<MTLBuffer> brl_route_scores_buf = nil;
  id<MTLBuffer> brl_slot_latched_buf = nil;

  std::vector<int32_t> brl_site_to_route;
  std::vector<int32_t> brl_site_to_block;
  std::vector<uint64_t> brl_route_vec_offsets;
  std::vector<BrlBlockLayout> brl_block_layouts;
  uint32_t brl_first_route_site = std::numeric_limits<uint32_t>::max();
  uint32_t brl_last_route_site = std::numeric_limits<uint32_t>::max();
  std::vector<int32_t> free_slots;
};

} // namespace

struct SharedBuffer::Impl {
  id<MTLBuffer> buffer = nil;
};

SharedBuffer::~SharedBuffer() { delete impl_; }

SharedBuffer::SharedBuffer(SharedBuffer &&other) noexcept : impl_(other.impl_) {
  other.impl_ = nullptr;
}

SharedBuffer &SharedBuffer::operator=(SharedBuffer &&other) noexcept {
  if (this != &other) {
    delete impl_;
    impl_ = other.impl_;
    other.impl_ = nullptr;
  }
  return *this;
}

void *SharedBuffer::contents() const noexcept {
  return (impl_ && impl_->buffer) ? [impl_->buffer contents] : nullptr;
}

void *SharedBuffer::mtl_buffer() const noexcept {
  return (impl_ && impl_->buffer) ? (__bridge void *)impl_->buffer : nullptr;
}

uint64_t SharedBuffer::size_bytes() const noexcept {
  return (impl_ && impl_->buffer) ? static_cast<uint64_t>([impl_->buffer length]) : 0u;
}

struct MetalRuntime::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;

  id<MTLComputePipelineState> pso_bga_2048 = nil;
  id<MTLComputePipelineState> pso_bga_bf16 = nil;
  id<MTLComputePipelineState> pso_bga_f16 = nil;
  id<MTLComputePipelineState> pso_bga_f32 = nil;

  id<MTLComputePipelineState> pso_bop_f32 = nil;
  id<MTLComputePipelineState> pso_bop_f16 = nil;
  id<MTLComputePipelineState> pso_bop_bf16 = nil;

  id<MTLComputePipelineState> pso_brl_route_f32 = nil;
  id<MTLComputePipelineState> pso_brl_route_f16 = nil;
  id<MTLComputePipelineState> pso_brl_route_bf16 = nil;

  id<MTLComputePipelineState> pso_brl_silu_f32 = nil;
  id<MTLComputePipelineState> pso_brl_silu_f16 = nil;
  id<MTLComputePipelineState> pso_brl_silu_bf16 = nil;
  id<MTLComputePipelineState> pso_brl_ortho_f32 = nil;
  id<MTLComputePipelineState> pso_brl_ortho_f16 = nil;
  id<MTLComputePipelineState> pso_brl_ortho_bf16 = nil;

  uint32_t max_tokens = 16384u;
  uint32_t max_slots = 4096u;

  HostBgaTable table;

  id<MTLBuffer> bga_slab_buf = nil;
  id<MTLBuffer> bga_agg_accum_buf = nil;
  id<MTLBuffer> bga_tg_buf = nil;

  id<MTLBuffer> bop_vecs_buf = nil;
  id<MTLBuffer> bop_scores_buf = nil;
  std::vector<std::vector<uint32_t>> bop_site_probes;
  uint32_t bop_first_site = std::numeric_limits<uint32_t>::max();
  uint32_t bop_last_rows = 0u;
  std::unordered_map<std::string, beryl::common::OverthinkTrackerState> bop_trackers;

  id<MTLBuffer> brl_weights_buf = nil;
  id<MTLBuffer> brl_row_slots_buf = nil;
  id<MTLBuffer> brl_is_boundary_buf = nil;
  id<MTLBuffer> brl_route_scores_buf = nil;
  id<MTLBuffer> brl_slot_latched_buf = nil;

  std::vector<int32_t> brl_site_to_route;
  std::vector<int32_t> brl_site_to_block;
  std::vector<uint64_t> brl_route_vec_offsets;
  std::vector<BrlBlockLayout> brl_block_layouts;
  uint32_t brl_first_route_site = std::numeric_limits<uint32_t>::max();
  uint32_t brl_last_route_site = std::numeric_limits<uint32_t>::max();
  uint32_t brl_last_dirty = 0u;
  uint64_t brl_batch_epoch = 1u;

  std::unordered_map<std::string, int32_t> req_to_slot;
  std::vector<int32_t> free_slots;
  std::unordered_map<const void *, AsyncCbState> async_cb_states;
  std::shared_ptr<AsyncTracker> async_tracker;

  Impl() : async_tracker(std::make_shared<AsyncTracker>()) {
    async_tracker->runtime_free_slots = &free_slots;
    async_tracker->runtime_cb_states = &async_cb_states;
  }

  ~Impl() {
    if (async_tracker) {
      std::lock_guard<std::mutex> lk(async_tracker->mu);
      async_tracker->runtime_alive = false;
      async_tracker->runtime_free_slots = nullptr;
      async_tracker->runtime_cb_states = nullptr;
    }
  }

  id<MTLComputePipelineState> bga_pso(ActivationDtype dtype) const {
    switch (dtype) {
      case ActivationDtype::F32:
        return pso_bga_f32;
      case ActivationDtype::F16:
        return pso_bga_f16;
      case ActivationDtype::BF16:
        return (table.hidden == 2048u) ? pso_bga_2048 : pso_bga_bf16;
    }
    throw std::invalid_argument("beryl-metal: unknown ActivationDtype");
  }

  id<MTLComputePipelineState> bop_pso(ActivationDtype dtype) const {
    switch (dtype) {
      case ActivationDtype::F32:
        return pso_bop_f32;
      case ActivationDtype::F16:
        return pso_bop_f16;
      case ActivationDtype::BF16:
        return pso_bop_bf16;
    }
    throw std::invalid_argument("beryl-metal: unknown ActivationDtype");
  }

  id<MTLComputePipelineState> brl_route_pso(ActivationDtype dtype) const {
    switch (dtype) {
      case ActivationDtype::F32:
        return pso_brl_route_f32;
      case ActivationDtype::F16:
        return pso_brl_route_f16;
      case ActivationDtype::BF16:
        return pso_brl_route_bf16;
    }
    throw std::invalid_argument("beryl-metal: unknown ActivationDtype");
  }

  id<MTLComputePipelineState> brl_silu_pso(ActivationDtype dtype) const {
    switch (dtype) {
      case ActivationDtype::F32:
        return pso_brl_silu_f32;
      case ActivationDtype::F16:
        return pso_brl_silu_f16;
      case ActivationDtype::BF16:
        return pso_brl_silu_bf16;
    }
    throw std::invalid_argument("beryl-metal: unknown ActivationDtype");
  }

  id<MTLComputePipelineState> brl_ortho_pso(ActivationDtype dtype) const {
    switch (dtype) {
      case ActivationDtype::F32:
        return pso_brl_ortho_f32;
      case ActivationDtype::F16:
        return pso_brl_ortho_f16;
      case ActivationDtype::BF16:
        return pso_brl_ortho_bf16;
    }
    throw std::invalid_argument("beryl-metal: unknown ActivationDtype");
  }

  // Caller MUST hold `async_tracker->mu` and have already verified `in_flight == 0`.
  void reset_brl_slots_locked() {
    req_to_slot.clear();
    async_tracker->pending_free_slots.clear();
    free_slots.resize(max_slots);
    for (uint32_t i = 0u; i < max_slots; ++i) {
      free_slots[i] = static_cast<int32_t>(max_slots - 1u - i);
    }
    if (brl_slot_latched_buf != nil) {
      auto *latched = static_cast<int32_t *>([brl_slot_latched_buf contents]);
      // Without AutoRoute, all slots default to latched=1 so direct configure_brl_batch_slots works.
      const int32_t init_latch = table.brl.has_route_probe ? 0 : 1;
      std::fill(latched, latched + max_slots, init_latch);
    }
    if (brl_row_slots_buf != nil) {
      auto *slots = static_cast<int32_t *>([brl_row_slots_buf contents]);
      std::fill(slots, slots + max_tokens, -1);
    }
    if (brl_is_boundary_buf != nil) {
      std::memset([brl_is_boundary_buf contents], 0, max_tokens);
    }
    if (brl_route_scores_buf != nil) {
      std::memset([brl_route_scores_buf contents], 0, size_t(max_tokens) * sizeof(float));
    }
    brl_last_dirty = 0u;
    ++brl_batch_epoch;
  }

  // Caller MUST hold `async_tracker->mu`.
  int32_t alloc_or_get_slot_locked(const std::string &req_id) {
    auto it = req_to_slot.find(req_id);
    if (it != req_to_slot.end()) {
      return it->second;
    }
    if (free_slots.empty()) {
      throw std::runtime_error("beryl-metal: active BRL1 requests exceed max_slots=" +
                               std::to_string(max_slots));
    }
    const int32_t slot = free_slots.back();
    free_slots.pop_back();
    req_to_slot.emplace(req_id, slot);
    if (brl_slot_latched_buf != nil) {
      auto *latched = static_cast<int32_t *>([brl_slot_latched_buf contents]);
      latched[slot] = table.brl.has_route_probe ? 0 : 1;
    }
    return slot;
  }

  // Caller MUST hold `async_tracker->mu`.
  AsyncCbState &register_async_cb_locked(id<MTLCommandBuffer> cb) {
    const void *cb_key = (__bridge const void *)cb;
    auto it = async_cb_states.find(cb_key);
    if (it != async_cb_states.end() && it->second.cb == cb) {
      return it->second;
    }
    const uint64_t token = async_tracker->next_token++;
    async_tracker->tracked_tokens.emplace(token, cb_key);
    ++async_tracker->in_flight;
    AsyncCbState st{};
    st.token = token;
    st.cb = cb;
    auto &ref = (async_cb_states[cb_key] = std::move(st));
    std::shared_ptr<AsyncTracker> tracker = async_tracker;
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
      std::lock_guard<std::mutex> lk(tracker->mu);
      tracker->complete_token_locked(token);
    }];
    return ref;
  }

  void encode_bop(id<MTLCommandBuffer> cb, id<MTLBuffer> branch, uint64_t branch_offset,
                  uint32_t rows, uint32_t site, ActivationDtype dtype, bool external_cb) {
    if (!table.has_bop || rows == 0u || site >= bop_site_probes.size()) return;
    const auto &probes = bop_site_probes[site];
    if (probes.empty()) return;
    if (rows > max_tokens) {
      throw std::runtime_error("beryl-metal: BOP1 rows exceed max_tokens");
    }
    if (external_cb) {
      std::lock_guard<std::mutex> lk(async_tracker->mu);
      async_tracker->drain_completed_locked();
      (void)register_async_cb_locked(cb);
    }

    id<MTLComputePipelineState> pso = bop_pso(dtype);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    for (size_t k = 0u; k < probes.size(); ++k) {
      const uint32_t pi = probes[k];
      const auto &sp = table.bop.specs[pi];
      const bool is_first = (site == bop_first_site && k == 0u);
      BerylBopSiteParams params{};
      params.rows = rows;
      params.hidden = table.hidden;
      params.is_first = is_first ? 1u : 0u;
      params.reserved = 0u;
      params.mu = sp.mu;
      params.inv_sd = sp.inv_sd;
      params.pad0 = 0.0f;
      params.pad1 = 0.0f;

      const uint64_t vec_off = uint64_t(pi) * uint64_t(table.hidden) * sizeof(float);
      [enc setBuffer:branch offset:branch_offset atIndex:0];
      [enc setBuffer:bop_vecs_buf offset:vec_off atIndex:1];
      [enc setBuffer:bop_scores_buf offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(BERYL_BGA_ROW_THREADS, 1, 1)];
    }
    [enc endEncoding];
    bop_last_rows = rows;
  }

  void encode_bga(id<MTLCommandBuffer> cb, id<MTLBuffer> branch, uint64_t branch_offset,
                  uint32_t rows, uint32_t site, ActivationDtype dtype,
                  const uint8_t *token_gate, bool external_cb) {
    if (!table.bga_site_active(site) || rows == 0u) return;
    if ((table.has_agg_gates || token_gate != nullptr) && rows > max_tokens) {
      throw std::runtime_error("beryl-metal: BGA rows exceed max_tokens");
    }

    const bool use_tg = (token_gate != nullptr);
    id<MTLBuffer> tmp_tg = nil;
    if (external_cb) {
      if (use_tg && rows > 4096u) {
        if (![cb retainedReferences]) {
          throw std::runtime_error(
              "beryl-metal: external unretained MTLCommandBuffer cannot retain temporary "
              "token_gate buffer (rows > 4096)");
        }
        tmp_tg = alloc_shared_bytes(device, token_gate, rows, "async bga token_gate");
      }
      std::lock_guard<std::mutex> lk(async_tracker->mu);
      async_tracker->drain_completed_locked();
      (void)register_async_cb_locked(cb);
    }

    BerylBgaParams params = table.make_dispatch_params(rows, site, use_tg);

    id<MTLComputePipelineState> pso = bga_pso(dtype);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:branch offset:branch_offset atIndex:0];
    [enc setBuffer:bga_slab_buf offset:table.params4_offset atIndex:1];
    [enc setBuffer:bga_slab_buf offset:table.dir_offset atIndex:2];
    [enc setBuffer:bga_slab_buf offset:table.det_offset atIndex:3];
    if (use_tg) {
      if (external_cb) {
        if (rows <= 4096u) {
          [enc setBytes:token_gate length:rows atIndex:4];
        } else {
          [enc setBuffer:tmp_tg offset:0 atIndex:4];
        }
      } else {
        std::memcpy([bga_tg_buf contents], token_gate, rows);
        [enc setBuffer:bga_tg_buf offset:0 atIndex:4];
      }
    } else {
      [enc setBuffer:bga_tg_buf offset:0 atIndex:4];
    }
    [enc setBytes:&params length:sizeof(params) atIndex:5];
    [enc setBuffer:bga_slab_buf offset:table.agg_cfg_offset atIndex:6];
    [enc setBuffer:bga_agg_accum_buf offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(BERYL_BGA_ROW_THREADS, 1, 1)];
    [enc endEncoding];
  }

  void encode_brl(id<MTLCommandBuffer> cb, id<MTLBuffer> branch, uint64_t branch_offset,
                  uint32_t rows, uint32_t site, ActivationDtype dtype, bool external_cb) {
    if (!table.has_brl || rows == 0u || site >= brl_site_to_route.size()) return;
    const int32_t r_idx = brl_site_to_route[site];
    const int32_t b_idx = brl_site_to_block[site];
    if (r_idx < 0 && b_idx < 0) return;
    if (rows > max_tokens) {
      throw std::runtime_error("beryl-metal: BRL1 rows exceed max_tokens");
    }

    id<MTLBuffer> row_slots_use = brl_row_slots_buf;
    id<MTLBuffer> is_bnd_use = brl_is_boundary_buf;
    id<MTLBuffer> route_scores_use = brl_route_scores_buf;

    if (external_cb) {
      if (![cb retainedReferences]) {
        throw std::runtime_error(
            "beryl-metal: external unretained MTLCommandBuffer cannot retain per-dispatch "
            "BRL1 snapshot buffers");
      }
      std::lock_guard<std::mutex> lk(async_tracker->mu);
      async_tracker->drain_completed_locked();

      const void *cb_key = (__bridge const void *)cb;
      auto existing_it = async_cb_states.find(cb_key);
      const AsyncCbState *existing =
          (existing_it != async_cb_states.end() && existing_it->second.cb == cb)
              ? &existing_it->second
              : nullptr;

      const bool need_snapshot =
          (existing == nullptr || existing->row_slots_buf == nil ||
           existing->snapshot_epoch != brl_batch_epoch || existing->snapshot_rows < rows);
      bool need_route_buf = false;
      if (r_idx >= 0) {
        if (existing == nullptr || existing->route_scores_buf == nil ||
            site == brl_first_route_site) {
          need_route_buf = true;
        } else if (existing->route_scores_rows < rows) {
          throw std::runtime_error(
              "beryl-metal: async BRL1 route rows exceeded first-route allocation on same "
              "command buffer");
        }
      }

      // Allocate any required per-dispatch snapshot buffers BEFORE registering `cb` as in-flight
      // so an allocation failure never leaks `in_flight`.
      id<MTLBuffer> new_row_slots = nil;
      id<MTLBuffer> new_is_bnd = nil;
      id<MTLBuffer> new_route_scores = nil;
      if (need_snapshot) {
        new_row_slots = alloc_shared_bytes(device, [brl_row_slots_buf contents],
                                           size_t(rows) * sizeof(int32_t),
                                           "async brl_row_slots snapshot");
        new_is_bnd = alloc_shared_bytes(device, [brl_is_boundary_buf contents],
                                        size_t(rows) * sizeof(uint8_t),
                                        "async brl_is_boundary snapshot");
      }
      if (need_route_buf) {
        new_route_scores = alloc_shared_zero(device, size_t(rows) * sizeof(float),
                                             "async brl_route_scores");
      }

      AsyncCbState &cbs = register_async_cb_locked(cb);
      if (need_snapshot) {
        cbs.row_slots_buf = new_row_slots;
        cbs.is_boundary_buf = new_is_bnd;
        cbs.snapshot_epoch = brl_batch_epoch;
        cbs.snapshot_rows = rows;
      }
      if (need_route_buf) {
        cbs.route_scores_buf = new_route_scores;
        cbs.route_scores_rows = rows;
      }

      row_slots_use = cbs.row_slots_buf;
      is_bnd_use = cbs.is_boundary_buf;
      route_scores_use = cbs.route_scores_buf;
    }

    if (r_idx >= 0) {
      const auto &rp = table.brl.route_probe;
      BerylBrlRouteParams params{};
      params.rows = rows;
      params.hidden = table.hidden;
      params.is_first_route = (site == brl_first_route_site) ? 1u : 0u;
      params.is_last_route = (site == brl_last_route_site) ? 1u : 0u;
      params.mu = rp.mus[static_cast<size_t>(r_idx)];
      params.inv_sd = rp.inv_sds[static_cast<size_t>(r_idx)];
      params.thresh = rp.thresh;
      params.max_slots = max_slots;

      id<MTLComputePipelineState> pso = brl_route_pso(dtype);
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBuffer:branch offset:branch_offset atIndex:0];
      [enc setBuffer:brl_weights_buf offset:brl_route_vec_offsets[static_cast<size_t>(r_idx)] atIndex:1];
      [enc setBuffer:row_slots_use offset:0 atIndex:2];
      [enc setBuffer:is_bnd_use offset:0 atIndex:3];
      [enc setBuffer:route_scores_use offset:0 atIndex:4];
      [enc setBuffer:brl_slot_latched_buf offset:0 atIndex:5];
      [enc setBytes:&params length:sizeof(params) atIndex:6];
      [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(BERYL_BGA_ROW_THREADS, 1, 1)];
      [enc endEncoding];
    }

    if (b_idx >= 0) {
      const auto &lay = brl_block_layouts[static_cast<size_t>(b_idx)];
      BerylBrlBlockParams params{};
      params.rows = rows;
      params.hidden = table.hidden;
      params.rank = lay.rank;
      params.max_slots = max_slots;

      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      if (lay.op_kind == BERYL_BRL_OP_LOWRANK_SILU) {
        [enc setComputePipelineState:brl_silu_pso(dtype)];
        [enc setBuffer:branch offset:branch_offset atIndex:0];
        [enc setBuffer:brl_weights_buf offset:lay.mat_a_offset atIndex:1];
        [enc setBuffer:brl_weights_buf offset:lay.aux_offset atIndex:2];
        [enc setBuffer:brl_weights_buf offset:lay.mat_b_offset atIndex:3];
        [enc setBuffer:row_slots_use offset:0 atIndex:4];
        [enc setBuffer:brl_slot_latched_buf offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];
      } else {
        [enc setComputePipelineState:brl_ortho_pso(dtype)];
        [enc setBuffer:branch offset:branch_offset atIndex:0];
        [enc setBuffer:brl_weights_buf offset:lay.mat_a_offset atIndex:1];
        [enc setBuffer:brl_weights_buf offset:lay.aux_offset atIndex:2];
        [enc setBuffer:row_slots_use offset:0 atIndex:3];
        [enc setBuffer:brl_slot_latched_buf offset:0 atIndex:4];
        [enc setBytes:&params length:sizeof(params) atIndex:5];
      }
      [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(BERYL_BGA_ROW_THREADS, 1, 1)];
      [enc endEncoding];
    }
  }

  template <typename Fn>
  void execute(void *ext_cb, Fn &&fn) {
    @autoreleasepool {
      if (ext_cb != nullptr) {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)ext_cb;
        fn(cb, true);
        return;
      }
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      if (!cb) {
        throw std::runtime_error("beryl-metal: failed to create MTLCommandBuffer");
      }
      fn(cb, false);
      [cb commit];
      [cb waitUntilCompleted];
      if ([cb status] != MTLCommandBufferStatusCompleted) {
        std::string msg = "beryl-metal: command buffer failed";
        if ([cb error] != nil) {
          msg += ": ";
          msg += [[[cb error] localizedDescription] UTF8String];
        }
        throw std::runtime_error(msg);
      }
    }
  }
};

MetalRuntime::MetalRuntime(const MetalRuntimeConfig &config) : impl_(std::make_unique<Impl>()) {
  @autoreleasepool {
    impl_->max_tokens = std::max<uint32_t>(1u, config.max_tokens);
    impl_->max_slots = std::max<uint32_t>(1u, config.max_slots);

    impl_->device = config.mtl_device
                        ? (__bridge id<MTLDevice>)config.mtl_device
                        : MTLCreateSystemDefaultDevice();
    if (!impl_->device) {
      throw std::runtime_error("beryl-metal: no Apple Metal GPU device available");
    }

    impl_->queue = config.mtl_command_queue
                       ? (__bridge id<MTLCommandQueue>)config.mtl_command_queue
                       : [impl_->device newCommandQueue];
    if (!impl_->queue) {
      throw std::runtime_error("beryl-metal: failed to create MTLCommandQueue");
    }

    NSError *err = nil;
    if (!config.metallib_path.empty()) {
      NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:config.metallib_path.c_str()]];
      impl_->library = [impl_->device newLibraryWithURL:url error:&err];
      if (!impl_->library) {
        const std::string detail = err ? std::string([[err localizedDescription] UTF8String]) : "unknown";
        throw std::runtime_error("beryl-metal: failed to load metallib: " + detail);
      }
    } else {
      std::string msl_source;
      if (!config.shader_path.empty()) {
        std::string inc_dir = config.include_dir;
        if (inc_dir.empty()) {
          inc_dir = (std::filesystem::path(config.shader_path).parent_path().parent_path() / "include")
                        .string();
        }
        const std::string abi = read_text_file(inc_dir + "/beryl_metal/bga_abi.h");
        msl_source = read_text_file(config.shader_path);
        const std::string inc = "#include \"beryl_metal/bga_abi.h\"";
        const auto pos = msl_source.find(inc);
        if (pos == std::string::npos) {
          throw std::runtime_error("beryl-metal: ABI include directive not found in shader source");
        }
        msl_source.replace(pos, inc.size(), abi);
      } else {
        msl_source = detail::kEmbeddedBerylMsl;
      }

      MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
      opts.languageVersion = MTLLanguageVersion3_1;
      // Enforce IEEE-754 safe math so signed-zero (-0.0) and zero-delta guards are never relaxed.
      if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeSafe;
      } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
      }
      impl_->library = [impl_->device
          newLibraryWithSource:[NSString stringWithUTF8String:msl_source.c_str()]
                       options:opts
                         error:&err];
      if (!impl_->library) {
        const std::string detail = err ? std::string([[err localizedDescription] UTF8String]) : "unknown";
        throw std::runtime_error("beryl-metal: MSL 3.1 compilation failed: " + detail);
      }
    }

    impl_->pso_bga_2048 = build_pipeline(impl_->device, impl_->library, "beryl_bga_apply_2048");
    impl_->pso_bga_bf16 = build_pipeline(impl_->device, impl_->library, "beryl_bga_apply_generic");
    impl_->pso_bga_f16 = build_pipeline(impl_->device, impl_->library, "beryl_bga_apply_f16_generic");
    impl_->pso_bga_f32 = build_pipeline(impl_->device, impl_->library, "beryl_bga_apply_f32_generic");

    impl_->pso_bop_f32 = build_pipeline(impl_->device, impl_->library, "beryl_bop_observe_f32");
    impl_->pso_bop_f16 = build_pipeline(impl_->device, impl_->library, "beryl_bop_observe_f16");
    impl_->pso_bop_bf16 = build_pipeline(impl_->device, impl_->library, "beryl_bop_observe_bf16");

    impl_->pso_brl_route_f32 = build_pipeline(impl_->device, impl_->library, "beryl_brl_route_f32");
    impl_->pso_brl_route_f16 = build_pipeline(impl_->device, impl_->library, "beryl_brl_route_f16");
    impl_->pso_brl_route_bf16 = build_pipeline(impl_->device, impl_->library, "beryl_brl_route_bf16");

    impl_->pso_brl_silu_f32 = build_pipeline(impl_->device, impl_->library, "beryl_brl_silu_f32");
    impl_->pso_brl_silu_f16 = build_pipeline(impl_->device, impl_->library, "beryl_brl_silu_f16");
    impl_->pso_brl_silu_bf16 = build_pipeline(impl_->device, impl_->library, "beryl_brl_silu_bf16");

    impl_->pso_brl_ortho_f32 = build_pipeline(impl_->device, impl_->library, "beryl_brl_orthorot_f32");
    impl_->pso_brl_ortho_f16 = build_pipeline(impl_->device, impl_->library, "beryl_brl_orthorot_f16");
    impl_->pso_brl_ortho_bf16 = build_pipeline(impl_->device, impl_->library, "beryl_brl_orthorot_bf16");
  }
}

MetalRuntime::~MetalRuntime() = default;
MetalRuntime::MetalRuntime(MetalRuntime &&) noexcept = default;
MetalRuntime &MetalRuntime::operator=(MetalRuntime &&) noexcept = default;

std::string MetalRuntime::device_name() const {
  @autoreleasepool {
    return std::string([[impl_->device name] UTF8String]);
  }
}

void *MetalRuntime::mtl_device() const noexcept { return (__bridge void *)impl_->device; }

void *MetalRuntime::mtl_command_queue() const noexcept { return (__bridge void *)impl_->queue; }

SharedBuffer MetalRuntime::allocate_shared_buffer(uint64_t bytes) const {
  if (bytes == 0u) {
    throw std::invalid_argument("beryl-metal: cannot allocate 0-byte MTLBuffer");
  }
  @autoreleasepool {
    id<MTLBuffer> buf = [impl_->device newBufferWithLength:static_cast<NSUInteger>(bytes)
                                                   options:MTLResourceStorageModeShared];
    if (buf == nil || [buf contents] == nullptr) {
      throw std::runtime_error("beryl-metal: failed to allocate shared MTLBuffer");
    }
    SharedBuffer out;
    out.impl_ = new SharedBuffer::Impl{buf};
    return out;
  }
}

SharedBuffer MetalRuntime::allocate_shared_buffer(const void *data, uint64_t bytes) const {
  if (bytes == 0u || data == nullptr) {
    throw std::invalid_argument("beryl-metal: invalid data/size for shared MTLBuffer");
  }
  @autoreleasepool {
    id<MTLBuffer> buf = alloc_shared_bytes(impl_->device, data, static_cast<size_t>(bytes),
                                           "caller buffer");
    SharedBuffer out;
    out.impl_ = new SharedBuffer::Impl{buf};
    return out;
  }
}

void MetalRuntime::load_table(const HostBgaTable &table) {
  @autoreleasepool {
    {
      std::lock_guard<std::mutex> lk(impl_->async_tracker->mu);
      impl_->async_tracker->drain_completed_locked();
      if (impl_->async_tracker->in_flight > 0u) {
        throw std::runtime_error(
            "beryl-metal: cannot load_table while async Metal command buffers are in flight");
      }
    }

    if (table.layers == 0u || table.hidden == 0u) {
      throw std::invalid_argument("beryl-metal: invalid HostBgaTable geometry");
    }
    if (table.has_residual && table.packed_storage.empty()) {
      throw std::invalid_argument("beryl-metal: has_residual is true but packed_storage is empty");
    }
    if (table.has_bop && table.bop.vecs.empty()) {
      throw std::invalid_argument("beryl-metal: has_bop is true but probe vectors are empty");
    }
    if (table.has_brl) {
      for (const auto &blk : table.brl.blocks) {
        if (blk.rank == 0u || blk.rank > BERYL_BRL_MAX_RANK) {
          throw std::runtime_error("beryl-metal: BRL1 block rank exceeds BERYL_BRL_MAX_RANK");
        }
        if (blk.op_kind == BERYL_BRL_OP_ORTHO_ROT && blk.rank < 2u) {
          throw std::runtime_error("beryl-metal: BRL1 ORTHO_ROT requires rank >= 2");
        }
      }
    }

    // Stage all allocations into a local struct with strict nil checks before atomic publish.
    StagedTableState staged;
    staged.table = table;
    const size_t n_sites = static_cast<size_t>(table.layers) * 2u;

    if (table.has_residual) {
      staged.bga_slab_buf = alloc_shared_bytes(impl_->device, table.packed_storage.data(),
                                               table.packed_storage.size(), "bga_slab");
      const size_t agg_bytes =
          size_t(impl_->max_tokens) * size_t(std::max<uint32_t>(1u, table.axes)) * sizeof(float);
      staged.bga_agg_accum_buf = alloc_shared_zero(impl_->device, agg_bytes, "bga_agg_accum");
      staged.bga_tg_buf = alloc_shared_zero(impl_->device, impl_->max_tokens, "bga_token_gate");
    }

    if (table.has_bop) {
      const size_t vec_bytes = table.bop.vecs.size() * sizeof(float);
      staged.bop_vecs_buf =
          alloc_shared_bytes(impl_->device, table.bop.vecs.data(), vec_bytes, "bop_vecs");
      staged.bop_scores_buf =
          alloc_shared_zero(impl_->device, size_t(impl_->max_tokens) * sizeof(float), "bop_scores");
      staged.bop_site_probes.assign(n_sites, {});
      for (uint32_t i = 0u; i < table.bop.specs.size(); ++i) {
        const uint32_t s = table.bop.specs[i].site();
        if (s < n_sites) {
          staged.bop_site_probes[s].push_back(i);
          staged.bop_first_site = std::min(staged.bop_first_site, s);
        }
      }
    }

    if (table.has_brl) {
      staged.brl_site_to_route.assign(n_sites, -1);
      staged.brl_site_to_block.assign(n_sites, -1);

      uint64_t total_bytes = 0u;
      if (table.brl.has_route_probe) {
        const auto &rp = table.brl.route_probe;
        staged.brl_first_route_site = rp.sites.front();
        staged.brl_last_route_site = rp.sites.back();
        staged.brl_route_vec_offsets.resize(rp.sites.size(), 0u);
        const uint64_t row_bytes = uint64_t(table.hidden) * sizeof(float);
        for (size_t i = 0u; i < rp.sites.size(); ++i) {
          staged.brl_site_to_route[rp.sites[i]] = static_cast<int32_t>(i);
          staged.brl_route_vec_offsets[i] = total_bytes;
          total_bytes = align16(total_bytes + row_bytes);
        }
      }

      staged.brl_block_layouts.resize(table.brl.blocks.size());
      for (size_t i = 0u; i < table.brl.blocks.size(); ++i) {
        const auto &blk = table.brl.blocks[i];
        staged.brl_site_to_block[blk.site] = static_cast<int32_t>(i);
        BrlBlockLayout lay{};
        lay.op_kind = blk.op_kind;
        lay.rank = blk.rank;

        lay.mat_a_offset = total_bytes;
        total_bytes = align16(total_bytes + uint64_t(blk.mat_a.size()) * sizeof(float));

        lay.aux_offset = total_bytes;
        total_bytes = align16(total_bytes + uint64_t(blk.aux.size()) * sizeof(float));

        if (blk.op_kind == BERYL_BRL_OP_LOWRANK_SILU) {
          lay.mat_b_offset = total_bytes;
          total_bytes = align16(total_bytes + uint64_t(blk.mat_b.size()) * sizeof(float));
        }
        staged.brl_block_layouts[i] = lay;
      }

      std::vector<uint8_t> brl_slab(static_cast<size_t>(std::max<uint64_t>(total_bytes, 16u)), 0u);
      if (table.brl.has_route_probe) {
        const auto &rp = table.brl.route_probe;
        const size_t row_bytes = size_t(table.hidden) * sizeof(float);
        for (size_t i = 0u; i < rp.sites.size(); ++i) {
          std::memcpy(brl_slab.data() + staged.brl_route_vec_offsets[i],
                      rp.vecs.data() + i * size_t(table.hidden), row_bytes);
        }
      }
      for (size_t i = 0u; i < table.brl.blocks.size(); ++i) {
        const auto &blk = table.brl.blocks[i];
        const auto &lay = staged.brl_block_layouts[i];
        std::memcpy(brl_slab.data() + lay.mat_a_offset, blk.mat_a.data(),
                    blk.mat_a.size() * sizeof(float));
        std::memcpy(brl_slab.data() + lay.aux_offset, blk.aux.data(),
                    blk.aux.size() * sizeof(float));
        if (blk.op_kind == BERYL_BRL_OP_LOWRANK_SILU) {
          std::memcpy(brl_slab.data() + lay.mat_b_offset, blk.mat_b.data(),
                      blk.mat_b.size() * sizeof(float));
        }
      }

      staged.brl_weights_buf =
          alloc_shared_bytes(impl_->device, brl_slab.data(), brl_slab.size(), "brl_weights");
      staged.brl_row_slots_buf = alloc_shared_zero(
          impl_->device, size_t(impl_->max_tokens) * sizeof(int32_t), "brl_row_slots");
      staged.brl_is_boundary_buf =
          alloc_shared_zero(impl_->device, impl_->max_tokens, "brl_is_boundary");
      staged.brl_route_scores_buf = alloc_shared_zero(
          impl_->device, size_t(impl_->max_tokens) * sizeof(float), "brl_route_scores");
      staged.brl_slot_latched_buf = alloc_shared_zero(
          impl_->device, size_t(impl_->max_slots) * sizeof(int32_t), "brl_slot_latched");

      auto *slots = static_cast<int32_t *>([staged.brl_row_slots_buf contents]);
      std::fill(slots, slots + impl_->max_tokens, -1);

      auto *latched = static_cast<int32_t *>([staged.brl_slot_latched_buf contents]);
      const int32_t init_latch = table.brl.has_route_probe ? 0 : 1;
      std::fill(latched, latched + impl_->max_slots, init_latch);

      staged.free_slots.resize(impl_->max_slots);
      for (uint32_t i = 0u; i < impl_->max_slots; ++i) {
        staged.free_slots[i] = static_cast<int32_t>(impl_->max_slots - 1u - i);
      }
    }

    // Atomic publish: no allocations or throwing operations remain below this point.
    std::lock_guard<std::mutex> lk(impl_->async_tracker->mu);
    impl_->async_tracker->drain_completed_locked();
    if (impl_->async_tracker->in_flight > 0u) {
      throw std::runtime_error(
          "beryl-metal: cannot load_table while async Metal command buffers are in flight");
    }

    impl_->table = std::move(staged.table);
    impl_->bga_slab_buf = staged.bga_slab_buf;
    impl_->bga_agg_accum_buf = staged.bga_agg_accum_buf;
    impl_->bga_tg_buf = staged.bga_tg_buf;

    impl_->bop_vecs_buf = staged.bop_vecs_buf;
    impl_->bop_scores_buf = staged.bop_scores_buf;
    impl_->bop_site_probes = std::move(staged.bop_site_probes);
    impl_->bop_first_site = staged.bop_first_site;
    impl_->bop_last_rows = 0u;
    impl_->bop_trackers.clear();

    impl_->brl_weights_buf = staged.brl_weights_buf;
    impl_->brl_row_slots_buf = staged.brl_row_slots_buf;
    impl_->brl_is_boundary_buf = staged.brl_is_boundary_buf;
    impl_->brl_route_scores_buf = staged.brl_route_scores_buf;
    impl_->brl_slot_latched_buf = staged.brl_slot_latched_buf;
    impl_->brl_site_to_route = std::move(staged.brl_site_to_route);
    impl_->brl_site_to_block = std::move(staged.brl_site_to_block);
    impl_->brl_route_vec_offsets = std::move(staged.brl_route_vec_offsets);
    impl_->brl_block_layouts = std::move(staged.brl_block_layouts);
    impl_->brl_first_route_site = staged.brl_first_route_site;
    impl_->brl_last_route_site = staged.brl_last_route_site;
    impl_->brl_last_dirty = 0u;
    ++impl_->brl_batch_epoch;

    impl_->req_to_slot.clear();
    impl_->free_slots = std::move(staged.free_slots);
    impl_->async_tracker->pending_free_slots.clear();
    impl_->async_tracker->brl_slot_latched_buf = impl_->brl_slot_latched_buf;
    impl_->async_tracker->max_slots = impl_->max_slots;
    impl_->async_tracker->brl_has_autoroute =
        impl_->table.has_brl && impl_->table.brl.has_route_probe;
  }
}

void MetalRuntime::load_bga_file(const std::string &path, uint32_t expected_layers,
                                 uint32_t expected_hidden) {
  load_table(beryl::metal::load_bga_file(path, expected_layers, expected_hidden));
}

const HostBgaTable &MetalRuntime::table() const noexcept { return impl_->table; }

bool MetalRuntime::has_residual() const noexcept { return impl_->table.has_residual; }

bool MetalRuntime::has_bop() const noexcept { return impl_->table.has_bop; }

bool MetalRuntime::has_brl() const noexcept { return impl_->table.has_brl; }

bool MetalRuntime::site_active(uint32_t site) const noexcept {
  return impl_->table.site_active(site);
}

void MetalRuntime::reset_bga_agg() {
  if (impl_->bga_agg_accum_buf != nil) {
    std::memset([impl_->bga_agg_accum_buf contents], 0, [impl_->bga_agg_accum_buf length]);
  }
}

void MetalRuntime::apply_bga(void *branch_mtl_buffer, uint64_t branch_offset, uint32_t rows,
                             uint32_t site, ActivationDtype dtype, const uint8_t *token_gate,
                             void *command_buffer) {
  if (!impl_->table.bga_site_active(site) || rows == 0u) return;
  if (branch_mtl_buffer == nullptr) {
    throw std::invalid_argument("beryl-metal: branch_mtl_buffer must not be null");
  }
  id<MTLBuffer> branch = (__bridge id<MTLBuffer>)branch_mtl_buffer;
  impl_->execute(command_buffer, [&](id<MTLCommandBuffer> cb, bool ext_cb) {
    impl_->encode_bga(cb, branch, branch_offset, rows, site, dtype, token_gate, ext_cb);
  });
}

void MetalRuntime::observe_bop(const void *branch_mtl_buffer, uint64_t branch_offset,
                               uint32_t rows, uint32_t site, ActivationDtype dtype,
                               void *command_buffer) {
  if (!impl_->table.has_bop || rows == 0u || site >= impl_->bop_site_probes.size() ||
      impl_->bop_site_probes[site].empty()) {
    return;
  }
  if (branch_mtl_buffer == nullptr) {
    throw std::invalid_argument("beryl-metal: branch_mtl_buffer must not be null");
  }
  id<MTLBuffer> branch = (__bridge id<MTLBuffer>)const_cast<void *>(branch_mtl_buffer);
  impl_->execute(command_buffer, [&](id<MTLCommandBuffer> cb, bool ext_cb) {
    impl_->encode_bop(cb, branch, branch_offset, rows, site, dtype, ext_cb);
  });
}

const float *MetalRuntime::bop_scores() const noexcept {
  return (impl_->bop_scores_buf != nil)
             ? static_cast<const float *>([impl_->bop_scores_buf contents])
             : nullptr;
}

uint32_t MetalRuntime::bop_last_rows() const noexcept { return impl_->bop_last_rows; }

std::vector<float> MetalRuntime::step_bop_logits(float *logits, uint32_t rows, uint32_t vocab_size,
                                                 int32_t think_end_id,
                                                 const std::vector<std::string> &req_ids,
                                                 const std::vector<uint8_t> &in_think) {
  std::vector<float> biases(rows, 0.0f);
  if (!impl_->table.has_bop || rows == 0u) return biases;
  if (req_ids.size() != rows || in_think.size() != rows) {
    throw std::invalid_argument("beryl-metal: step_bop_logits req_ids/in_think size mismatch");
  }
  if (rows > impl_->max_tokens) {
    throw std::runtime_error("beryl-metal: step_bop_logits rows exceed max_tokens");
  }
  const float *scores = bop_scores();
  if (scores == nullptr) return biases;

  for (uint32_t r = 0u; r < rows; ++r) {
    if (req_ids[r].empty() || in_think[r] == 0u) continue;
    auto &tracker = impl_->bop_trackers[req_ids[r]];
    const float bias = tracker.step(scores[r], impl_->table.bop.cfg);
    biases[r] = bias;
    if (bias != 0.0f && logits != nullptr && think_end_id >= 0 &&
        static_cast<uint32_t>(think_end_id) < vocab_size) {
      logits[size_t(r) * size_t(vocab_size) + size_t(think_end_id)] += bias;
    }
  }
  return biases;
}

float MetalRuntime::step_bop_logits(float *logits, uint32_t vocab_size, int32_t think_end_id,
                                    beryl::common::OverthinkTrackerState &tracker, bool in_think,
                                    float z_score) const {
  if (!impl_->table.has_bop || !in_think) return 0.0f;
  const float bias = tracker.step(z_score, impl_->table.bop.cfg);
  if (bias != 0.0f && logits != nullptr && think_end_id >= 0 &&
      static_cast<uint32_t>(think_end_id) < vocab_size) {
    logits[static_cast<size_t>(think_end_id)] += bias;
  }
  return bias;
}

const beryl::common::OverthinkTrackerState *
MetalRuntime::find_bop_tracker(const std::string &req_id) const noexcept {
  auto it = impl_->bop_trackers.find(req_id);
  return (it != impl_->bop_trackers.end()) ? &it->second : nullptr;
}

std::vector<int32_t>
MetalRuntime::configure_brl_batch(const std::vector<std::string> &row_req_ids,
                                  const std::vector<uint8_t> &row_is_boundary) {
  if (row_req_ids.size() != row_is_boundary.size()) {
    throw std::invalid_argument(
        "beryl-metal: configure_brl_batch row_req_ids and row_is_boundary size mismatch");
  }
  const uint32_t n = static_cast<uint32_t>(row_req_ids.size());
  if (n > impl_->max_tokens) {
    throw std::runtime_error("beryl-metal: configure_brl_batch rows exceed max_tokens");
  }
  std::vector<int32_t> assigned(n, -1);
  if (!impl_->table.has_brl) return assigned;

  std::lock_guard<std::mutex> lk(impl_->async_tracker->mu);
  impl_->async_tracker->drain_completed_locked();

  // Validate duplicate boundaries and slot capacity BEFORE mutating any state.
  std::unordered_set<std::string> seen_bnd_reqs;
  std::unordered_set<std::string> new_reqs;
  for (uint32_t i = 0u; i < n; ++i) {
    const std::string &rid = row_req_ids[i];
    if (rid.empty()) continue;
    if (row_is_boundary[i] != 0u && !seen_bnd_reqs.insert(rid).second) {
      throw std::invalid_argument(
          "beryl-metal: duplicate BRL1 prompt boundary for the same request/slot in one batch");
    }
    if (impl_->req_to_slot.find(rid) == impl_->req_to_slot.end()) {
      new_reqs.insert(rid);
    }
  }
  if (new_reqs.size() > impl_->free_slots.size()) {
    throw std::runtime_error("beryl-metal: active BRL1 requests exceed max_slots=" +
                             std::to_string(impl_->max_slots));
  }

  auto *slots = static_cast<int32_t *>([impl_->brl_row_slots_buf contents]);
  auto *bnds = static_cast<uint8_t *>([impl_->brl_is_boundary_buf contents]);
  const uint32_t clear_to = std::min(std::max(n, impl_->brl_last_dirty), impl_->max_tokens);
  for (uint32_t i = 0u; i < clear_to; ++i) {
    slots[i] = -1;
    bnds[i] = 0u;
  }
  for (uint32_t i = 0u; i < n; ++i) {
    if (!row_req_ids[i].empty()) {
      const int32_t slot = impl_->alloc_or_get_slot_locked(row_req_ids[i]);
      slots[i] = slot;
      bnds[i] = row_is_boundary[i] ? 1u : 0u;
      assigned[i] = slot;
    }
  }
  impl_->brl_last_dirty = n;
  ++impl_->brl_batch_epoch;
  return assigned;
}

void MetalRuntime::configure_brl_batch_slots(const int32_t *row_slots,
                                             const uint8_t *row_is_boundary, uint32_t rows) {
  if (!impl_->table.has_brl) return;
  if (rows > impl_->max_tokens) {
    throw std::runtime_error("beryl-metal: configure_brl_batch_slots rows exceed max_tokens");
  }

  // Validate slot bounds and duplicate boundaries BEFORE mutating device buffers.
  if (rows > 0u && row_slots != nullptr) {
    std::unordered_set<int32_t> seen_bnd_slots;
    for (uint32_t i = 0u; i < rows; ++i) {
      const int32_t s = row_slots[i];
      if (s < 0) continue;
      if (static_cast<uint32_t>(s) >= impl_->max_slots) {
        throw std::out_of_range("beryl-metal: BRL1 slot index exceeds max_slots");
      }
      if (row_is_boundary != nullptr && row_is_boundary[i] != 0u) {
        if (!seen_bnd_slots.insert(s).second) {
          throw std::invalid_argument(
              "beryl-metal: duplicate BRL1 prompt boundary for the same slot in one batch");
        }
      }
    }
  }

  std::lock_guard<std::mutex> lk(impl_->async_tracker->mu);
  impl_->async_tracker->drain_completed_locked();

  auto *slots = static_cast<int32_t *>([impl_->brl_row_slots_buf contents]);
  auto *bnds = static_cast<uint8_t *>([impl_->brl_is_boundary_buf contents]);
  const uint32_t clear_to = std::min(std::max(rows, impl_->brl_last_dirty), impl_->max_tokens);
  for (uint32_t i = 0u; i < clear_to; ++i) {
    slots[i] = -1;
    bnds[i] = 0u;
  }
  if (rows > 0u && row_slots != nullptr) {
    std::memcpy(slots, row_slots, size_t(rows) * sizeof(int32_t));
    if (row_is_boundary != nullptr) {
      for (uint32_t i = 0u; i < rows; ++i) {
        bnds[i] = (row_slots[i] >= 0 && row_is_boundary[i] != 0u) ? 1u : 0u;
      }
    }
  }
  impl_->brl_last_dirty = rows;
  ++impl_->brl_batch_epoch;
}

void MetalRuntime::apply_brl(void *branch_mtl_buffer, uint64_t branch_offset, uint32_t rows,
                             uint32_t site, ActivationDtype dtype, void *command_buffer) {
  if (!impl_->table.has_brl || rows == 0u || site >= impl_->brl_site_to_route.size()) return;
  if (impl_->brl_site_to_route[site] < 0 && impl_->brl_site_to_block[site] < 0) return;
  if (branch_mtl_buffer == nullptr) {
    throw std::invalid_argument("beryl-metal: branch_mtl_buffer must not be null");
  }
  id<MTLBuffer> branch = (__bridge id<MTLBuffer>)branch_mtl_buffer;
  impl_->execute(command_buffer, [&](id<MTLCommandBuffer> cb, bool ext_cb) {
    impl_->encode_brl(cb, branch, branch_offset, rows, site, dtype, ext_cb);
  });
}

void MetalRuntime::apply_site(void *branch_mtl_buffer, uint64_t branch_offset, uint32_t rows,
                              uint32_t site, ActivationDtype dtype, const uint8_t *token_gate,
                              void *command_buffer) {
  if (!site_active(site) || rows == 0u) return;
  if (branch_mtl_buffer == nullptr) {
    throw std::invalid_argument("beryl-metal: branch_mtl_buffer must not be null");
  }
  id<MTLBuffer> branch = (__bridge id<MTLBuffer>)branch_mtl_buffer;
  impl_->execute(command_buffer, [&](id<MTLCommandBuffer> cb, bool ext_cb) {
    // Pre-validate unretained external command buffer before encoding any sub-stage at `site`.
    if (ext_cb && ![cb retainedReferences]) {
      const bool bga_needs_tmp =
          impl_->table.bga_site_active(site) && token_gate != nullptr && rows > 4096u;
      const bool brl_needs_tmp =
          impl_->table.has_brl && site < impl_->brl_site_to_route.size() &&
          (impl_->brl_site_to_route[site] >= 0 || impl_->brl_site_to_block[site] >= 0);
      if (bga_needs_tmp || brl_needs_tmp) {
        throw std::runtime_error(
            "beryl-metal: external unretained MTLCommandBuffer cannot retain internal temporary "
            "buffers at site " +
            std::to_string(site));
      }
    }
    impl_->encode_bop(cb, branch, branch_offset, rows, site, dtype, ext_cb);
    impl_->encode_bga(cb, branch, branch_offset, rows, site, dtype, token_gate, ext_cb);
    impl_->encode_brl(cb, branch, branch_offset, rows, site, dtype, ext_cb);
  });
}

void MetalRuntime::finish_request(const std::string &req_id) {
  impl_->bop_trackers.erase(req_id);
  std::lock_guard<std::mutex> lk(impl_->async_tracker->mu);
  impl_->async_tracker->drain_completed_locked();
  auto it = impl_->req_to_slot.find(req_id);
  if (it == impl_->req_to_slot.end()) return;
  const int32_t slot = it->second;
  impl_->req_to_slot.erase(it);

  if (impl_->async_tracker->in_flight > 0u) {
    // Defer slot clearing and recycling until all in-flight async batches complete.
    impl_->async_tracker->pending_free_slots.push_back(slot);
    return;
  }

  if (impl_->brl_slot_latched_buf != nil && slot >= 0 &&
      static_cast<uint32_t>(slot) < impl_->max_slots) {
    auto *latched = static_cast<int32_t *>([impl_->brl_slot_latched_buf contents]);
    latched[slot] = impl_->table.brl.has_route_probe ? 0 : 1;
  }
  impl_->free_slots.push_back(slot);
}

void MetalRuntime::reset_all_requests() {
  std::lock_guard<std::mutex> lk(impl_->async_tracker->mu);
  impl_->async_tracker->drain_completed_locked();
  if (impl_->async_tracker->in_flight > 0u) {
    throw std::runtime_error(
        "beryl-metal: cannot reset_all_requests while async Metal command buffers are in flight");
  }
  impl_->bop_trackers.clear();
  impl_->reset_brl_slots_locked();
}

uint64_t MetalRuntime::in_flight_async_batches() const noexcept {
  std::lock_guard<std::mutex> lk(impl_->async_tracker->mu);
  impl_->async_tracker->drain_completed_locked();
  return impl_->async_tracker->in_flight;
}

int32_t MetalRuntime::brl_request_slot(const std::string &req_id) const noexcept {
  std::lock_guard<std::mutex> lk(impl_->async_tracker->mu);
  auto it = impl_->req_to_slot.find(req_id);
  return (it != impl_->req_to_slot.end()) ? it->second : -1;
}

int32_t MetalRuntime::brl_slot_latched(int32_t slot) const noexcept {
  std::lock_guard<std::mutex> lk(impl_->async_tracker->mu);
  impl_->async_tracker->drain_completed_locked();
  if (impl_->brl_slot_latched_buf == nil || slot < 0 ||
      static_cast<uint32_t>(slot) >= impl_->max_slots) {
    return 0;
  }
  const auto *latched = static_cast<const int32_t *>([impl_->brl_slot_latched_buf contents]);
  return latched[slot];
}

void MetalRuntime::set_brl_slot_latched(int32_t slot, int32_t value) {
  if (impl_->brl_slot_latched_buf == nil) return;
  if (slot < 0 || static_cast<uint32_t>(slot) >= impl_->max_slots) {
    throw std::out_of_range("beryl-metal: BRL1 slot index out of range");
  }
  std::lock_guard<std::mutex> lk(impl_->async_tracker->mu);
  auto *latched = static_cast<int32_t *>([impl_->brl_slot_latched_buf contents]);
  latched[slot] = value ? 1 : 0;
}

const float *MetalRuntime::brl_route_scores() const noexcept {
  return (impl_->brl_route_scores_buf != nil)
             ? static_cast<const float *>([impl_->brl_route_scores_buf contents])
             : nullptr;
}

} // namespace beryl::metal
