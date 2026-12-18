#pragma once

// Shared C++ / Metal ABI for Beryl BGA v1 / v2 / v3 runtime-gated activation steering.
// Wire-compatible with Beryl CUDA, Triton, and CPU reference implementations.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define BERYL_BGA_ROW_THREADS 256u
#define BERYL_BGA_MAX_AXES 8u

#define BERYL_BGA_FLAG_HAS_DET (1u << 0)
#define BERYL_BGA_FLAG_GATE_RELU (1u << 1)
#define BERYL_BGA_FLAG_HAS_EXT (1u << 2)
#define BERYL_BGA_FLAG_HAS_BOP (1u << 3)
#define BERYL_BGA_FLAG_HAS_BRL (1u << 4)

#define BERYL_BRL_OP_LOWRANK_SILU 0u
#define BERYL_BRL_OP_ORTHO_ROT 1u
#define BERYL_BRL_MAX_RANK 1024u

// Per-axis 2-bit mode packed in BGA3 hdr[7] (bits [2*a, 2*a+1]).
#define BERYL_BGA_MODE_LINEAR 0u
#define BERYL_BGA_MODE_SPHERICAL 1u
#define BERYL_BGA_MODE_LINEAR_THINK_ONLY 2u
#define BERYL_BGA_MODE_SPHERICAL_THINK_ONLY 3u

// Per-token uint8 gate bitmask.
#define BERYL_TOKEN_GATE_ENABLE 1u
#define BERYL_TOKEN_GATE_IN_THINK 2u
#define BERYL_TOKEN_GATE_IN_PREFILL 4u
#define BERYL_TOKEN_GATE_IN_ANSWER 8u

// Per-axis 3-bit StageMask (packed 4 bits/axis into BerylBgaParams::stage_masks).
#define BERYL_STAGE_PREFILL 1u
#define BERYL_STAGE_THINK 2u
#define BERYL_STAGE_ANSWER 4u
#define BERYL_STAGE_DECODE (BERYL_STAGE_THINK | BERYL_STAGE_ANSWER)
#define BERYL_STAGE_ALL 7u
#define BERYL_STAGE_MASKS_ALL 0x77777777u

// BGX3 cross-layer aggregator per-(site, axis) flags stored in agg_cfg[idx].x.
#define BERYL_BGA_AGG_IS_TAP (1u << 0)
#define BERYL_BGA_AGG_IS_FIRST (1u << 1)
#define BERYL_BGA_AGG_REQ_CONS (1u << 2)

// Runtime dispatch control bitmask stored in BerylBgaParams::use_token_gate (ABI-compatible).
#define BERYL_BGA_CTRL_TOKEN_GATE (1u << 0)
#define BERYL_BGA_CTRL_AGG_GATES (1u << 1)

struct BerylBgaParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t site;
  uint32_t n_axes;
  uint32_t flags;
  uint32_t axis_modes;     // 2 bits per axis for up to 8 axes (bits 0..15)
  uint32_t use_token_gate; // bit 0: read token_gate buffer; bit 1: enable BGX3 agg_cfg/agg_accum
  uint32_t stage_masks;    // 3 bits per axis packed at [4*a .. 4*a+2] (default 0x77777777 = ALL)
};

// Read-only BOP1 overthink probe dispatch parameters (32 bytes, 16-byte aligned).
struct alignas(16) BerylBopSiteParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t is_first; // non-zero: overwrite scores[row]; zero: accumulate into scores[row]
  uint32_t reserved;
  float mu;
  float inv_sd;
  float pad0;
  float pad1;
};

// Read-only BRL1 AutoRoute boundary probe dispatch parameters (32 bytes, 16-byte aligned).
struct alignas(16) BerylBrlRouteParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t is_first_route; // non-zero: overwrite route_scores[row]; zero: accumulate
  uint32_t is_last_route;  // non-zero: latch slot_latched[slot] for boundary rows with slot >= 0
  float mu;
  float inv_sd;
  float thresh;
  uint32_t max_slots;
};

// In-place BRL1 low-rank write block dispatch parameters (16 bytes, 16-byte aligned).
struct alignas(16) BerylBrlBlockParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t rank;
  uint32_t max_slots;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(BerylBgaParams) == 32, "BerylBgaParams must be 32 bytes on host and Metal");
static_assert(sizeof(BerylBopSiteParams) == 32 && alignof(BerylBopSiteParams) == 16,
              "BerylBopSiteParams must be 32 bytes and 16-byte aligned");
static_assert(sizeof(BerylBrlRouteParams) == 32 && alignof(BerylBrlRouteParams) == 16,
              "BerylBrlRouteParams must be 32 bytes and 16-byte aligned");
static_assert(sizeof(BerylBrlBlockParams) == 16 && alignof(BerylBrlBlockParams) == 16,
              "BerylBrlBlockParams must be 16 bytes and 16-byte aligned");
#endif
