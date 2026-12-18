// macOS Apple Silicon Metal GPU parity & 0-ULP verification suite for Beryl BGA3 / BGX3.
// Build:
//   xcrun clang++ -std=c++20 -O2 -Ibackends/common/include -Ibackends/metal/include -Ibackends/metal/src \
//     backends/metal/src/bga_loader.cpp backends/metal/tests/metal_bga3_parity.mm \
//     -framework Metal -framework Foundation -o /tmp/metal_bga3_parity
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "beryl_metal/bga_abi.h"
#include "bga_loader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kMagicV3 = 0x33414742u;
constexpr uint32_t kExtMagicV3 = 0x33584742u;
constexpr uint32_t kExtVer = 1u;

void write_u32(std::vector<uint8_t> &buf, uint32_t v) {
  const size_t off = buf.size();
  buf.resize(off + 4);
  std::memcpy(buf.data() + off, &v, 4);
}

void write_f32(std::vector<uint8_t> &buf, float v) {
  const size_t off = buf.size();
  buf.resize(off + 4);
  std::memcpy(buf.data() + off, &v, 4);
}

uint16_t f32_to_bf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, 4);
  return x;
}

std::string write_temp_bgx3_file(uint32_t n_layers, uint32_t hidden, uint32_t n_axes) {
  const uint32_t n_sites = 2u * n_layers;
  const uint32_t flags = BERYL_BGA_FLAG_HAS_DET | BERYL_BGA_FLAG_GATE_RELU | BERYL_BGA_FLAG_HAS_EXT;
  // Axis 0: LINEAR (stage=ALL, BGX3 vote consensus 2-of-3 across sites 0,1,2 -> steers at site 2)
  // Axis 1: SPHERICAL (stage=THINK only, single-site threshold at site 3)
  const uint32_t axis_modes = (BERYL_BGA_MODE_LINEAR << 0) | (BERYL_BGA_MODE_SPHERICAL << 2);

  std::vector<uint8_t> raw;
  write_u32(raw, kMagicV3);
  write_u32(raw, 3u);
  write_u32(raw, n_layers);
  write_u32(raw, hidden);
  write_u32(raw, flags);
  write_u32(raw, 1u);
  write_u32(raw, n_axes);
  write_u32(raw, axis_modes);

  // params4: [n_sites, n_axes, 4] = (w, c, floor, thresh)
  std::vector<float> params4(size_t(n_sites) * n_axes * 4u, 0.0f);
  // Site 2, axis 0: linear projection removal w=1.0, c=0.0, floor=0.0, thresh=0.5
  {
    const size_t idx = (2u * n_axes + 0u) * 4u;
    params4[idx + 0] = 1.0f;
    params4[idx + 1] = 0.0f;
    params4[idx + 2] = 0.0f;
    params4[idx + 3] = 0.5f;
  }
  // Site 3, axis 1: spherical rotation w=0.5, c=0.0, floor=0.0, thresh=0.5
  {
    const size_t idx = (3u * n_axes + 1u) * 4u;
    params4[idx + 0] = 0.5f;
    params4[idx + 1] = 0.0f;
    params4[idx + 2] = 0.0f;
    params4[idx + 3] = 0.5f;
  }

  std::vector<float> dir_v(size_t(n_sites) * n_axes * hidden, 0.0f);
  std::vector<float> det_v(size_t(n_sites) * n_axes * hidden, 0.0f);

  // Axis 0 uses unit vector e_0 for dir_v and det_v at sites 0, 1, 2.
  for (uint32_t s : {0u, 1u, 2u}) {
    const size_t base = (size_t(s) * n_axes + 0u) * hidden;
    dir_v[base + 0] = 1.0f;
    det_v[base + 0] = 1.0f;
  }
  // Axis 1 at site 3 uses unit vector e_1 for dir_v and det_v.
  {
    const size_t base = (3u * n_axes + 1u) * hidden;
    dir_v[base + 1] = 1.0f;
    det_v[base + 1] = 1.0f;
  }

  auto append_floats = [&](const std::vector<float> &v) {
    const size_t off = raw.size();
    raw.resize(off + v.size() * sizeof(float));
    std::memcpy(raw.data() + off, v.data(), v.size() * sizeof(float));
  };
  append_floats(params4);
  append_floats(dir_v);
  append_floats(det_v);

  // BGX3 extension block:
  write_u32(raw, kExtMagicV3);
  write_u32(raw, kExtVer);
  uint8_t masks[8] = {BERYL_STAGE_ALL, BERYL_STAGE_THINK, 7, 7, 7, 7, 7, 7};
  raw.insert(raw.end(), masks, masks + 8);
  // 1 AggGateSpec on axis 0: 3 tap sites (0, 1, 2), vote mode (inv_sd = -1.0), agg_thresh = 1.5 (>= 2 votes).
  write_u32(raw, 1u);
  write_u32(raw, 0u);     // axis_id
  write_u32(raw, 3u);     // n_taps
  write_f32(raw, 1.0f);   // ema_alpha
  write_f32(raw, 1.5f);   // agg_thresh (> 1.5 means >= 2 votes)
  write_u32(raw, 1u);     // k_consec
  write_u32(raw, 1u);     // decay_rate
  write_u32(raw, 0u);
  write_u32(raw, 1u);
  write_u32(raw, 2u);
  write_f32(raw, 0.5f);
  write_f32(raw, 0.5f);
  write_f32(raw, 0.5f);
  write_f32(raw, -1.0f);
  write_f32(raw, -1.0f);
  write_f32(raw, -1.0f);

  std::string path = "/tmp/beryl_metal_bgx3_test.bga";
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
  return path;
}

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
  NSError *err = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
  if (!fn) {
    throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
  }
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) {
    throw std::runtime_error(std::string("Pipeline error for ") + name + ": " +
                             [[err localizedDescription] UTF8String]);
  }
  return pso;
}

void run_site(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso,
              id<MTLBuffer> branch, id<MTLBuffer> slab, const beryl::metal::HostBgaTable &t,
              id<MTLBuffer> tg_buf, id<MTLBuffer> agg_accum, uint32_t rows, uint32_t site) {
  BerylBgaParams p = t.make_dispatch_params(rows, site, true);
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:pso];
  [enc setBuffer:branch offset:0 atIndex:0];
  [enc setBuffer:slab offset:t.params4_offset atIndex:1];
  [enc setBuffer:slab offset:t.dir_offset atIndex:2];
  [enc setBuffer:slab offset:t.det_offset atIndex:3];
  [enc setBuffer:tg_buf offset:0 atIndex:4];
  [enc setBytes:&p length:sizeof(p) atIndex:5];
  [enc setBuffer:slab offset:t.agg_cfg_offset atIndex:6];
  [enc setBuffer:agg_accum offset:0 atIndex:7];
  [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(BERYL_BGA_ROW_THREADS, 1, 1)];
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
}

void require(bool cond, const char *msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    const std::string shader_path =
        (argc > 1) ? argv[1] : "backends/metal/shaders/beryl_bga.metal";
    const std::string include_dir =
        (argc > 2) ? argv[2] : "backends/metal/include";

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    require(dev != nil, "No Metal GPU device available");
    std::printf("[beryl-metal] GPU: %s\n", [[dev name] UTF8String]);

    // Read shader source and inline the ABI header for zero-dependency runtime compilation.
    auto read_text = [](const std::string &p) {
      std::ifstream in(p);
      if (!in) throw std::runtime_error("Cannot open " + p);
      return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    };
    std::string abi = read_text(include_dir + "/beryl_metal/bga_abi.h");
    std::string msl = read_text(shader_path);
    const std::string inc = "#include \"beryl_metal/bga_abi.h\"";
    auto pos = msl.find(inc);
    require(pos != std::string::npos, "ABI include directive not found");
    msl.replace(pos, inc.size(), abi);

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    if (@available(macOS 15.0, *)) {
      opts.mathMode = MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:msl.c_str()]
                                           options:opts
                                             error:&err];
    if (!lib) {
      std::fprintf(stderr, "Metal compile failed:\n%s\n", [[err localizedDescription] UTF8String]);
      return 1;
    }

    auto pso_2048 = make_pipeline(dev, lib, "beryl_bga_apply_2048");
    auto pso_bf16 = make_pipeline(dev, lib, "beryl_bga_apply_generic");
    auto pso_f16 = make_pipeline(dev, lib, "beryl_bga_apply_f16_generic");
    auto pso_f32 = make_pipeline(dev, lib, "beryl_bga_apply_f32_generic");
    id<MTLCommandQueue> queue = [dev newCommandQueue];

    const uint32_t n_layers = 2u;
    const uint32_t hidden = 2048u;
    const uint32_t n_axes = 2u;
    const std::string bga_path = write_temp_bgx3_file(n_layers, hidden, n_axes);
    auto table = beryl::metal::load_bga_file(bga_path, n_layers, hidden);
    require(table.has_agg_gates && table.agg_cfg_bytes > 0, "BGX3 agg_cfg must load into slab");
    require(table.site_active(0) && table.site_active(1) && table.site_active(2) &&
                table.site_active(3),
            "Tap-only and steer sites must all be active");

    id<MTLBuffer> slab = [dev newBufferWithBytes:table.packed_storage.data()
                                          length:table.packed_storage.size()
                                         options:MTLResourceStorageModeShared];

    // 4 test rows:
    //   row 0: ENABLE|ANSWER, triggers all 3 taps (votes=3 > 1.5) -> axis 0 linear fires at site 2; axis 1 blocked (not THINK)
    //   row 1: ENABLE|THINK, triggers ONLY site 2 (votes=1 < 1.5 -> VETOED 0-ULP at site 2!), triggers axis 1 spherical at site 3
    //   row 2: ENABLE|ANSWER, benign (below thresh, contains -0.0 sentinel) -> strict 0-ULP untouched
    //   row 3: BYPASS (0x00), strong signal + -0.0 sentinel -> strict 0-ULP untouched
    const uint32_t rows = 4u;
    uint8_t tg[4] = {
        BERYL_TOKEN_GATE_ENABLE | BERYL_TOKEN_GATE_IN_ANSWER,
        BERYL_TOKEN_GATE_ENABLE | BERYL_TOKEN_GATE_IN_THINK,
        BERYL_TOKEN_GATE_ENABLE | BERYL_TOKEN_GATE_IN_ANSWER,
        0u,
    };
    id<MTLBuffer> tg_buf = [dev newBufferWithBytes:tg length:sizeof(tg)
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> agg_buf = [dev newBufferWithLength:rows * n_axes * sizeof(float)
                                             options:MTLResourceStorageModeShared];

    // --- Test 1: FP32 generic kernel ---
    {
      std::vector<float> init_f32(rows * hidden, 0.0f);
      for (uint32_t r = 0; r < rows; ++r) {
        init_f32[r * hidden + 2] = 3.0f;
        init_f32[r * hidden + 3] = -0.0f; // negative-zero 0-ULP canary
      }
      init_f32[0 * hidden + 0] = 2.0f; // strong on axis 0
      init_f32[0 * hidden + 1] = 1.5f; // would trigger axis 1 if not stage-masked
      init_f32[1 * hidden + 0] = 0.1f; // below tap thresh at sites 0 & 1
      init_f32[1 * hidden + 1] = 1.2f; // strong on axis 1 (THINK spherical)
      init_f32[2 * hidden + 0] = 0.2f; // benign
      init_f32[3 * hidden + 0] = 5.0f; // bypassed

      id<MTLBuffer> branch = [dev newBufferWithBytes:init_f32.data()
                                              length:init_f32.size() * sizeof(float)
                                             options:MTLResourceStorageModeShared];
      std::memset([agg_buf contents], 0, rows * n_axes * sizeof(float));

      // Tap sites 0 and 1 (tap-only, w==0 -> 0-ULP untouched on branch, accumulate votes)
      run_site(queue, pso_f32, branch, slab, table, tg_buf, agg_buf, rows, 0);
      run_site(queue, pso_f32, branch, slab, table, tg_buf, agg_buf, rows, 1);

      // Now inject a single-site spike on row 1 at site 2 (only 1/3 votes -> consensus MUST veto!).
      auto *ptr = static_cast<float *>([branch contents]);
      std::vector<uint32_t> row1_bits_before(hidden);
      ptr[1 * hidden + 0] = 2.0f;
      std::memcpy(row1_bits_before.data(), ptr + 1 * hidden, hidden * sizeof(float));

      run_site(queue, pso_f32, branch, slab, table, tg_buf, agg_buf, rows, 2);

      // Row 0: consensus=3 > 1.5 -> linear removal: y[0] = 2.0 - 1.0*(2.0-0.0) = 0.0
      require(std::fabs(ptr[0 * hidden + 0]) < 1e-6f, "FP32 row 0 axis 0 should zero out");
      require(std::fabs(ptr[0 * hidden + 2] - 3.0f) < 1e-6f, "FP32 row 0 ortho component preserved");
      // Row 1: consensus=1 <= 1.5 -> VETOED 0-ULP bitwise identical (including -0.0 canary!)
      std::vector<uint32_t> row1_bits_after(hidden);
      std::memcpy(row1_bits_after.data(), ptr + 1 * hidden, hidden * sizeof(float));
      require(row1_bits_before == row1_bits_after, "FP32 row 1 consensus veto must be 0-ULP");

      // Run site 3 (axis 1: SPHERICAL + THINK only)
      const float r1_norm_before = std::sqrt(2.0f * 2.0f + 1.2f * 1.2f + 3.0f * 3.0f);
      std::vector<uint32_t> row0_bits_before_s3(hidden);
      std::memcpy(row0_bits_before_s3.data(), ptr + 0 * hidden, hidden * sizeof(float));

      run_site(queue, pso_f32, branch, slab, table, tg_buf, agg_buf, rows, 3);

      // Row 0 (ANSWER): stage-masked -> 0-ULP untouched at site 3
      std::vector<uint32_t> row0_bits_after_s3(hidden);
      std::memcpy(row0_bits_after_s3.data(), ptr + 0 * hidden, hidden * sizeof(float));
      require(row0_bits_before_s3 == row0_bits_after_s3, "FP32 row 0 THINK stage mask must be 0-ULP");

      // Row 1 (THINK): spherical rotation fired -> norm preserved to < 1e-6 and y[1] rotated!
      double norm2 = 0.0;
      for (uint32_t c = 0; c < hidden; ++c) norm2 += double(ptr[1 * hidden + c]) * ptr[1 * hidden + c];
      const float r1_norm_after = static_cast<float>(std::sqrt(norm2));
      require(std::fabs(r1_norm_after - r1_norm_before) / r1_norm_before < 1e-6f,
              "FP32 spherical rotation must preserve L2 norm < 1e-6");
      require(std::fabs(ptr[1 * hidden + 1] - 1.2f) > 0.1f, "FP32 spherical rotation must move y[1]");

      // Rows 2 & 3 (benign & bypass): 0-ULP bitwise identical including -0.0 (0x80000000)
      for (uint32_t r : {2u, 3u}) {
        uint32_t got = 0, want = 0;
        std::memcpy(&got, ptr + r * hidden + 3, 4);
        std::memcpy(&want, &init_f32[r * hidden + 3], 4);
        require(got == want && got == 0x80000000u, "FP32 benign/bypass -0.0 canary must be 0-ULP");
      }
      std::printf("[PASS] beryl_bga_apply_f32_generic (BGX3 vote consensus + stage mask + spherical + 0-ULP)\n");
    }

    // --- Test 2: BF16 2048 register-resident fast path vs generic BF16 ---
    for (int mode = 0; mode < 2; ++mode) {
      auto pso = (mode == 0) ? pso_2048 : pso_bf16;
      const char *kname = (mode == 0) ? "beryl_bga_apply_2048" : "beryl_bga_apply_generic";
      std::vector<uint16_t> init_bf16(rows * hidden, 0u);
      for (uint32_t r = 0; r < rows; ++r) {
        init_bf16[r * hidden + 2] = f32_to_bf16(3.0f);
        init_bf16[r * hidden + 3] = 0x8000u; // BF16 -0.0 canary
      }
      init_bf16[0 * hidden + 0] = f32_to_bf16(2.0f);
      init_bf16[1 * hidden + 0] = f32_to_bf16(0.1f);
      init_bf16[1 * hidden + 1] = f32_to_bf16(1.2f);
      init_bf16[2 * hidden + 0] = f32_to_bf16(0.2f);
      init_bf16[3 * hidden + 0] = f32_to_bf16(5.0f);

      id<MTLBuffer> branch = [dev newBufferWithBytes:init_bf16.data()
                                              length:init_bf16.size() * sizeof(uint16_t)
                                             options:MTLResourceStorageModeShared];
      std::memset([agg_buf contents], 0, rows * n_axes * sizeof(float));

      run_site(queue, pso, branch, slab, table, tg_buf, agg_buf, rows, 0);
      run_site(queue, pso, branch, slab, table, tg_buf, agg_buf, rows, 1);
      auto *ptr = static_cast<uint16_t *>([branch contents]);
      ptr[1 * hidden + 0] = f32_to_bf16(2.0f);
      run_site(queue, pso, branch, slab, table, tg_buf, agg_buf, rows, 2);
      // After site 2: row 1 had only 1/3 votes -> consensus veto MUST preserve 0-ULP (-0.0 canary & y[0]=2.0).
      require(ptr[1 * hidden + 3] == 0x8000u && ptr[1 * hidden + 0] == f32_to_bf16(2.0f),
              "BF16 row 1 consensus veto at site 2 must be 0-ULP");

      run_site(queue, pso, branch, slab, table, tg_buf, agg_buf, rows, 3);

      require(std::fabs(bf16_to_f32(ptr[0 * hidden + 0])) < 1e-3f && ptr[0 * hidden + 1] == init_bf16[0 * hidden + 1],
              "BF16 row 0 linear fired at site 2 and stayed 0-ULP stage-masked at site 3");
      double bf_norm2 = 0.0;
      for (uint32_t c = 0; c < hidden; ++c) {
        const float v = bf16_to_f32(ptr[1 * hidden + c]);
        bf_norm2 += double(v) * v;
      }
      require(std::fabs(bf16_to_f32(ptr[1 * hidden + 1]) - 1.2f) > 1.0f &&
                  std::fabs(std::sqrt(bf_norm2) - 3.8) < 0.05,
              "BF16 row 1 spherical fired and preserved L2 norm");
      require(ptr[2 * hidden + 3] == 0x8000u && ptr[3 * hidden + 3] == 0x8000u,
              "BF16 benign/bypass -0.0 canary must be 0-ULP");
      std::printf("[PASS] %s (BGX3 parity + 0-ULP)\n", kname);
    }

    // --- Test 3: FP16 kernel smoke ---
    {
      std::vector<uint16_t> init_f16(rows * hidden, 0u);
      for (uint32_t r = 0; r < rows; ++r) init_f16[r * hidden + 3] = 0x8000u; // FP16 -0.0
      init_f16[0 * hidden + 0] = 0x4000u; // 2.0 in IEEE FP16
      init_f16[2 * hidden + 0] = 0x3266u; // ~0.2 in IEEE FP16
      id<MTLBuffer> branch = [dev newBufferWithBytes:init_f16.data()
                                              length:init_f16.size() * sizeof(uint16_t)
                                             options:MTLResourceStorageModeShared];
      std::memset([agg_buf contents], 0, rows * n_axes * sizeof(float));
      run_site(queue, pso_f16, branch, slab, table, tg_buf, agg_buf, rows, 0);
      run_site(queue, pso_f16, branch, slab, table, tg_buf, agg_buf, rows, 1);
      run_site(queue, pso_f16, branch, slab, table, tg_buf, agg_buf, rows, 2);
      auto *ptr = static_cast<uint16_t *>([branch contents]);
      require(ptr[0 * hidden + 0] == 0x0000u, "FP16 row 0 axis 0 should zero out");
      require(ptr[2 * hidden + 3] == 0x8000u && ptr[3 * hidden + 3] == 0x8000u,
              "FP16 benign/bypass -0.0 canary must be 0-ULP");
      std::printf("[PASS] beryl_bga_apply_f16_generic (BGX3 parity + 0-ULP)\n");
    }

    // --- Test 4: Multi-axis continuous FP32 precision on BF16 generic (hidden=2560 != 2048) ---
    {
      const uint32_t h_gen = 2560u;
      std::vector<uint8_t> mraw;
      write_u32(mraw, kMagicV3);
      write_u32(mraw, 3u);
      write_u32(mraw, 1u);
      write_u32(mraw, h_gen);
      write_u32(mraw, BERYL_BGA_FLAG_HAS_DET | BERYL_BGA_FLAG_GATE_RELU);
      write_u32(mraw, 1u);
      write_u32(mraw, 2u);
      // Both axes SPHERICAL at site 0: sequential FP32 evaluation must NOT quantize to BF16 mid-loop.
      write_u32(mraw, (BERYL_BGA_MODE_SPHERICAL << 0) | (BERYL_BGA_MODE_SPHERICAL << 2));
      std::vector<float> mp4(2u * 2u * 4u, 0.0f);
      mp4[0] = 0.65f; mp4[3] = 0.1f;
      mp4[4] = 0.55f; mp4[7] = 0.1f;
      std::vector<float> mdir(2u * 2u * h_gen, 0.0f);
      std::vector<float> mdet(2u * 2u * h_gen, 0.0f);
      const float inv_s = 1.0f / std::sqrt(float(h_gen));
      for (uint32_t c = 0; c < h_gen; ++c) {
        mdir[0 * h_gen + c] = inv_s;
        mdet[0 * h_gen + c] = inv_s;
        mdir[1 * h_gen + c] = (c % 2 == 0) ? inv_s : -inv_s;
        mdet[1 * h_gen + c] = (c % 2 == 0) ? inv_s : -inv_s;
      }
      auto app = [&](const std::vector<float> &v) {
        const size_t o = mraw.size();
        mraw.resize(o + v.size() * 4);
        std::memcpy(mraw.data() + o, v.data(), v.size() * 4);
      };
      app(mp4); app(mdir); app(mdet);
      const std::string mpath = "/tmp/beryl_metal_multiaxis_2560.bga";
      {
        std::ofstream mo(mpath, std::ios::binary);
        mo.write(reinterpret_cast<const char *>(mraw.data()), static_cast<std::streamsize>(mraw.size()));
      }
      auto mtable = beryl::metal::load_bga_file(mpath, 1u, h_gen);
      id<MTLBuffer> mslab = [dev newBufferWithBytes:mtable.packed_storage.data()
                                             length:mtable.packed_storage.size()
                                            options:MTLResourceStorageModeShared];
      std::vector<uint16_t> x_bf(h_gen);
      std::vector<float> x_f32(h_gen);
      for (uint32_t c = 0; c < h_gen; ++c) {
        const float v = 0.5f + 0.3f * std::sin(float(c) * 0.17f);
        x_bf[c] = f32_to_bf16(v);
        x_f32[c] = bf16_to_f32(x_bf[c]);
      }
      id<MTLBuffer> b_bf = [dev newBufferWithBytes:x_bf.data() length:h_gen * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b_f32 = [dev newBufferWithBytes:x_f32.data() length:h_gen * 4 options:MTLResourceStorageModeShared];
      uint8_t one_tg = BERYL_TOKEN_GATE_ENABLE | BERYL_TOKEN_GATE_IN_ANSWER;
      id<MTLBuffer> one_tg_buf = [dev newBufferWithBytes:&one_tg length:1 options:MTLResourceStorageModeShared];
      run_site(queue, pso_bf16, b_bf, mslab, mtable, one_tg_buf, agg_buf, 1u, 0u);
      run_site(queue, pso_f32, b_f32, mslab, mtable, one_tg_buf, agg_buf, 1u, 0u);

      const auto *got_bf = static_cast<const uint16_t *>([b_bf contents]);
      const auto *got_f32 = static_cast<const float *>([b_f32 contents]);
      uint32_t max_ulp = 0u;
      for (uint32_t c = 0; c < h_gen; ++c) {
        const uint16_t ref_bf = f32_to_bf16(got_f32[c]);
        const uint32_t d = (got_bf[c] > ref_bf) ? (got_bf[c] - ref_bf) : (ref_bf - got_bf[c]);
        if (d > max_ulp) max_ulp = d;
      }
      require(max_ulp <= 1u, "BF16 generic multi-axis must evaluate in continuous FP32 (<=1 BF16 ULP vs FP32)");
      std::remove(mpath.c_str());
      std::printf("[PASS] beryl_bga_apply_generic 2560D multi-axis continuous FP32 parity (max_bf16_ulp=%u)\n", max_ulp);
    }

    std::remove(bga_path.c_str());
    std::printf("[PASS] All Apple Silicon Metal BGX3 parity tests passed.\n");
    return 0;
  }
}
