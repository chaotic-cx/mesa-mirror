/*
 * Copyright © 2026 Igalia S.L.
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include "drm-uapi/drm_fourcc.h"
#include "util/format/u_format.h"
#include "util/u_math.h"

#include "hw/common_3d.xml.h"
#include "eil.h"

struct gpu_config {
   const char *name;
   bool supertile;
   bool blt;
   unsigned pixel_pipes;
   bool single_buffer;
   bool texture_halign;
};

static const struct gpu_config no_supertile = {"no_supertile", false, false, 1, false, false};
static const struct gpu_config rs_no_halign = {"rs_no_halign", true, false, 1, false, false};
static const struct gpu_config rs_single = {"rs_single", true, false, 1, false, true};
static const struct gpu_config rs_dual = {"rs_dual", true, false, 2, false, true};
static const struct gpu_config blt_single = {"blt_single", true, true, 1, false, true};
static const struct gpu_config blt_dual = {"blt_dual", true, true, 2, false, true};
static const struct gpu_config blt_single_buffer = {"blt_single_buffer", true, true, 2, true, true};

static const struct gpu_config test_gpu_configs[] = {
   no_supertile, rs_no_halign, rs_single, rs_dual, blt_single, blt_dual, blt_single_buffer,
};

static struct etna_core_info
make_core_info(const struct gpu_config &cfg)
{
   struct etna_core_info info = {};
   info.gpu.pixel_pipes = cfg.pixel_pipes;

   if (cfg.supertile) {
      etna_core_enable_feature(&info, ETNA_FEATURE_SUPER_TILED);
      etna_core_enable_feature(&info, ETNA_FEATURE_SUPERTILED_TEXTURE);
   }
   if (cfg.blt)
      etna_core_enable_feature(&info, ETNA_FEATURE_BLT_ENGINE);
   if (cfg.single_buffer)
      etna_core_enable_feature(&info, ETNA_FEATURE_SINGLE_BUFFER);
   if (cfg.texture_halign)
      etna_core_enable_feature(&info, ETNA_FEATURE_TEXTURE_HALIGN);

   return info;
}

static struct eil_layout_init_info
make_init(unsigned width, unsigned height, unsigned levels, enum pipe_format format,
          enum eil_usage usage, enum eil_tiling tiling)
{
   struct eil_layout_init_info init = {};

   init.width_px = width;
   init.height_px = height;
   init.depth_px = 1;
   init.array_size = 1;
   init.levels = levels;
   init.samples = 1;
   init.format = format;
   init.usage = usage;
   init.tiling = tiling;

   return init;
}

TEST(Helpers, FormatHwTileable)
{
   struct etna_core_info info = make_core_info(rs_single);

   EXPECT_FALSE(eil_format_hw_tileable(&info, PIPE_FORMAT_R8_UNORM));
   EXPECT_TRUE(eil_format_hw_tileable(&info, PIPE_FORMAT_R8G8_UNORM));
   EXPECT_TRUE(eil_format_hw_tileable(&info, PIPE_FORMAT_R8G8B8A8_UNORM));
   EXPECT_FALSE(eil_format_hw_tileable(&info, PIPE_FORMAT_R16G16B16A16_FLOAT));

   info = make_core_info(blt_single);
   EXPECT_TRUE(eil_format_hw_tileable(&info, PIPE_FORMAT_R8_UNORM));
   EXPECT_TRUE(eil_format_hw_tileable(&info, PIPE_FORMAT_R16G16B16A16_FLOAT));
}

TEST(Helpers, PeMultitiled)
{
   struct etna_core_info info = make_core_info(rs_single);
   EXPECT_FALSE(eil_pe_multitiled(&info));

   info = make_core_info(rs_dual);
   EXPECT_TRUE(eil_pe_multitiled(&info));

   info = make_core_info(blt_single_buffer);
   EXPECT_FALSE(eil_pe_multitiled(&info));
}

TEST(SelectTiling, Texture)
{
   struct etna_core_info info = make_core_info(no_supertile);
   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R8G8B8A8_UNORM, 1, EIL_USAGE_SAMPLED),
             EIL_TILING_TILED);

   info = make_core_info(blt_single);
   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R8G8B8A8_UNORM, 1, EIL_USAGE_SAMPLED),
             EIL_TILING_SUPER_TILED);
}

TEST(SelectTiling, TextureNotTileableByRS)
{
   struct etna_core_info info = make_core_info(rs_single);

   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R8_UNORM, 1, EIL_USAGE_SAMPLED),
             EIL_TILING_TILED);
}

TEST(SelectTiling, DepthStencil)
{
   struct etna_core_info info_tiled = make_core_info(no_supertile);
   EXPECT_EQ(
      eil_select_tiling(&info_tiled, PIPE_FORMAT_Z24_UNORM_S8_UINT, 1, EIL_USAGE_DEPTH_STENCIL),
      EIL_TILING_TILED);

   struct etna_core_info info = make_core_info(rs_dual);
   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_Z24_UNORM_S8_UINT, 1, EIL_USAGE_DEPTH_STENCIL),
             EIL_TILING_MULTI_SUPER_TILED);

   info = make_core_info(blt_single_buffer);
   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_Z24_UNORM_S8_UINT, 1, EIL_USAGE_DEPTH_STENCIL),
             EIL_TILING_SUPER_TILED);
}

TEST(SelectTiling, MultisampleRenderTarget)
{
   struct etna_core_info info = make_core_info(rs_dual);

   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R8G8B8A8_UNORM, 1, EIL_USAGE_RENDER_TARGET),
             EIL_TILING_SUPER_TILED);
   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R8G8B8A8_UNORM, 4, EIL_USAGE_RENDER_TARGET),
             EIL_TILING_MULTI_SUPER_TILED);
   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R8G8B8A8_UNORM, 4, EIL_USAGE_SAMPLED),
             EIL_TILING_SUPER_TILED);
}

TEST(SelectTiling, NoSuperTiledTexture)
{
   struct etna_core_info info = make_core_info(no_supertile);

   etna_core_enable_feature(&info, ETNA_FEATURE_SUPER_TILED);

   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R8G8B8A8_UNORM, 1, EIL_USAGE_SAMPLED),
             EIL_TILING_TILED);
   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R8G8B8A8_UNORM, 1, EIL_USAGE_RENDER_TARGET),
             EIL_TILING_TILED);
   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R8G8B8A8_UNORM, 4, EIL_USAGE_RENDER_TARGET),
             EIL_TILING_SUPER_TILED);
   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_Z24_UNORM_S8_UINT, 1, EIL_USAGE_DEPTH_STENCIL),
             EIL_TILING_SUPER_TILED);
}

TEST(SelectTiling, Emulated128Bit)
{
   struct etna_core_info info = make_core_info(blt_dual);

   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R32G32B32A32_FLOAT, 4, EIL_USAGE_RENDER_TARGET),
             EIL_TILING_TILED);
}

TEST(SelectTiling, Linear)
{
   struct etna_core_info info = make_core_info(blt_single);

   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R8G8B8A8_UNORM, 1, EIL_USAGE_LINEAR),
             EIL_TILING_LINEAR);
   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_R8G8B8A8_UNORM, 1, EIL_USAGE_SCANOUT),
             EIL_TILING_LINEAR);
   EXPECT_EQ(eil_select_tiling(&info, PIPE_FORMAT_DXT1_RGB, 1, EIL_USAGE_SAMPLED),
             EIL_TILING_LINEAR);
}

TEST(SelectModifier, PrefersSuperTiled)
{
   static const uint64_t modifiers[] = {
      DRM_FORMAT_MOD_LINEAR,
      DRM_FORMAT_MOD_VIVANTE_TILED,
      DRM_FORMAT_MOD_VIVANTE_SUPER_TILED,
      DRM_FORMAT_MOD_VIVANTE_SPLIT_SUPER_TILED,
   };
   struct etna_core_info info = make_core_info(blt_single);
   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers,
                                 ARRAY_SIZE(modifiers), false),
             DRM_FORMAT_MOD_VIVANTE_SUPER_TILED);

   info = make_core_info(no_supertile);
   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers,
                                 ARRAY_SIZE(modifiers), false),
             DRM_FORMAT_MOD_VIVANTE_TILED);
}

TEST(SelectModifier, FormatNotTileableByRS)
{
   static const uint64_t modifiers[] = {
      DRM_FORMAT_MOD_VIVANTE_TILED,
      DRM_FORMAT_MOD_VIVANTE_SUPER_TILED,
   };
   struct etna_core_info info = make_core_info(rs_single);

   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8_UNORM, modifiers, 2, false),
             DRM_FORMAT_MOD_VIVANTE_TILED);
}

TEST(SelectModifier, SingleBuffer)
{
   static const uint64_t modifiers[] = {
      DRM_FORMAT_MOD_LINEAR,
      DRM_FORMAT_MOD_VIVANTE_SPLIT_TILED,
      DRM_FORMAT_MOD_VIVANTE_SPLIT_SUPER_TILED,
      DRM_FORMAT_MOD_VIVANTE_SUPER_TILED,
   };
   struct etna_core_info info = make_core_info(blt_single_buffer);

   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers,
                                 ARRAY_SIZE(modifiers), false),
             DRM_FORMAT_MOD_VIVANTE_SUPER_TILED);
}

TEST(SelectModifier, MultiTiled)
{
   static const uint64_t modifiers[] = {
      DRM_FORMAT_MOD_LINEAR,
      DRM_FORMAT_MOD_VIVANTE_SPLIT_TILED,
      DRM_FORMAT_MOD_VIVANTE_SPLIT_SUPER_TILED,
   };
   struct etna_core_info info = make_core_info(rs_dual);

   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers, 1, false),
             DRM_FORMAT_MOD_LINEAR);
   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers, 2, false),
             DRM_FORMAT_MOD_VIVANTE_SPLIT_TILED);
   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers, 3, false),
             DRM_FORMAT_MOD_VIVANTE_SPLIT_SUPER_TILED);
   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8_UNORM, modifiers, 3, false),
             DRM_FORMAT_MOD_VIVANTE_SPLIT_TILED);
}

TEST(SelectModifier, NoUsableModifier)
{
   static const uint64_t modifiers[] = {
      DRM_FORMAT_MOD_VIVANTE_SPLIT_TILED,
      DRM_FORMAT_MOD_VIVANTE_SPLIT_SUPER_TILED,
   };
   struct etna_core_info info = make_core_info(blt_single);

   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers, 2, false),
             DRM_FORMAT_MOD_INVALID);
   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, nullptr, 0, false),
             DRM_FORMAT_MOD_INVALID);
}

TEST(SelectModifier, SharedTileStatus)
{
   static const uint64_t ts = DRM_FORMAT_MOD_VIVANTE_SUPER_TILED | VIVANTE_MOD_TS_128_4;
   static const uint64_t modifiers[] = {
      DRM_FORMAT_MOD_VIVANTE_SUPER_TILED,
      ts,
      ts | VIVANTE_MOD_COMP_DEC400,
      DRM_FORMAT_MOD_LINEAR | VIVANTE_MOD_TS_256_4,
   };
   struct etna_core_info info = make_core_info(blt_single);

   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers,
                                 ARRAY_SIZE(modifiers), true),
             DRM_FORMAT_MOD_VIVANTE_SUPER_TILED);

   etna_core_enable_feature(&info, ETNA_FEATURE_FAST_CLEAR);

   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers, 1, true),
             DRM_FORMAT_MOD_VIVANTE_SUPER_TILED);

   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers, 2, true), ts);
   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers,
                                 ARRAY_SIZE(modifiers), true),
             ts | VIVANTE_MOD_COMP_DEC400);
   EXPECT_EQ(eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, modifiers,
                                 ARRAY_SIZE(modifiers), false),
             DRM_FORMAT_MOD_VIVANTE_SUPER_TILED);

   static const uint64_t ts_modes[] = {
      DRM_FORMAT_MOD_VIVANTE_SUPER_TILED | VIVANTE_MOD_TS_128_4,
      DRM_FORMAT_MOD_VIVANTE_SUPER_TILED | VIVANTE_MOD_TS_256_4,
   };
   EXPECT_EQ(
      eil_select_modifier(&info, PIPE_FORMAT_R8G8B8A8_UNORM, ts_modes, ARRAY_SIZE(ts_modes), true),
      DRM_FORMAT_MOD_VIVANTE_SUPER_TILED | VIVANTE_MOD_TS_256_4);
}

TEST(Layout, Levels)
{
   struct etna_core_info info = make_core_info(no_supertile);
   struct eil_layout_init_info init =
      make_init(64, 32, 3, PIPE_FORMAT_R8G8B8A8_UNORM, EIL_USAGE_SAMPLED, EIL_TILING_TILED);
   struct eil_layout layout;

   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.halign, TEXTURE_HALIGN_FOUR);

   EXPECT_EQ(layout.padded_widths_sa[0], 64u);
   EXPECT_EQ(layout.padded_heights_sa[0], 32u);
   EXPECT_EQ(layout.row_strides_B[0], 256u);
   EXPECT_EQ(layout.layer_strides_B[0], 8192u);
   EXPECT_EQ(layout.level_sizes_B[0], 8192u);
   EXPECT_EQ(layout.level_offsets_B[0], 0u);

   EXPECT_EQ(layout.padded_widths_sa[1], 32u);
   EXPECT_EQ(layout.padded_heights_sa[1], 16u);
   EXPECT_EQ(layout.row_strides_B[1], 128u);
   EXPECT_EQ(layout.level_sizes_B[1], 2048u);
   EXPECT_EQ(layout.level_offsets_B[1], 8192u);

   EXPECT_EQ(layout.level_sizes_B[2], 512u);
   EXPECT_EQ(layout.level_offsets_B[2], 10240u);

   EXPECT_EQ(layout.size_B, 10752u);
}

TEST(Layout, LevelsAreAlignedForThePE)
{
   struct etna_core_info info = make_core_info(blt_single);
   struct eil_layout_init_info init =
      make_init(4, 1, 2, PIPE_FORMAT_R8_UNORM, EIL_USAGE_SAMPLED, EIL_TILING_LINEAR);
   struct eil_layout layout;

   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.level_sizes_B[0], 4u);
   EXPECT_EQ(layout.level_offsets_B[1], 64u);
   EXPECT_EQ(layout.size_B, 128u);
}

TEST(Layout, RenderTargetIsAlignedForTheRS)
{
   struct etna_core_info info = make_core_info(no_supertile);
   struct eil_layout_init_info init =
      make_init(20, 20, 1, PIPE_FORMAT_R8G8B8A8_UNORM, EIL_USAGE_RENDER_TARGET, EIL_TILING_TILED);
   struct eil_layout layout;

   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.halign, TEXTURE_HALIGN_SIXTEEN);
   EXPECT_EQ(layout.padded_widths_sa[0], 32u);
   EXPECT_EQ(layout.padded_heights_sa[0], 20u);

   init.usage = EIL_USAGE_SAMPLED;
   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.halign, TEXTURE_HALIGN_FOUR);
   EXPECT_EQ(layout.padded_widths_sa[0], 20u);

   init.usage = (enum eil_usage)(EIL_USAGE_SAMPLED | EIL_USAGE_BLENDABLE);
   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.halign, TEXTURE_HALIGN_SIXTEEN);
   EXPECT_EQ(layout.padded_widths_sa[0], 32u);
}

TEST(Layout, Padding)
{
   static const struct {
      const struct gpu_config *gpu;
      enum eil_usage usage;
      enum eil_tiling tiling;
      unsigned samples, width, height;
      unsigned padded_width, padded_height, halign;
      // clang-format off
   } cases[] = {
      {&rs_single,    EIL_USAGE_SAMPLED,       EIL_TILING_SUPER_TILED,       1, 100, 100, 128, 128, TEXTURE_HALIGN_SUPER_TILED},
      {&no_supertile, EIL_USAGE_RENDER_TARGET, EIL_TILING_LINEAR,            1,  20,  10,  32,  12, TEXTURE_HALIGN_SIXTEEN},
      {&blt_single,   EIL_USAGE_RENDER_TARGET, EIL_TILING_LINEAR,            1,  18,  10,  20,  10, TEXTURE_HALIGN_FOUR},
      /* With TEXTURE_HALIGN a texture is aligned for the RS too */
      {&rs_single,    EIL_USAGE_SAMPLED,       EIL_TILING_TILED,             1,  18,  18,  32,  20, TEXTURE_HALIGN_SIXTEEN},
      {&no_supertile, EIL_USAGE_RENDER_TARGET, EIL_TILING_TILED,             2,  20,  18,  64,  20, TEXTURE_HALIGN_SIXTEEN},
      {&rs_dual,      EIL_USAGE_RENDER_TARGET, EIL_TILING_MULTI_TILED,       4,  20,  20,  64,  48, TEXTURE_HALIGN_SPLIT_TILED},
      {&rs_dual,      EIL_USAGE_RENDER_TARGET, EIL_TILING_MULTI_SUPER_TILED, 1, 100, 130, 128, 256, TEXTURE_HALIGN_SPLIT_SUPER_TILED},
   };
   // clang-format on

   for (const auto &c : cases) {
      const struct etna_core_info info = make_core_info(*c.gpu);
      struct eil_layout_init_info init =
         make_init(c.width, c.height, 1, PIPE_FORMAT_R8G8B8A8_UNORM, c.usage, c.tiling);
      struct eil_layout layout;

      init.samples = c.samples;

      SCOPED_TRACE(testing::Message()
                   << c.gpu->name << " tiling " << c.tiling << " samples " << c.samples);

      ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
      EXPECT_EQ(layout.padded_widths_sa[0], c.padded_width);
      EXPECT_EQ(layout.padded_heights_sa[0], c.padded_height);
      EXPECT_EQ(layout.halign, c.halign);
   }
}

TEST(Layout, BlockCompressed)
{
   struct etna_core_info info = make_core_info(blt_single);
   struct eil_layout_init_info init =
      make_init(10, 10, 1, PIPE_FORMAT_DXT1_RGB, EIL_USAGE_SAMPLED, EIL_TILING_LINEAR);
   struct eil_layout layout;

   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.halign, TEXTURE_HALIGN_FOUR);
   EXPECT_EQ(layout.padded_widths_sa[0], 10u);
   EXPECT_EQ(layout.padded_heights_sa[0], 10u);
   EXPECT_EQ(layout.row_strides_B[0], 24u);
   EXPECT_EQ(layout.layer_strides_B[0], 72u);
}

TEST(Layout, Emulated128Bit)
{
   struct etna_core_info info = make_core_info(blt_single);
   struct eil_layout_init_info init =
      make_init(16, 16, 1, PIPE_FORMAT_R32G32B32A32_FLOAT, EIL_USAGE_SAMPLED, EIL_TILING_TILED);
   struct eil_layout layout;

   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.row_strides_B[0], 16u * 8u);
   EXPECT_EQ(layout.layer_strides_B[0], 16u * 16u * 8u);
   EXPECT_EQ(layout.level_sizes_B[0], 16u * 16u * 16u);
}

TEST(Layout, ArrayAndDepth)
{
   struct etna_core_info info = make_core_info(blt_single);
   struct eil_layout_init_info init =
      make_init(16, 16, 1, PIPE_FORMAT_R8G8B8A8_UNORM, EIL_USAGE_SAMPLED, EIL_TILING_TILED);
   struct eil_layout layout;

   init.array_size = 3;
   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.layer_strides_B[0], 1024u);
   EXPECT_EQ(layout.level_sizes_B[0], 3072u);
   EXPECT_EQ(layout.size_B, 3072u);

   init.array_size = 1;
   init.depth_px = 4;
   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.level_sizes_B[0], 1024u);
   EXPECT_EQ(layout.size_B, 4096u);

   init.levels = 2;
   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.level_offsets_B[1], 4096u);
   EXPECT_EQ(layout.level_sizes_B[1], 256u);
   EXPECT_EQ(layout.size_B, 4096u + 2u * 256u);
}

TEST(Layout, SizeMustFitIn32Bits)
{
   struct etna_core_info info = make_core_info(blt_single);
   struct eil_layout_init_info init =
      make_init(16384, 16384, 1, PIPE_FORMAT_R8G8B8A8_UNORM, EIL_USAGE_SAMPLED, EIL_TILING_LINEAR);
   struct eil_layout layout;
   const uint64_t layer_size_B = 16384ull * 16384ull * 4ull;

   init.array_size = 3;
   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.size_B, 3 * layer_size_B);

   init.array_size = 4;
   EXPECT_FALSE(eil_layout_init(&info, &layout, &init));

   init.array_size = 1;
   init.depth_px = 3;
   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.size_B, 3 * layer_size_B);

   init.depth_px = 4;
   EXPECT_FALSE(eil_layout_init(&info, &layout, &init));
}

TEST(Layout, ImportedRowStride)
{
   struct etna_core_info info = make_core_info(blt_single);
   struct eil_layout_init_info init =
      make_init(60, 16, 1, PIPE_FORMAT_R8G8B8A8_UNORM, EIL_USAGE_SAMPLED, EIL_TILING_LINEAR);
   struct eil_layout layout;

   init.is_import = true;
   init.row_stride_B = 256;
   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.padded_widths_sa[0], 60u);
   EXPECT_EQ(layout.row_strides_B[0], 256u);
   EXPECT_EQ(layout.layer_strides_B[0], 4096u);
   EXPECT_EQ(layout.size_B, 4096u);

   init.row_stride_B = 236;
   EXPECT_FALSE(eil_layout_init(&info, &layout, &init));

   init.row_stride_B = 0;
   EXPECT_FALSE(eil_layout_init(&info, &layout, &init));

   init.format = PIPE_FORMAT_R32G32B32A32_FLOAT;
   init.row_stride_B = 60 * 16;
   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.layer_strides_B[0], 60u * 16u * 16u);
   EXPECT_EQ(layout.size_B, 60u * 16u * 16u);

   init.row_stride_B = 60 * 8;
   EXPECT_FALSE(eil_layout_init(&info, &layout, &init));
}

TEST(Layout, SampleCount)
{
   struct etna_core_info info = make_core_info(no_supertile);
   struct eil_layout_init_info init =
      make_init(64, 64, 1, PIPE_FORMAT_R8G8B8A8_UNORM, EIL_USAGE_SAMPLED, EIL_TILING_TILED);
   struct eil_layout layout;

   init.samples = 0;
   ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
   EXPECT_EQ(layout.padded_widths_sa[0], 64u);

   init.samples = 8;

   EXPECT_FALSE(eil_layout_init(&info, &layout, &init));
}

/* An RGBA8 render target of height 300. Width 496 needs no padding and its
 * row stride is not a multiple of 256.
 */
static struct eil_ts_layout
make_ts(const struct etna_core_info *info, enum eil_tiling tiling, unsigned width, unsigned samples,
        uint64_t modifier, bool compression)
{
   struct eil_layout_init_info init =
      make_init(width, 300, 1, PIPE_FORMAT_R8G8B8A8_UNORM, EIL_USAGE_RENDER_TARGET, tiling);
   struct eil_ts_layout_init_info ts_init = {};
   struct eil_layout layout;
   struct eil_ts_layout ts;

   init.samples = samples;

   EXPECT_TRUE(eil_layout_init(info, &layout, &init));

   ts_init.tiling = tiling;
   ts_init.samples = samples;
   ts_init.row_stride_B = layout.row_strides_B[0];
   ts_init.layer_stride_B = layout.layer_strides_B[0];
   ts_init.modifier = modifier;
   ts_init.compression = compression;

   eil_ts_layout_init(info, &ts, &ts_init);

   return ts;
}

TEST(TileStatus, FourBitsPerTile)
{
   struct etna_core_info info = make_core_info(no_supertile);
   struct eil_ts_layout ts = make_ts(&info, EIL_TILING_TILED, 496, 1, 0, false);

   EXPECT_EQ(eil_ts_bits_per_tile(&info), 4u);
   EXPECT_EQ(eil_ts_tile_size_B(&info, TS_MODE_128B, false), 64u);
   EXPECT_EQ(eil_ts_tile_size_B(&info, TS_MODE_256B, true), 64u);
   EXPECT_EQ(ts.mode, TS_MODE_128B);
   EXPECT_EQ(ts.size_B, align(DIV_ROUND_UP(496u * 4u * 300u, 64u * 8u / 4u), 256u));
}

TEST(TileStatus, TwoBitsPerTile)
{
   struct etna_core_info info = make_core_info(no_supertile);

   etna_core_enable_feature(&info, ETNA_FEATURE_2BITPERTILE);

   struct eil_ts_layout ts = make_ts(&info, EIL_TILING_TILED, 496, 1, 0, false);

   EXPECT_EQ(eil_ts_bits_per_tile(&info), 2u);
   EXPECT_EQ(ts.size_B, align(DIV_ROUND_UP(496u * 4u * 300u, 64u * 8u / 2u), 256u));
}

TEST(TileStatus, AlignedPerPixelPipe)
{
   struct etna_core_info info = make_core_info(rs_dual);
   struct eil_ts_layout ts = make_ts(&info, EIL_TILING_MULTI_TILED, 496, 1, 0, false);

   /* Two pixel pipes pad the height to 304 */
   EXPECT_EQ(ts.size_B, align(DIV_ROUND_UP(496u * 4u * 304u, 64u * 8u / 4u), 2u * 256u));
}

TEST(TileStatus, SmallMsaa)
{
   struct etna_core_info info = make_core_info(no_supertile);

   struct eil_ts_layout ts = make_ts(&info, EIL_TILING_TILED, 496, 4, 0, true);
   EXPECT_EQ(ts.mode, TS_MODE_128B);

   etna_core_enable_feature(&info, ETNA_FEATURE_SMALL_MSAA);

   EXPECT_EQ(eil_ts_tile_size_B(&info, TS_MODE_128B, false), 64u);
   EXPECT_EQ(eil_ts_tile_size_B(&info, TS_MODE_128B, true), 256u);

   ts = make_ts(&info, EIL_TILING_TILED, 496, 4, 0, true);
   EXPECT_EQ(ts.mode, TS_MODE_256B);
   EXPECT_EQ(ts.size_B, align(DIV_ROUND_UP(992u * 4u * 600u, 256u * 8u / 4u), 256u));

   ts = make_ts(&info, EIL_TILING_TILED, 496, 4, 0, false);
   EXPECT_EQ(ts.mode, TS_MODE_128B);
   EXPECT_EQ(ts.size_B, align(DIV_ROUND_UP(992u * 4u * 600u, 256u * 8u / 4u), 256u));
}

TEST(TileStatus, Cache128B256BPerLine)
{
   struct etna_core_info info = make_core_info(blt_single);

   etna_core_enable_feature(&info, ETNA_FEATURE_2BITPERTILE);
   etna_core_enable_feature(&info, ETNA_FEATURE_CACHE128B256BPERLINE);

   EXPECT_EQ(eil_ts_bits_per_tile(&info), 4u);
   EXPECT_EQ(eil_ts_tile_size_B(&info, TS_MODE_128B, false), 128u);
   EXPECT_EQ(eil_ts_tile_size_B(&info, TS_MODE_256B, false), 256u);

   struct eil_ts_layout ts = make_ts(&info, EIL_TILING_TILED, 496, 1, 0, false);
   EXPECT_EQ(ts.mode, TS_MODE_128B);
   EXPECT_EQ(ts.size_B, align(DIV_ROUND_UP(496u * 4u * 300u, 128u * 8u / 4u), 256u));

   ts = make_ts(&info, EIL_TILING_TILED, 496, 1, 0, true);
   EXPECT_EQ(ts.mode, TS_MODE_256B);
   EXPECT_EQ(ts.size_B, align(DIV_ROUND_UP(496u * 4u * 300u, 256u * 8u / 4u), 256u));
}

TEST(TileStatus, ModifierFixesTheMode)
{
   struct etna_core_info info = make_core_info(blt_single);

   etna_core_enable_feature(&info, ETNA_FEATURE_CACHE128B256BPERLINE);

   struct eil_ts_layout ts = make_ts(&info, EIL_TILING_TILED, 496, 1, VIVANTE_MOD_TS_128_4, true);
   EXPECT_EQ(ts.mode, TS_MODE_128B);

   ts = make_ts(&info, EIL_TILING_TILED, 496, 1, VIVANTE_MOD_TS_256_4, false);
   EXPECT_EQ(ts.mode, TS_MODE_256B);
}

TEST(TileStatus, LinearNeeds256ByteStride)
{
   struct etna_core_info info = make_core_info(blt_single);

   etna_core_enable_feature(&info, ETNA_FEATURE_CACHE128B256BPERLINE);

   struct eil_ts_layout ts = make_ts(&info, EIL_TILING_LINEAR, 496, 1, 0, true);
   EXPECT_EQ(ts.mode, TS_MODE_128B);

   ts = make_ts(&info, EIL_TILING_LINEAR, 512, 1, 0, true);
   EXPECT_EQ(ts.mode, TS_MODE_256B);
}

static const enum pipe_format test_formats[] = {
   PIPE_FORMAT_R8_UNORM,           PIPE_FORMAT_R8G8_UNORM,         PIPE_FORMAT_R8G8B8A8_UNORM,
   PIPE_FORMAT_R16G16B16A16_FLOAT, PIPE_FORMAT_R32G32B32A32_FLOAT, PIPE_FORMAT_DXT1_RGB,
   PIPE_FORMAT_Z16_UNORM,          PIPE_FORMAT_Z32_FLOAT,          PIPE_FORMAT_Z24_UNORM_S8_UINT,
};

static const unsigned test_sizes[] = {
   1, 4, 16, 31, 32, 64, 127, 128, 256, 512, 1024, 2048,
};

static const enum eil_usage test_usages[] = {
   EIL_USAGE_SAMPLED,       EIL_USAGE_RENDER_TARGET,
   EIL_USAGE_DEPTH_STENCIL, (enum eil_usage)(EIL_USAGE_SAMPLED | EIL_USAGE_RENDER_TARGET),
   EIL_USAGE_LINEAR,        EIL_USAGE_SCANOUT,
};

static const unsigned test_samples[] = {1, 2, 4};

static void
validate_layout(const struct eil_layout *layout, const struct eil_layout_init_info *init)
{
   unsigned blocksize = util_format_get_blocksize(init->format);
   unsigned xscale = init->samples > 1 ? 2 : 1;
   unsigned yscale = init->samples > 2 ? 2 : 1;
   uint64_t end = 0;

   /* A 128 bit texel is stored as two 64 bit texels */
   if (init->format == PIPE_FORMAT_R32G32B32A32_FLOAT)
      blocksize /= 2;

   for (unsigned level = 0; level < init->levels; level++) {
      const unsigned width = u_minify(init->width_px, level) * xscale;
      const unsigned height = u_minify(init->height_px, level) * yscale;

      EXPECT_GE(layout->padded_widths_sa[level], width);
      EXPECT_GE(layout->padded_heights_sa[level], height);
      EXPECT_GE(layout->row_strides_B[level],
                util_format_get_nblocksx(init->format, width) * blocksize);
      EXPECT_GE(layout->layer_strides_B[level],
                (uint64_t)layout->row_strides_B[level] *
                   util_format_get_nblocksy(init->format, height));

      /* Levels must not overlap */
      EXPECT_GE(layout->level_offsets_B[level], end);
      EXPECT_EQ(layout->level_offsets_B[level] % 64, 0u);
      end = layout->level_offsets_B[level] + layout->level_sizes_B[level];
   }

   EXPECT_GE(layout->size_B, end);
}

TEST(Combinatorial, LevelsNeverOverlap)
{
   for (const auto &gpu_cfg : test_gpu_configs) {
      const struct etna_core_info info = make_core_info(gpu_cfg);

      for (enum pipe_format format : test_formats) {
         const bool is_compressed = util_format_is_compressed(format);
         const bool is_depth = util_format_is_depth_or_stencil(format);

         for (unsigned width : test_sizes) {
            for (unsigned height : test_sizes) {
               for (enum eil_usage usage : test_usages) {
                  const bool is_rt = usage & EIL_USAGE_RENDER_TARGET;
                  const bool is_zs = usage & EIL_USAGE_DEPTH_STENCIL;

                  if (is_compressed && (is_rt || is_zs))
                     continue;
                  if (is_zs && !is_depth)
                     continue;
                  if (is_rt && is_depth)
                     continue;

                  for (unsigned samples : test_samples) {
                     if (samples > 1 && !is_rt && !is_zs)
                        continue;

                     const unsigned max_levels = util_logbase2(MAX2(width, height)) + 1;

                     for (unsigned levels : {1u, max_levels}) {
                        struct eil_layout_init_info init =
                           make_init(width, height, levels, format, usage,
                                     eil_select_tiling(&info, format, samples, usage));
                        struct eil_layout layout;

                        init.samples = samples;

                        SCOPED_TRACE(testing::Message()
                                     << gpu_cfg.name << " " << util_format_short_name(format) << " "
                                     << width << "x" << height << " usage " << usage << " samples "
                                     << samples << " levels " << levels);

                        ASSERT_TRUE(eil_layout_init(&info, &layout, &init));
                        validate_layout(&layout, &init);
                     }
                  }
               }
            }
         }
      }
   }
}
