/*
 * Copyright (c) 2012-2015 Etnaviv Project
 * Copyright © 2026 Igalia S.L.
 * SPDX-License-Identifier: MIT
 */

#include <string.h>

#include "eil.h"

#include "drm-uapi/drm_fourcc.h"
#include "hw/common_3d.xml.h"
#include "util/format/u_format.h"
#include "util/macros.h"
#include "util/u_math.h"

/* Levels are aligned to 64 bytes so the PE can render to them. */
#define EIL_PE_ALIGNMENT 64
#define EIL_TS_ALIGNMENT 0x100

static bool
eil_samples_to_xyscale(unsigned samples, unsigned *xscale, unsigned *yscale)
{
   switch (samples) {
   case 0:
   case 1:
      *xscale = 1;
      *yscale = 1;
      return true;
   case 2:
      *xscale = 2;
      *yscale = 1;
      return true;
   case 4:
      *xscale = 2;
      *yscale = 2;
      return true;
   default:
      return false;
   }
}

/* The usage does not tell if the image ends up as a texture, a render target
 * or both. This matters because some GPUs have no tiling that both the TE
 * and the PE can use.
 *
 * Depth/stencil buffers are expected to always be used by the PE. Any other
 * image is expected to be used as a texture at some point. So depth/stencil
 * gets a render compatible tiling and everything else a texture compatible
 * one.
 */
enum eil_tiling
eil_select_tiling(const struct etna_core_info *info, enum pipe_format format, unsigned samples,
                  enum eil_usage usage)
{
   const bool can_supertile = etna_core_has_feature(info, ETNA_FEATURE_SUPER_TILED);
   const bool pe_multitiled = eil_pe_multitiled(info);
   unsigned tiling = EIL_TILING_TILED;

   if (usage & EIL_USAGE_DEPTH_STENCIL) {
      if (pe_multitiled)
         tiling |= EIL_TILING_BIT_MULTI;
      if (can_supertile)
         tiling |= EIL_TILING_BIT_SUPER;
   } else if (can_supertile && etna_core_has_feature(info, ETNA_FEATURE_SUPERTILED_TEXTURE) &&
              eil_format_hw_tileable(info, format)) {
      tiling |= EIL_TILING_BIT_SUPER;
   }

   if (samples > 1 && (usage & (EIL_USAGE_RENDER_TARGET | EIL_USAGE_DEPTH_STENCIL))) {
      if (pe_multitiled)
         tiling |= EIL_TILING_BIT_MULTI;
      if (can_supertile)
         tiling |= EIL_TILING_BIT_SUPER;
   }

   /* 128 bit formats need to be CPU tiled specially */
   if (eil_format_is_emulated_128bit(format))
      tiling = EIL_TILING_TILED;

   /* Scanout without a modifier and linear usage get a linear image.
    * Compressed textures have their own blocks.
    */
   if ((usage & (EIL_USAGE_LINEAR | EIL_USAGE_SCANOUT)) || util_format_is_compressed(format))
      tiling = EIL_TILING_LINEAR;

   return (enum eil_tiling)tiling;
}

enum eil_modifier_priority {
   EIL_MODIFIER_PRIORITY_INVALID = 0,
   EIL_MODIFIER_PRIORITY_LINEAR,
   EIL_MODIFIER_PRIORITY_SPLIT_TILED,
   EIL_MODIFIER_PRIORITY_SPLIT_SUPER_TILED,
   EIL_MODIFIER_PRIORITY_TILED,
   EIL_MODIFIER_PRIORITY_SUPER_TILED,
};

static const uint64_t eil_priority_to_modifier[] = {
   [EIL_MODIFIER_PRIORITY_INVALID] = DRM_FORMAT_MOD_INVALID,
   [EIL_MODIFIER_PRIORITY_LINEAR] = DRM_FORMAT_MOD_LINEAR,
   [EIL_MODIFIER_PRIORITY_SPLIT_TILED] = DRM_FORMAT_MOD_VIVANTE_SPLIT_TILED,
   [EIL_MODIFIER_PRIORITY_SPLIT_SUPER_TILED] = DRM_FORMAT_MOD_VIVANTE_SPLIT_SUPER_TILED,
   [EIL_MODIFIER_PRIORITY_TILED] = DRM_FORMAT_MOD_VIVANTE_TILED,
   [EIL_MODIFIER_PRIORITY_SUPER_TILED] = DRM_FORMAT_MOD_VIVANTE_SUPER_TILED,
};

uint64_t
eil_select_modifier(const struct etna_core_info *info, enum pipe_format format,
                    const uint64_t *modifiers, unsigned count, bool shared_ts)
{
   const bool can_supertile =
      etna_core_has_feature(info, ETNA_FEATURE_SUPER_TILED) && eil_format_hw_tileable(info, format);
   const bool pe_multitiled = eil_pe_multitiled(info);
   enum eil_modifier_priority prio = EIL_MODIFIER_PRIORITY_INVALID;
   uint64_t best_modifier, base_modifier;

   for (unsigned i = 0; i < count; i++) {
      switch (modifiers[i] & ~VIVANTE_MOD_EXT_MASK) {
      case DRM_FORMAT_MOD_VIVANTE_SUPER_TILED:
         if (pe_multitiled || !can_supertile)
            break;
         prio = MAX2(prio, EIL_MODIFIER_PRIORITY_SUPER_TILED);
         break;
      case DRM_FORMAT_MOD_VIVANTE_TILED:
         if (pe_multitiled)
            break;
         prio = MAX2(prio, EIL_MODIFIER_PRIORITY_TILED);
         break;
      case DRM_FORMAT_MOD_VIVANTE_SPLIT_SUPER_TILED:
         if (info->gpu.pixel_pipes < 2 || !can_supertile)
            break;
         prio = MAX2(prio, EIL_MODIFIER_PRIORITY_SPLIT_SUPER_TILED);
         break;
      case DRM_FORMAT_MOD_VIVANTE_SPLIT_TILED:
         if (info->gpu.pixel_pipes < 2)
            break;
         prio = MAX2(prio, EIL_MODIFIER_PRIORITY_SPLIT_TILED);
         break;
      case DRM_FORMAT_MOD_LINEAR:
         prio = MAX2(prio, EIL_MODIFIER_PRIORITY_LINEAR);
         break;
      case DRM_FORMAT_MOD_INVALID:
      default:
         break;
      }
   }

   best_modifier = base_modifier = eil_priority_to_modifier[prio];

   if (!shared_ts || !etna_core_has_feature(info, ETNA_FEATURE_FAST_CLEAR))
      return best_modifier;

   /* Make a second pass to try and find the best TS modifier if any. */
   for (unsigned i = 0; i < count; i++) {
      if ((modifiers[i] & ~VIVANTE_MOD_EXT_MASK) == base_modifier)
         if ((modifiers[i] & VIVANTE_MOD_TS_MASK) > (best_modifier & VIVANTE_MOD_TS_MASK))
            best_modifier = modifiers[i];
   }

   /* If no modifier with TS was found, there is no point in looking further,
    * as compression depends on TS.
    */
   if (best_modifier == base_modifier)
      return best_modifier;

   /* Make a third pass to find a modifier allowing compression. */
   base_modifier = best_modifier;
   for (unsigned i = 0; i < count; i++) {
      if ((modifiers[i] & ~VIVANTE_MOD_COMP_MASK) == base_modifier)
         if ((modifiers[i] & VIVANTE_MOD_COMP_MASK) > (best_modifier & VIVANTE_MOD_COMP_MASK))
            best_modifier = modifiers[i];
   }

   return best_modifier;
}

static bool
eil_usage_is_sampler_only(enum eil_usage usage)
{
   return (usage & (EIL_USAGE_SAMPLED | EIL_USAGE_RENDER_TARGET | EIL_USAGE_DEPTH_STENCIL |
                    EIL_USAGE_BLENDABLE)) == EIL_USAGE_SAMPLED;
}

/* Compute the level alignment (in samples) and the texture sampler HALIGN
 * value for a tiling.
 */
static void
eil_get_padding(const struct etna_core_info *info, const struct eil_layout_init_info *init,
                unsigned msaa_xscale, unsigned msaa_yscale, unsigned *padding_x,
                unsigned *padding_y, uint8_t *halign)
{
   const bool use_blt = etna_core_has_feature(info, ETNA_FEATURE_BLT_ENGINE);
   const unsigned pixel_pipes = info->gpu.pixel_pipes;

   /* With the TEXTURE_HALIGN feature we can always align to the width of the
    * resolve engine. Without it, images used only as textures must not be
    * aligned. With the BLT engine there is never RS alignment.
    */
   const bool rs_align = !use_blt && (!eil_usage_is_sampler_only(init->usage) ||
                                      etna_core_has_feature(info, ETNA_FEATURE_TEXTURE_HALIGN));

   /* Compressed textures are padded to their block size, which the format
    * helpers take care of.
    */
   if (util_format_is_compressed(init->format)) {
      assert(init->tiling == EIL_TILING_LINEAR);
      *padding_x = 1;
      *padding_y = 1;
      *halign = TEXTURE_HALIGN_FOUR;
      return;
   }

   /* The RS needs a width that is a multiple of 16 and a height that is a
    * multiple of 4. A tile is 4x4 and a super tile 64x64 pixels. A multi-tiled
    * image splits its height over the pixel pipes.
    */
   switch (init->tiling) {
   case EIL_TILING_LINEAR:
      *padding_x = rs_align ? 16 : 4;
      *padding_y = !use_blt ? 4 : 1;
      *halign = rs_align ? TEXTURE_HALIGN_SIXTEEN : TEXTURE_HALIGN_FOUR;
      break;
   case EIL_TILING_TILED:
      *padding_x = rs_align ? 16 * msaa_xscale : 4;
      *padding_y = 4 * msaa_yscale;
      *halign = rs_align ? TEXTURE_HALIGN_SIXTEEN : TEXTURE_HALIGN_FOUR;
      break;
   case EIL_TILING_SUPER_TILED:
      *padding_x = 64;
      *padding_y = 64;
      *halign = TEXTURE_HALIGN_SUPER_TILED;
      break;
   case EIL_TILING_MULTI_TILED:
      *padding_x = 16 * msaa_xscale;
      *padding_y = 4 * msaa_yscale * pixel_pipes;
      *halign = TEXTURE_HALIGN_SPLIT_TILED;
      break;
   case EIL_TILING_MULTI_SUPER_TILED:
      *padding_x = 64;
      *padding_y = 64 * pixel_pipes;
      *halign = TEXTURE_HALIGN_SPLIT_SUPER_TILED;
      break;
   default:
      UNREACHABLE("Unhandled tiling");
   }
}

bool
eil_layout_init(const struct etna_core_info *info, struct eil_layout *layout,
                const struct eil_layout_init_info *init)
{
   const bool is_import = init->is_import;
   const enum pipe_format format = is_import ? init->format : eil_format_emulated(init->format);
   const bool is_128bit = !is_import && eil_format_is_emulated_128bit(init->format);
   unsigned msaa_xscale, msaa_yscale;
   unsigned padding_x, padding_y;
   unsigned width = init->width_px;
   unsigned height = init->height_px;
   unsigned depth = init->depth_px;
   uint64_t size = 0;

   assert(init->levels <= EIL_MAX_MIP_LEVELS);

   if (!eil_samples_to_xyscale(init->samples, &msaa_xscale, &msaa_yscale))
      return false;

   memset(layout, 0, sizeof(*layout));

   eil_get_padding(info, init, msaa_xscale, msaa_yscale, &padding_x, &padding_y, &layout->halign);

   for (unsigned level = 0; level < init->levels; level++) {
      const unsigned padded_width = align(width * msaa_xscale, padding_x);
      const unsigned padded_height = align(height * msaa_yscale, padding_y);
      unsigned stride = util_format_get_stride(format, padded_width);

      if (level == 0 && is_import) {
         if (init->row_stride_B < stride)
            return false;

         stride = init->row_stride_B;
      }

      const uint64_t layer_stride = util_format_get_2d_size(format, stride, padded_height);
      uint64_t level_size = layer_stride * init->array_size;

      /* A 128 bit texel is stored as two 64 bit texels */
      if (is_128bit)
         level_size *= 2;

      layout->level_offsets_B[level] = size;
      layout->level_sizes_B[level] = level_size;
      layout->layer_strides_B[level] = layer_stride;
      layout->row_strides_B[level] = stride;
      layout->padded_widths_sa[level] = padded_width;
      layout->padded_heights_sa[level] = padded_height;

      size += align64(level_size, EIL_PE_ALIGNMENT) * depth;

      width = u_minify(width, 1);
      height = u_minify(height, 1);
      depth = u_minify(depth, 1);
   }

   if (size > UINT32_MAX)
      return false;

   layout->size_B = size;

   return true;
}

void
eil_ts_layout_init(const struct etna_core_info *info, struct eil_ts_layout *ts,
                   const struct eil_ts_layout_init_info *init)
{
   const bool is_msaa = init->samples > 1;
   const unsigned bits_per_tile = eil_ts_bits_per_tile(info);
   const uint64_t ts_modifier = init->modifier & VIVANTE_MOD_TS_MASK;
   uint8_t mode = TS_MODE_128B;

   if (etna_core_has_feature(info, ETNA_FEATURE_CACHE128B256BPERLINE)) {
      if (ts_modifier == VIVANTE_MOD_TS_128_4) {
         mode = TS_MODE_128B;
      } else if (ts_modifier == VIVANTE_MOD_TS_256_4) {
         mode = TS_MODE_256B;
      } else if (init->compression &&
                 (init->tiling != EIL_TILING_LINEAR || init->row_stride_B % 256 == 0)) {
         /* Without a TS modifier TS is only internal, so we can choose the
          * mode to use freely. Enable 256B ts mode with compression, as it
          * improves performance. The size of the resource might also determine
          * if we want to use it or not.
          */
         mode = TS_MODE_256B;
      }
   } else if (etna_core_has_feature(info, ETNA_FEATURE_SMALL_MSAA) && is_msaa &&
              init->compression) {
      mode = TS_MODE_256B;
   }

   const unsigned tile_size = eil_ts_tile_size_B(info, mode, is_msaa);
   /* Image bytes that one byte of tile status covers */
   const unsigned covered_B = tile_size * 8 / bits_per_tile;

   ts->mode = mode;
   ts->size_B = align64(DIV_ROUND_UP(init->layer_stride_B, covered_B),
                        EIL_TS_ALIGNMENT * info->gpu.pixel_pipes);
}
