/*
 * Copyright (c) Qualcomm Technologies, Inc. and/or its susidiaries.
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"

static const char *texop_names[] = {
#define ENUM(n) [nir_texop_ ## n] = #n
   ENUM(tex),
   ENUM(txb),
   ENUM(txl),
   ENUM(txd),
   ENUM(txf),
   ENUM(txf_ms),
   ENUM(txf_ms_fb),
   ENUM(txf_ms_mcs_intel),
   ENUM(txs),
   ENUM(lod),
   ENUM(tg4),
   ENUM(query_levels),
   ENUM(texture_samples),
   ENUM(samples_identical),
   ENUM(tex_prefetch),
   ENUM(lod_bias),
   ENUM(fragment_fetch_amd),
   ENUM(fragment_mask_fetch_amd),
   ENUM(descriptor_amd),
   ENUM(sampler_descriptor_amd),
   ENUM(image_min_lod_agx),
   ENUM(has_custom_border_color_agx),
   ENUM(custom_border_color_agx),
   ENUM(hdr_dim_nv),
   ENUM(tex_type_nv),
   ENUM(sample_pos_nv),
   ENUM(dual_pan),
   ENUM(gradient_pan),
   ENUM(sample_weighted_qcom),
   ENUM(box_filter_qcom),
   ENUM(block_match_sad_qcom),
   ENUM(block_match_ssd_qcom),
   ENUM(txs_lod0_intel),
   ENUM(resinfo_intel),
   ENUM(sparse_residency_intel),
   ENUM(sparse_residency_txf_intel),
#undef ENUM
};


const char *
nir_texop_name(nir_texop op)
{
   assert(op < ARRAY_SIZE(texop_names));
   return texop_names[op];
}

nir_texop
nir_texop_from_name(const char *name)
{
   for (unsigned i = 0; i < ARRAY_SIZE(texop_names); i++)
      if (!strcmp(name, texop_names[i]))
         return i;
   return nir_texop_count;
}

static const char *src_type_names[] = {
#define ENUM(n) [nir_tex_src_ ## n] = #n
   ENUM(coord),
   ENUM(projector),
   ENUM(comparator),
   ENUM(offset),
   ENUM(bias),
   ENUM(lod),
   ENUM(min_lod),
   ENUM(max_lod_kk),
   ENUM(lod_bias_min_agx),
   ENUM(ms_index),
   ENUM(ms_mcs_intel),
   ENUM(ddx),
   ENUM(ddy),
   ENUM(texture_deref),
   ENUM(sampler_deref),
   ENUM(texture_offset),
   ENUM(sampler_offset),
   ENUM(texture_handle),
   ENUM(sampler_handle),
   ENUM(texture_heap_offset),
   ENUM(sampler_heap_offset),
   ENUM(sampler_deref_intrinsic),
   ENUM(texture_deref_intrinsic),
   ENUM(plane),
   ENUM(backend1),
   ENUM(backend2),
   ENUM(var_handle_pan),
   ENUM(var_buf_offset_pan),
   ENUM(ref_coord),
   ENUM(texture_2_deref),
   ENUM(sampler_2_deref),
   ENUM(texture_2_handle),
   ENUM(sampler_2_handle),
   ENUM(texture_2_heap_offset),
   ENUM(sampler_2_heap_offset),
   ENUM(block_size),
   ENUM(box_size),
};

const char *
nir_tex_src_type_name(nir_tex_src_type t)
{
   assert(t < ARRAY_SIZE(src_type_names));
   return src_type_names[t];
}

nir_tex_src_type
nir_tex_src_type_from_name(const char *name)
{
   for (unsigned i = 0; i < ARRAY_SIZE(src_type_names); i++)
      if (!strcmp(name, src_type_names[i]))
         return i;
   return nir_num_tex_src_types;
}

UNUSED
static void
build_asserts(void)
{
   STATIC_ASSERT(ARRAY_SIZE(texop_names) == nir_texop_count);
   STATIC_ASSERT(ARRAY_SIZE(src_type_names) == nir_num_tex_src_types);
}
