/*
 * Copyright (c) 2026 Broadcom. All Rights Reserved.
 * The term “Broadcom” refers to Broadcom Inc.
 * and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */

#ifndef SVGA_NIR_H
#define SVGA_NIR_H

struct svga_context;
struct svga_shader;
struct svga_shader_info;
struct svga_shader_const_offset;
struct svga_shader_variant;
struct svga_compile_key;
struct nir_shader;

/**
 * Translates the NIR shader to VGPU10 ("dxbc") tokens and returns a new
 * shader variant. Takes the NIR as svga_nir_compile_shader() lowers it.
 */
struct svga_shader_variant *
svga_nir_to_dxbc(struct svga_context *svga,
                 struct nir_shader *nir,
                 const struct svga_shader *shader,
                 const struct svga_shader_info *shader_info,
                 const struct svga_compile_key *key,
                 const struct svga_shader_const_offset *const_offsets,
                 void *options);

/**
 * Translates the NIR shader to VGPU9 (SM3.0) tokens and returns a new
 * shader variant, the VGPU9 counterpart of svga_nir_to_dxbc(). Takes
 * the NIR as svga_nir_compile_shader() lowers it.
 */
struct svga_shader_variant *
svga_nir_to_vgpu9(struct svga_context *svga,
                  struct nir_shader *nir,
                  const struct svga_shader *shader,
                  const struct svga_shader_info *shader_info,
                  const struct svga_compile_key *key,
                  const struct svga_shader_const_offset *const_offsets);

#endif /* SVGA_NIR_H */
