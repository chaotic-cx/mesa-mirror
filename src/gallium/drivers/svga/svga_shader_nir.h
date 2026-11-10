/*
 * Copyright (c) 2026 Broadcom. All Rights Reserved.
 * The term “Broadcom” refers to Broadcom Inc.
 * and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */

#ifndef SVGA_SHADER_NIR_H
#define SVGA_SHADER_NIR_H

#include "compiler/nir/nir.h"

struct svga_compile_key;
struct svga_context;
struct svga_shader;
struct svga_shader_info;
struct svga_shader_variant;
struct nir_shader;

/**
 * Collects basic information of the specified NIR shader into an
 * IR-neutral struct svga_shader_info, mirroring what
 * svga_tgsi_scan_shader() does for the TGSI path. Takes the NIR shader
 * and output info separately (rather than always reading shader->nir/
 * shader->info) so callers can rescan a lowered clone of the shader's
 * NIR without disturbing the original.
 */
void
svga_nir_scan_shader(struct svga_shader *shader,
                     const struct nir_shader *nir,
                     struct svga_shader_info *info);

/**
 * Recompile a shader straight from its retained NIR (shader->nir), used
 * when the SVGA_NIR debug option is enabled. The real NIR->VGPU10 (DXBC)
 * emitter is not written yet (see svga_nir_to_dxbc(), in svga_nir_to_dxbc.c,
 * currently just a debug_printf placeholder), so for now this converts a
 * fresh clone to TGSI and hands it to the existing TGSI->VGPU10 compiler --
 * this is the seam the real emitter will replace without needing to change
 * svga_compile_shader()'s callers.
 */
struct svga_shader_variant *
svga_nir_compile_shader(struct svga_context *svga,
                        struct svga_shader *shader,
                        const struct svga_compile_key *key);

/**
 * Compile the stand-in for a shader compiled from NIR that failed to
 * compile or came out too large, see svga_compile_shader().
 */
struct svga_shader_variant *
svga_nir_compile_dummy_shader(struct svga_context *svga,
                              struct svga_shader *shader,
                              const struct svga_compile_key *key);

/**
 * True if the shader itself writes clip distances, which then are carried
 * to the next stage and to stream out by a shadow copy. The clip distances
 * made up for legacy user clip planes, see svga_nir_lower_clip_planes(),
 * are not, as on the TGSI path.
 */
bool
svga_nir_shader_writes_clip_dist(const struct svga_shader *shader);

unsigned
svga_nir_get_var_len(const struct nir_shader *nir, nir_variable *var);

unsigned
svga_nir_get_var_list_count(const struct nir_shader *nir,
                            nir_variable_mode mode);

#endif /* SVGA_SHADER_NIR_H */
