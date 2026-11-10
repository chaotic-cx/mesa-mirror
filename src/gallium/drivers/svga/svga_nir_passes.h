/*
 * Copyright (c) 2026 Broadcom. All Rights Reserved.
 * The term “Broadcom” refers to Broadcom Inc.
 * and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */

#ifndef SVGA_NIR_PASSES_H
#define SVGA_NIR_PASSES_H

#include "compiler/nir/nir.h"

struct pipe_screen;
struct svga_compile_key;

/**
 * The NIR->NIR lowering and optimization passes svga runs before handing a
 * shader to svga_nir_to_dxbc(). Keeping them here means the translator only
 * ever sees NIR in the shape it expects.
 */

/* General optimization loop, matching the one nir_to_tgsi runs. */
void
svga_nir_optimize(struct nir_shader *nir, struct pipe_screen *screen);

/* Forces the algebraic-lowering options the translator relies on. */
void
svga_nir_fix_options(struct pipe_screen *screen, struct nir_shader *nir);

/* Which variable modes must not be indirectly indexed. */
nir_variable_mode
svga_nir_no_indirects_mask(struct nir_shader *nir,
                           struct pipe_screen *screen);

/* Filter for nir_lower_alu_to_scalar(). */
bool
svga_nir_scalarize_cb(const nir_instr *instr, const void *data);

/* Writemask filter for nir_lower_vec_to_regs(). */
bool
svga_nir_vec_to_mov_writemask_cb(const nir_instr *instr, unsigned writemask,
                                 const void *data);

/* Rewrites TXP into a divide plus a plain texture lookup. */
bool
svga_nir_lower_txp(nir_shader *nir);

struct svga_nir_lower_psize_options {
   /* Sprite origin is upper left on the device; flip when GL asks for
    * lower left.
    */
   bool sprite_origin_lower_left;

   /* Which texture coordinates the point sprite should fill in. */
   unsigned point_coord_enable;

   /* Anti-aliased points: texcoord 0 also carries the smoothing
    * threshold distance in .z, see svga_nir_lower_aapoint().
    */
   bool aa_point;

   /* Constant buffer 0 slot holding the inverse viewport and the
    * maximum point size.
    */
   unsigned const_index;
};

/* Rewrites a point-emitting geometry shader to emit quads, so wide
 * points and point sprites work.
 */
bool
svga_nir_lower_psize(nir_shader *nir,
                     const struct svga_nir_lower_psize_options *options);

/* Anti-aliases a point: the fragment is discarded outside the circle, and
 * the alpha is scaled by the coverage near its edge. Reads the point
 * coordinate and threshold the geometry shader writes to texcoord 0.
 */
bool
svga_nir_lower_aapoint(nir_shader *nir);

struct svga_nir_lower_tex_state {
   /* Texture units whose shadow comparison the shader does itself, so
    * the sampler must be bound without one.
    */
   unsigned shadow_compare_units;
};

/* Expands a dynamically indexed sampler into a branch over the array,
 * since VGPU10 names the sampler in the instruction's operands and so
 * needs a compile-time constant.
 */
bool
svga_nir_lower_indexed_samplers(nir_shader *nir);

/* Expands a load from a dynamically indexed UBO array into a branch over
 * its elements, since the buffer must be a literal in the operand.
 */
bool
svga_nir_lower_indexed_ubos(nir_shader *nir);

/* Expands an access to a dynamically indexed image array into a branch
 * over its elements, since the image unit must be a literal.
 */
bool
svga_nir_lower_indexed_images(nir_shader *nir);

/* Expands an access to a dynamically indexed SSBO array into a branch
 * over its elements, since the buffer must be a literal.
 */
bool
svga_nir_lower_indexed_ssbos(nir_shader *nir);

/* Texture lowering nir_lower_tex does not cover: txf's LOD placement,
 * unnormalized coordinates, shadow compares VGPU10 can't express, and
 * the sampler view swizzle.
 */
bool
svga_nir_lower_tex(nir_shader *nir, const struct svga_compile_key *key,
                   struct svga_nir_lower_tex_state *state);

/* Only the sampler view swizzle of svga_nir_lower_tex(). */
bool
svga_nir_lower_tex_swizzle(nir_shader *nir,
                           const struct svga_compile_key *key);

/* Scales unnormalized texture coordinates with the texture size
 * constants at const_index, for VGPU9.
 */
bool
svga_nir_normalize_rect_coords(nir_shader *nir,
                               const struct svga_compile_key *key,
                               unsigned const_index);

/* Splits 64-bit values into pairs of 32-bit components. */
bool
svga_nir_lower_64bit_to_vec2(nir_shader *nir);

/* Represents a GS's PrimitiveID as an input rather than a system value. */
bool
svga_nir_lower_primid_sysval_to_input(nir_shader *nir);

/* atomic_pre_dec becomes a post-decrement plus an adjustment. */
bool
svga_nir_lower_atomic_pre_dec(nir_shader *nir);

/* Computes clip distances for the enabled legacy user clip planes, with
 * the coefficients read from constant buffer 0 at clip_plane_index. The
 * outputs they are written to start at output_base.
 */
bool
svga_nir_lower_clip_planes(nir_shader *nir, unsigned enables,
                           unsigned clip_plane_index, unsigned output_base);

/* Selects the back color for back-facing primitives (light_twoside). */
bool
svga_nir_lower_two_sided_color(nir_shader *nir);

/* Discards fragments whose color 0 alpha fails func (SVGA3D_CMP_x)
 * against ref.
 */
bool
svga_nir_lower_alpha_test(nir_shader *nir, unsigned func, float ref);

/* Writes white to every color output, for the logic op emulation.
 * Works on the output variables.
 */
bool
svga_nir_lower_white_fragments(nir_shader *nir);

/* Flips the t of gl_PointCoord, and of the texcoords in
 * sprite_coord_enable, for a lower left sprite origin. Works on the
 * input variables.
 */
bool
svga_nir_flip_point_coord(nir_shader *nir, unsigned sprite_coord_enable);

/* Maps the vertex attributes in range_mask from [0,1] to [-1,1], and
 * sets the w of those in w_1_mask to 1. Works on the input variables.
 */
bool
svga_nir_adjust_vertex_attribs(nir_shader *nir, unsigned range_mask,
                               unsigned w_1_mask);

/* Stores a copy of the position to output register so_index, as the
 * shader wrote it, for stream out.
 */
bool
svga_nir_lower_position_shadow(nir_shader *nir, unsigned so_index);

/* gl_VertexID becomes vertex_id_zero_base plus the driver's bias constant
 * at bias_index in constant buffer 0, or no bias if bias_index is -1.
 */
bool
svga_nir_lower_vertex_id(nir_shader *nir, int bias_index);

/* Applies the viewport prescale to the final vertex position. A geometry
 * shader with num_prescale > 1 (it writes gl_ViewportIndex) takes the
 * scale/translate pair of the viewport each vertex is emitted to.
 */
bool
svga_nir_lower_vertex_prescale(nir_shader *nir, unsigned prescale_index,
                               unsigned num_prescale);

/* Takes the vertex position the draw module wrote in window coordinates
 * back to clip coordinates, with the inverse viewport at viewport_index
 * in constant buffer 0.
 */
bool
svga_nir_lower_undo_viewport(nir_shader *nir, unsigned viewport_index);

/* Gives a vertex shader with no outputs a position of (0, 0, 0, 1). */
bool
svga_nir_add_vertex_position(nir_shader *nir);

/* Maps the vertex position's z to VGPU9's depth range, where there is
 * no prescale to do it.
 */
bool
svga_nir_lower_vgpu9_depth(nir_shader *nir);

/* The two halves of a hull shader. VGPU10 runs a control point phase and a
 * fork (patch constant) phase, so a TCS is compiled once for each, with
 * the other phase's output stores stripped.
 */
bool
svga_nir_lower_patch_constant_output(nir_shader *nir);

bool
svga_nir_lower_control_point_output(nir_shader *nir);

/* Strips the other phase's outputs from a clone of the TCS. */
bool
svga_nir_lower_tcs_phase(nir_shader *nir, bool control_point_phase);

/* Redirects reads of a TCS's outputs to shadow temporaries, since VGPU10
 * cannot read an output register.
 */
bool
svga_nir_lower_load_output(nir_shader *nir);

#endif /* SVGA_NIR_PASSES_H */
