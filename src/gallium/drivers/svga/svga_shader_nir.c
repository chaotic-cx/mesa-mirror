/*
 * Copyright (c) 2026 Broadcom. All Rights Reserved.
 * The term “Broadcom” refers to Broadcom Inc.
 * and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */

#include "svga_shader_nir.h"

#include <assert.h>

#include "util/macros.h"
#include "util/bitset.h"
#include "util/bitscan.h"
#include "pipe/p_shader_tokens.h"
#include "nir/nir_draw_helpers.h"
#include "svga_context.h"
#include "svga_debug.h"
#include "svga_shader.h"
#include "svga_nir.h"
#include "svga_nir_passes.h"
#include "svgadump/svga_shader_dump.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_legacy.h"
#include "compiler/glsl_types.h"

/**
 * Returns gl vertex attribute semantic name and index.
 */
static void
svga_nir_gl_vert_attrib_semantic(unsigned attrib,
                                 uint8_t *sem_name, uint8_t *sem_index)
{
   *sem_name = attrib;
   *sem_index = 0;

   if (attrib == VERT_ATTRIB_COLOR1) {
      *sem_name = VERT_ATTRIB_COLOR0;
      *sem_index = 1;
   }
   else if (attrib > VERT_ATTRIB_TEX0 && attrib <= VERT_ATTRIB_TEX7) {
      *sem_name = VERT_ATTRIB_TEX0;
      *sem_index = attrib - VERT_ATTRIB_TEX0;
   }
   else if (attrib > VERT_ATTRIB_GENERIC0) {
      *sem_name = VERT_ATTRIB_GENERIC0;
      *sem_index = attrib - VERT_ATTRIB_GENERIC0;
   }
}


/**
 * Returns gl varying semantic name and index.
 */
static void
svga_nir_gl_varying_semantic(unsigned varying,
                             uint8_t *sem_name, uint8_t *sem_index)
{
   *sem_name = varying;
   *sem_index = 0;

   if (varying == VARYING_SLOT_COL1) {
      *sem_name = VARYING_SLOT_COL0;
      *sem_index = 1;
   }
   else if (varying == VARYING_SLOT_BFC1) {
      *sem_name = VARYING_SLOT_BFC0;
      *sem_index = 1;
   }
   else if (varying == VARYING_SLOT_CLIP_DIST1) {
      *sem_name = VARYING_SLOT_CLIP_DIST0;
      *sem_index = 1;
   }
   else if (varying > VARYING_SLOT_TEX0 && varying <= VARYING_SLOT_TEX7) {
      *sem_name = VARYING_SLOT_TEX0;
      *sem_index = varying - VARYING_SLOT_TEX0;
   }
   else if (varying == VARYING_SLOT_PNTC) {
      *sem_name = VARYING_SLOT_TEX0;
      *sem_index = 0;
   }
   else if (varying > VARYING_SLOT_TESS_MAX) {
      debug_printf("svga_nir_gl_varying_semantic %d\n", varying);
      assert(0);
   }
   else if (varying >= VARYING_SLOT_PATCH0 &&
            varying <= VARYING_SLOT_PATCH31) {
      *sem_name = VARYING_SLOT_PATCH0;
      *sem_index = varying - VARYING_SLOT_PATCH0;
   }
   else if (varying > VARYING_SLOT_VAR0) {
      *sem_name = VARYING_SLOT_VAR0;
      *sem_index = varying - VARYING_SLOT_VAR0;
   }
}


/**
 * Returns gl frag result semantic and index.
 */
static void
svga_nir_gl_frag_result_semantic(gl_frag_result frag_result,
                                 uint8_t *sem_name, uint8_t *sem_index)
{
   *sem_name = frag_result;
   *sem_index = 0;

   if (frag_result >= FRAG_RESULT_DATA0) {
      *sem_name = FRAG_RESULT_COLOR;
      *sem_index = frag_result - FRAG_RESULT_DATA0;
   }
}


/**
 * Returns the nir variable's usage (write/read) mask.
 */
static uint8_t
svga_nir_var_usage_mask(const nir_variable *var)
{
   const struct glsl_type *type_without_array =
      glsl_without_array(var->type);
   unsigned num_components = glsl_get_vector_elements(type_without_array);
   unsigned start_component = var->data.location_frac;

   /* A compact array packs its scalars four to a register, which this
    * does not handle. svga does not set compact_arrays (asserted in
    * svga_get_compiler_options()), so the linker makes vec4s of the clip
    * and cull distances and the tess levels, also undoing the compact
    * arrays spirv_to_nir makes, and svga_nir_lower_clip_planes() adds
    * vec4s too.
    */
   assert(!var->data.compact);

   if (num_components == 0) /* structs */
      num_components = 4;

   uint8_t usage_mask = u_bit_consecutive(start_component, num_components);

   if (glsl_type_is_64bit(type_without_array)) {
      uint8_t ret_usage_mask = 0;

      if (start_component >= 2)
         usage_mask >>= 2;

      if (usage_mask & 0x1)
         ret_usage_mask |= SVGA3DWRITEMASK_0 | SVGA3DWRITEMASK_1;
      if (usage_mask & 0x2)
         ret_usage_mask |= SVGA3DWRITEMASK_2 | SVGA3DWRITEMASK_3;

      return ret_usage_mask;
   }

   return usage_mask;
}


/**
 * Returns the number of variables of the given mode.
 */
unsigned
svga_nir_get_var_list_count(const struct nir_shader *nir,
                            nir_variable_mode mode)
{
   unsigned count = 0;
   nir_foreach_variable_with_modes(var, nir, mode) {
      count++;
   }
   return count;
}


/**
 * Returns the number of attribute slots a shader in/out variable occupies.
 */
unsigned
svga_nir_get_var_len(const struct nir_shader *nir, nir_variable *var)
{
   const struct glsl_type *var_type = var->type;

   /* A compact array takes a register per four scalars, not one per
    * element. See svga_nir_var_usage_mask().
    */
   assert(!var->data.compact);

   if (nir_is_arrayed_io(var, nir->info.stage)) {
      assert(glsl_type_is_array(var_type));
      var_type = glsl_get_array_element(var->type);
   }

   return glsl_count_attribute_slots(var_type, false);
}


/**
 * Store value, or 0 for an integer, to a dummy shader's output: of an
 * array, such as gl_FragData, to its first element.
 */
static void
store_dummy_output(nir_builder *b, nir_variable *var, const float value[4])
{
   nir_deref_instr *deref = nir_build_deref_var(b, var);
   const struct glsl_type *type = var->type;

   if (glsl_type_is_array(type)) {
      deref = nir_build_deref_array_imm(b, deref, 0);
      type = glsl_get_array_element(type);
   }

   if (!glsl_type_is_vector_or_scalar(type))
      return;

   const unsigned n = glsl_get_vector_elements(type);
   const unsigned bit_size = glsl_get_bit_size(type);
   nir_def *def;

   if (glsl_get_base_type(type) == GLSL_TYPE_FLOAT) {
      def = nir_trim_vector(b, nir_imm_vec4(b, value[0], value[1],
                                            value[2], value[3]), n);
   } else {
      def = nir_imm_zero(b, n, bit_size);
   }

   nir_store_deref(b, deref, def, BITFIELD_MASK(n));
}


/**
 * The NIR counterpart of get_dummy_vertex_shader() and
 * get_dummy_fragment_shader(): a vertex shader that writes a position of
 * (0, 0, 0, 1), or a fragment shader that writes a constant color, red
 * for debug and black for release.
 *
 * It has all the outputs of the shader it stands in for, the rest left
 * unwritten, and as many uniforms, so that the shader's info, which the
 * other stages are linked with and the extra constants are placed after,
 * still describes it.
 */
static nir_shader *
create_dummy_nir(const nir_shader *orig)
{
#if MESA_DEBUG
   static const float color[4] = { 1.0, 0.0, 0.0, 0.0 };  /* red */
#else
   static const float color[4] = { 0.0, 0.0, 0.0, 0.0 };  /* black */
#endif
   static const float position[4] = { 0.0, 0.0, 0.0, 1.0 };
   const bool fs = orig->info.stage == MESA_SHADER_FRAGMENT;
   const int location = fs ? FRAG_RESULT_DATA0 : VARYING_SLOT_POS;

   nir_builder b = nir_builder_init_simple_shader(orig->info.stage,
                                                  orig->options,
                                                  "svga dummy");
   nir_shader *nir = b.shader;
   nir_variable *target = NULL;

   nir_foreach_shader_out_variable(var, orig) {
      nir_variable *out = nir_variable_clone(var, nir);

      nir_shader_add_variable(nir, out);
      if (!target && (out->data.location == location ||
                      (fs && out->data.location == FRAG_RESULT_COLOR)))
         target = out;
   }

   nir->num_outputs = orig->num_outputs;
   nir->num_uniforms = orig->num_uniforms;

   if (!target) {
      target = nir_create_variable_with_location(nir, nir_var_shader_out,
                                                 location,
                                                 glsl_vec4_type());
   }

   store_dummy_output(&b, target, fs ? color : position);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   return nir;
}


/**
 * Compile the stand-in for a shader compiled from NIR, see
 * create_dummy_nir(), as svga_get_compiled_dummy_vertex_shader() and
 * svga_get_compiled_dummy_fragment_shader() do for a TGSI shader.
 *
 * Those replace the shader's tokens and info with the stand-in's for
 * good. Here the shader keeps its NIR, which the draw module's
 * anti-aliasing stages refer to and copy from later, and only the
 * compile sees the stand-in.
 */
struct svga_shader_variant *
svga_nir_compile_dummy_shader(struct svga_context *svga,
                              struct svga_shader *shader,
                              const struct svga_compile_key *key)
{
   nir_shader *dummy = create_dummy_nir(shader->nir);
   void *nir = shader->nir;
   struct svga_shader_variant *variant;

   shader->nir = dummy;
   variant = svga_nir_compile_shader(svga, shader, key);
   shader->nir = nir;

   ralloc_free(dummy);

   return variant;
}


bool
svga_nir_shader_writes_clip_dist(const struct svga_shader *shader)
{
   for (unsigned i = 0; i < shader->info.num_outputs; i++) {
      if (shader->info.output_semantic_name[i] == VARYING_SLOT_CLIP_DIST0)
         return true;
   }

   return false;
}


/**
 * svga_nir_scan_shader collects basic information of the specified NIR
 * shader into an IR-neutral struct svga_shader_info, mirroring what
 * svga_tgsi_scan_shader() does for the TGSI path.
 */
void
svga_nir_scan_shader(struct svga_shader *shader,
                     const struct nir_shader *nir,
                     struct svga_shader_info *info)
{
   assert(shader->type == PIPE_SHADER_IR_NIR);

   info->num_inputs = nir->num_inputs;
   info->num_outputs = nir->num_outputs;
   info->writes_edgeflag =
      (nir->info.outputs_written & VARYING_BIT_EDGE) != 0;
   info->writes_layer =
      (nir->info.outputs_written & VARYING_BIT_LAYER) != 0;
   info->writes_position =
      (nir->info.outputs_written & VARYING_BIT_POS) != 0;
   info->writes_psize =
      (nir->info.outputs_written & VARYING_BIT_PSIZ) != 0;
   info->writes_viewport_index =
      (nir->info.outputs_written & VARYING_BIT_VIEWPORT) != 0;

   info->uses_grid_size = BITSET_TEST(nir->info.system_values_read,
                                      SYSTEM_VALUE_NUM_WORKGROUPS);
   info->uses_const_buffers = nir->info.num_ubos > 0;
   info->uses_pcoord = (nir->info.inputs_read & VARYING_BIT_PNTC) != 0;
   info->uses_hw_atomic = nir->info.num_abos > 0;
   info->uses_samplers = !BITSET_IS_EMPTY(nir->info.textures_used);

   /* Just set uses_image_size to true if images are used in the shader.
    * This will include the image dimension in the default constant buffer.
    */
   info->uses_images = nir->info.num_images > 0;
   info->uses_image_size = info->uses_images;

   info->uses_shader_buffers = nir->info.num_ssbos > 0;
   info->shader_buffers_declared = 0;
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ssbo) {
      /* An array of blocks occupies one slot per element; an array member of
       * a block is not one. */
      unsigned count =
         glsl_type_is_interface(glsl_without_array(var->type)) ?
            MAX2(1, glsl_get_aoa_size(var->type)) : 1;

      for (unsigned i = 0; i < count; i++)
         info->shader_buffers_declared |=
            (1 << (var->data.driver_location + i));
   }

   info->constbuf0_num_uniforms = nir->num_uniforms;
   info->const_buffers_declared = 0;
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_ubo) {
      unsigned count =
         glsl_type_is_interface(glsl_without_array(var->type)) ?
            MAX2(1, glsl_get_aoa_size(var->type)) : 1;

      for (unsigned i = 0; i < count; i++)
         info->const_buffers_declared |=
            (1 << (var->data.driver_location + i));
   }

   /* Convert NIR inputs semantic.
    * Vertex shader does not have varying inputs but vertex attributes.
    */
   nir_foreach_shader_in_variable(var, nir) {
      unsigned var_len = svga_nir_get_var_len(nir, var);

      for (unsigned j = 0; j < var_len; j++) {
         unsigned i = var->data.driver_location + j;

         if (shader->stage == MESA_SHADER_VERTEX) {
            svga_nir_gl_vert_attrib_semantic(var->data.location,
                                             &info->input_semantic_name[i],
                                             &info->input_semantic_index[i]);
         }
         else {
            svga_nir_gl_varying_semantic(var->data.location,
                                         &info->input_semantic_name[i],
                                         &info->input_semantic_index[i]);
         }
         /* increment the semantic index for each variable element */
         info->input_semantic_index[i] += j;

         info->input_usage_mask[i] |= svga_nir_var_usage_mask(var);
      }

      info->num_inputs = MAX2(info->num_inputs,
                              var->data.driver_location + var_len);
   }

   /* Convert NIR outputs semantic.
    * Fragment shader does not have varying outputs but fragment results.
    */
   nir_foreach_shader_out_variable(var, nir) {
      unsigned var_len = svga_nir_get_var_len(nir, var);

      for (unsigned j = 0; j < var_len; j++) {
         unsigned i = var->data.driver_location + j;

         if (shader->stage == MESA_SHADER_FRAGMENT) {
            if (var->data.location == FRAG_RESULT_COLOR)
               info->fs.color0_writes_all_cbufs = true;

            svga_nir_gl_frag_result_semantic(var->data.location,
                                             &info->output_semantic_name[i],
                                             &info->output_semantic_index[i]);

            /* dual source blending */
            if (var->data.index > 0) {
               info->output_semantic_index[i]++;
            }
         }
         else {
            svga_nir_gl_varying_semantic(var->data.location,
                                         &info->output_semantic_name[i],
                                         &info->output_semantic_index[i]);
            /* increment the semantic index for each variable element */
            info->output_semantic_index[i] += j;
         }

         info->output_usage_mask[i] |= svga_nir_var_usage_mask(var);
      }

      info->num_outputs = MAX2(info->num_outputs,
                               var->data.driver_location + var_len);
   }

   info->generic_inputs_mask =
      svga_get_generic_inputs_mask(shader->stage, info);
   info->generic_outputs_mask =
      svga_get_generic_outputs_mask(shader->stage, info);

   switch (nir->info.stage) {
   case MESA_SHADER_GEOMETRY:
      info->gs.out_prim = nir->info.gs.output_primitive;
      info->gs.in_prim = nir->info.gs.input_primitive;
      break;
   case MESA_SHADER_TESS_CTRL:
      info->tcs.vertices_out = nir->info.tess.tcs_vertices_out;
      info->tcs.writes_tess_factor =
         (nir->info.outputs_written &
          (VARYING_BIT_TESS_LEVEL_OUTER |
           VARYING_BIT_TESS_LEVEL_INNER)) != 0;
      break;
   case MESA_SHADER_TESS_EVAL:
      switch (nir->info.tess._primitive_mode) {
      case TESS_PRIMITIVE_ISOLINES:
         info->tes.prim_mode = MESA_PRIM_LINES;
         break;
      case TESS_PRIMITIVE_TRIANGLES:
         info->tes.prim_mode = MESA_PRIM_TRIANGLES;
         break;
      case TESS_PRIMITIVE_QUADS:
         info->tes.prim_mode = MESA_PRIM_QUADS;
         break;
      default:
         debug_printf("Unsupported tess primitive_mode %d\n",
                      nir->info.tess._primitive_mode);
         break;
      }

      for (unsigned i = 0; i < info->num_inputs; i++) {
         switch (info->input_semantic_name[i]) {
         case VARYING_SLOT_PATCH0:
         case VARYING_SLOT_TESS_LEVEL_OUTER:
         case VARYING_SLOT_TESS_LEVEL_INNER:
            break;
         default:
            info->tes.reads_control_point = true;
         }
      }
      break;
   default:
      break;
   }
}


static unsigned
type_size(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}




/**
 * Compile a NIR shader: lower it into the flat, non-SSA register form
 * VGPU10 (like TGSI) needs, then hand it to svga_nir_to_dxbc(). The
 * lowering pass list is adapted from nir_to_tgsi.c's own pipeline, aiming
 * for the same pre-translation NIR shape nir_to_tgsi produces from the
 * same input. Still left out: the TCS/TES tesslevel indirect-deref
 * special case, since nir_to_tgsi's own version of it passes mode=0 and is
 * therefore a no-op there too.
 */
struct svga_shader_variant *
svga_nir_compile_shader(struct svga_context *svga,
                        struct svga_shader *shader,
                        const struct svga_compile_key *key)
{
   struct pipe_screen *screen = svga->pipe.screen;
   struct svga_shader_variant *variant;
   nir_shader *nir;

   bool debug_nir = (SVGA_DEBUG & DEBUG_NIR) != 0;
   const bool vgpu10 = svga_have_vgpu10(svga);

   assert(shader->nir);

   if (debug_nir) {
      debug_printf("##########################################\n");
      debug_printf("### NIR Shader before optimization %u\n", shader->id);
      nir_print_shader((nir_shader *)shader->nir, stderr);
   }

   /* Clone before lowering: shader->nir is retained across recompiles (for
    * other compile keys), so lowering must not mutate it in place.
    */
   nir = nir_shader_clone(NULL, (nir_shader *)shader->nir);

   nir_variable_mode no_indirects_mask =
      svga_nir_no_indirects_mask(nir, screen);

   /* Capture before svga_nir_fix_options() potentially swaps nir->options
    * out for a new struct -- the lower_uniforms_to_ubo check below needs
    * to see whether the *original* options already lowered it, since
    * fix_options() unconditionally forces the flag true going forward
    * (which doesn't retroactively lower anything already in the shader).
    */
   const struct nir_shader_compiler_options *original_options = nir->options;

   struct svga_shader_const_offset const_offsets = {0};
   svga_get_extra_const_offsets(svga, shader->stage, key, &const_offsets);

   svga_nir_fix_options(screen, nir);

   /* Lower array indexing on FS inputs before nir_lower_io splits input
    * declarations into elements, matching nir_to_tgsi's ureg workaround --
    * dynamically indexing an element-split declaration would be invalid.
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
                nir_var_shader_in, UINT32_MAX);
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_shader_in, NULL);
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT && key->fs.light_twoside)
      NIR_PASS(_, nir, svga_nir_lower_two_sided_color);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && key->fs.aa_point)
      NIR_PASS(_, nir, svga_nir_lower_aapoint);

   /* VGPU9 fetches some vertex formats in a form the shader adjusts. As
    * the TGSI path's emit_adjusted_vertex_attribs(), only when one needs
    * its range adjusted, setting w to 1 then where that is needed too.
    */
   if (!vgpu10 && nir->info.stage == MESA_SHADER_VERTEX &&
       key->vs.adjust_attrib_range)
      NIR_PASS(_, nir, svga_nir_adjust_vertex_attribs,
               key->vs.adjust_attrib_range, key->vs.adjust_attrib_w_1);

   /* Without per-vertex point size VGPU9 uses the rasterizer's, so the
    * shader's gl_PointSize must not reach the device. Make it a plain
    * variable, local to the function so that nir_lower_vars_to_ssa()
    * takes it, which the optimizations then remove.
    */
   if (!vgpu10 && nir->info.stage == MESA_SHADER_VERTEX &&
       !key->vs.allow_psiz) {
      nir_variable *psiz =
         nir_find_variable_with_location(nir, nir_var_shader_out,
                                         VARYING_SLOT_PSIZ);
      if (psiz) {
         psiz->data.mode = nir_var_shader_temp;
         nir->info.outputs_written &= ~VARYING_BIT_PSIZ;
         NIR_PASS(_, nir, nir_fixup_deref_modes);
         NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      }
   }

   /* VGPU9's point sprites have an upper left origin. */
   if (!vgpu10 && nir->info.stage == MESA_SHADER_FRAGMENT &&
       key->sprite_origin_lower_left)
      NIR_PASS(_, nir, svga_nir_flip_point_coord, key->sprite_coord_enable);

   /* svga_nir_to_dxbc() replicates color 0 (gl_FragColor) to all the
    * color buffers, and writes white for the logic op emulation, itself.
    * For VGPU9 do it here, white after the replication as it applies to
    * every color.
    */
   if (!vgpu10 && nir->info.stage == MESA_SHADER_FRAGMENT) {
      if (key->fs.write_color0_to_n_cbufs > 1)
         NIR_PASS(_, nir, nir_lower_fragcolor,
                  key->fs.write_color0_to_n_cbufs);
      if (key->fs.white_fragments)
         NIR_PASS(_, nir, svga_nir_lower_white_fragments);
   }

   /* Wide points become quads. Runs before nir_lower_io because it works
    * on the output variables, which it needs in order to find the
    * texture coordinates a point sprite has to fill in. Transform
    * feedback is excluded: the recorded vertices must stay points. Only
    * a shader that emits points has any: a shader that emits lines or
    * triangles may write gl_PointSize too, which is then ignored.
    */
   if (nir->info.stage == MESA_SHADER_GEOMETRY && !shader->stream_output &&
       nir->info.gs.output_primitive == MESA_PRIM_POINTS &&
       (shader->info.writes_psize || key->gs.wide_point)) {
      struct svga_nir_lower_psize_options psize_options = {
         .sprite_origin_lower_left = key->sprite_origin_lower_left,
         .point_coord_enable = key->sprite_coord_enable,
         .aa_point = key->gs.aa_point,
         .const_index =
            shader->info.constbuf0_num_uniforms + const_offsets.wide_point,
      };

      NIR_PASS(_, nir, svga_nir_lower_psize, &psize_options);
   }

   /* At least a position, as write_vpos() gives the TGSI path. */
   if (vgpu10 && nir->info.stage == MESA_SHADER_VERTEX)
      NIR_PASS(_, nir, svga_nir_add_vertex_position);

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
              type_size, nir_lower_io_use_interpolated_input_intrinsics);

   /* Before the prescale, which rewrites the position store this reads.
    * VGPU9 has the device clip against the legacy clip planes.
    */
   if (vgpu10 && key->last_vertex_stage &&
       nir->info.stage != MESA_SHADER_FRAGMENT &&
       nir->info.stage != MESA_SHADER_COMPUTE) {
      /* The clip distances go after the shader's own outputs and the
       * register kept for the unadjusted position, which is also where
       * the TGSI backend puts them.
       */
      NIR_PASS(_, nir, svga_nir_lower_clip_planes, key->clip_plane_enable,
               shader->info.constbuf0_num_uniforms +
               const_offsets.clip_plane,
               shader->info.num_outputs + (shader->stream_output ? 1 : 0));
   }

   /* A TCS may read back its own outputs, which VGPU10 cannot do. */
   if (nir->info.stage == MESA_SHADER_TESS_CTRL &&
       (nir->info.outputs_read || nir->info.patch_outputs_read))
      NIR_PASS(_, nir, svga_nir_lower_load_output);

   if ((nir->info.stage == MESA_SHADER_VERTEX ||
        nir->info.stage == MESA_SHADER_GEOMETRY ||
        nir->info.stage == MESA_SHADER_TESS_EVAL) &&
       (shader->stream_output != NULL ||
        svga_nir_shader_writes_clip_dist(shader))) {
      NIR_PASS(_, nir, svga_nir_lower_position_shadow,
               shader->info.num_outputs);
   }

   if (key->last_vertex_stage &&
       (key->vs.need_prescale || key->gs.need_prescale ||
        key->tes.need_prescale)) {
      const unsigned num_prescale =
         nir->info.stage == MESA_SHADER_GEOMETRY &&
         key->gs.writes_viewport_index ? key->gs.num_prescale : 1;

      NIR_PASS(_, nir, svga_nir_lower_vertex_prescale,
               shader->info.constbuf0_num_uniforms + const_offsets.prescale,
               num_prescale);
   } else if (nir->info.stage == MESA_SHADER_VERTEX &&
              key->vs.undo_viewport) {
      NIR_PASS(_, nir, svga_nir_lower_undo_viewport,
               shader->info.constbuf0_num_uniforms + const_offsets.viewport);
   } else if (!vgpu10 && nir->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, nir, svga_nir_lower_vgpu9_depth);
   }

   /* VGPU9 does the alpha test in the render state, and leaves
    * key.fs.alpha_func unset.
    */
   if (vgpu10 && nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, svga_nir_lower_alpha_test, key->fs.alpha_func,
               key->fs.alpha_ref);

   if (vgpu10 && nir->info.stage == MESA_SHADER_VERTEX &&
       BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_VERTEX_ID)) {
      int bias_index = key->vs.need_vertex_id_bias ?
         (int) (shader->info.constbuf0_num_uniforms +
                const_offsets.vertex_id_bias) : -1;

      NIR_PASS(_, nir, svga_nir_lower_vertex_id, bias_index);
   }

   NIR_PASS(_, nir, svga_nir_lower_txp);

   /* svga_nir_lower_tex() unnormalizes with the texture size, which
    * VGPU9 cannot query in the shader, and compares the way VGPU10's
    * samplers need.
    */
   struct svga_nir_lower_tex_state lower_tex_state = {0};
   if (vgpu10)
      NIR_PASS(_, nir, svga_nir_lower_tex, key, &lower_tex_state);
   else {
      /* VGPU9 has the size of a rectangle texture in a constant. */
      if (key->num_unnormalized_coords)
         NIR_PASS(_, nir, svga_nir_normalize_rect_coords, key,
                  shader->info.constbuf0_num_uniforms +
                  const_offsets.texture);
      NIR_PASS(_, nir, svga_nir_lower_tex_swizzle, key);
   }
   NIR_PASS(_, nir, svga_nir_lower_indexed_samplers);

   /* glsl-to-tgsi represented a GS's PrimitiveID as an input rather than a
    * system value, and downstream code depends on that convention.
    */
   if (nir->info.stage == MESA_SHADER_GEOMETRY)
      NIR_PASS(_, nir, svga_nir_lower_primid_sysval_to_input);

   if (nir->info.num_abos)
      NIR_PASS(_, nir, svga_nir_lower_atomic_pre_dec);

   if (!original_options->lower_uniforms_to_ubo) {
      NIR_PASS(_, nir, nir_lower_uniforms_to_ubo,
                screen->caps.packed_uniforms,
                !screen->shader_caps[nir->info.stage].integers);
   }

   /* The passes below leave an access alone only if its index is a
    * literal. An index such as the binding plus 0 that lowering left
    * unfolded would otherwise be taken as an array index and resolved
    * among the array elements only, picking the wrong resource for a
    * variable that is not an array.
    */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_, nir, svga_nir_lower_indexed_ubos);
   NIR_PASS(_, nir, svga_nir_lower_indexed_images);
   NIR_PASS(_, nir, svga_nir_lower_indexed_ssbos);

   NIR_PASS(_, nir, nir_lower_alu_to_scalar, svga_nir_scalarize_cb, NULL);

   /* VGPU10 has no 64-bit integers. This needs scalar operations, hence
    * after the scalarization above, and must come before
    * svga_nir_lower_64bit_to_vec2() so that only what is left -- 64-bit
    * values that are just packed and unpacked 32-bit pairs -- is split.
    */
   bool int64_progress = false;
   NIR_PASS(int64_progress, nir, nir_lower_int64);
   if (int64_progress)
      NIR_PASS(_, nir, nir_opt_constant_folding);

   NIR_PASS(_, nir, svga_nir_lower_64bit_to_vec2);

   if (!screen->caps.load_constbuf)
      NIR_PASS(_, nir, nir_lower_ubo_vec4);

   svga_nir_optimize(nir, screen);

   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
             no_indirects_mask, UINT32_MAX);

   /* Lower demote_if to if (cond) { demote }, matching nir_to_tgsi -- VGPU10
    * has no direct "demote" instruction either.
    */
   NIR_PASS(_, nir, nir_lower_discard_if, nir_lower_demote_if_to_cf);

   NIR_PASS(_, nir, nir_lower_frexp);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_algebraic_late);
      if (progress) {
         NIR_PASS(_, nir, nir_opt_copy_prop);
         NIR_PASS(_, nir, nir_opt_dce);
         NIR_PASS(_, nir, nir_opt_cse);
      }
   } while (progress);

   NIR_PASS(_, nir, nir_opt_combine_barriers, NULL, NULL);

   if (screen->shader_caps[nir->info.stage].integers) {
      NIR_PASS(_, nir, nir_lower_bool_to_int32);
   } else {
      /* VGPU9 has no integers: everything becomes float, and booleans
       * 0.0 or 1.0.
       */
      NIR_PASS(_, nir, nir_lower_int_to_float);
      NIR_PASS(_, nir, nir_lower_bool_to_float, true);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
   }

   nir_move_options move_all =
      nir_move_const_undef | nir_move_load_ubo | nir_move_load_input |
      nir_move_load_frag_coord | nir_move_comparisons | nir_move_copies |
      nir_move_load_ssbo;
   NIR_PASS(_, nir, nir_opt_move, move_all);

   NIR_PASS(_, nir, nir_convert_from_ssa, true, false);
   NIR_PASS(_, nir, nir_lower_vec_to_regs, svga_nir_vec_to_mov_writemask_cb,
             NULL);

   /* locals_to_regs will leave dead derefs that are good to clean up. */
   NIR_PASS(_, nir, nir_lower_locals_to_regs, 32);
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_legacy_trivialize, true);

   if (debug_nir) {
      debug_printf("##########################################\n");
      debug_printf("### NIR Shader before translation %u\n", shader->id);
      nir_print_shader(nir, stderr);
   }

   struct svga_shader_info shader_info = {0};
   svga_nir_scan_shader(shader, nir, &shader_info);

   if (svga_have_vgpu10(svga)) {
      variant = svga_nir_to_dxbc(svga, nir, shader, &shader_info, key,
                                 &const_offsets, NULL);
   } else {
      variant = svga_nir_to_vgpu9(svga, nir, shader, &shader_info, key,
                                  &const_offsets);
      if (variant && debug_nir) {
         debug_printf("### VGPU9 shader %u\n", shader->id);
         svga_shader_dump(variant->tokens, variant->nr_tokens, false);
      }
   }

   /* The sampler state code needs to know which units the shader
    * compares itself, so it can bind those without a comparison.
    */
   if (variant != NULL && shader->stage == MESA_SHADER_FRAGMENT) {
      svga_fs_variant(variant)->fs_shadow_compare_units =
         lower_tex_state.shadow_compare_units;
   }

   if (variant != NULL)
      memcpy(&variant->key, key, sizeof(*key));

   ralloc_free(nir);

   return variant;
}
