/*
 * Copyright (c) 2018-2024 Broadcom. All Rights Reserved.
 * The term “Broadcom” refers to Broadcom Inc.
 * and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */

#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/u_simple_shaders.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#include "svga_context.h"
#include "svga_cmd.h"
#include "svga_tgsi.h"
#include "svga_shader.h"


static void
make_tcs_key(struct svga_context *svga, struct svga_compile_key *key)
{
   struct svga_tcs_shader *tcs = svga->curr.tcs;

   memset(key, 0, sizeof *key);

   /*
    * SVGA_NEW_TEXTURE_BINDING | SVGA_NEW_SAMPLER
    */
   svga_init_shader_key_common(svga, MESA_SHADER_TESS_CTRL, &tcs->base, key);

   /* SVGA_NEW_TCS_PARAM */
   key->tcs.vertices_per_patch = svga->curr.vertices_per_patch;

   /* The tessellator parameters come from the layout section in the
    * tessellation evaluation shader. Get these parameters from the
    * current tessellation evaluation shader variant.
    * Note: this requires the tessellation evaluation shader to be
    * compiled first.
    */
   struct svga_tes_variant *tes = svga_tes_variant(svga->state.hw_draw.tes);
   key->tcs.prim_mode = tes->prim_mode;
   key->tcs.spacing = tes->spacing;
   key->tcs.vertices_order_cw = tes->vertices_order_cw;
   key->tcs.point_mode = tes->point_mode;

   /* The number of control point output from tcs is determined by the
    * number of control point input expected in tes. If tes does not expect
    * any control point input, then vertices_per_patch in the tes key will
    * be 0, otherwise it will contain the number of vertices out as specified
    * in the tcs property.
    */
   key->tcs.vertices_out = tes->base.key.tes.vertices_per_patch;

   if (svga->tcs.passthrough)
      key->tcs.passthrough = 1;

   key->clip_plane_enable = svga->curr.rast->templ.clip_plane_enable;

   /* tcs is always followed by tes */
   key->last_vertex_stage = 0;
}


static enum pipe_error
emit_hw_tcs(struct svga_context *svga, uint64_t dirty)
{
   struct svga_shader_variant *variant;
   struct svga_tcs_shader *tcs = svga->curr.tcs;
   enum pipe_error ret = PIPE_OK;
   struct svga_compile_key key;

   assert(svga_have_sm5(svga));

   SVGA_STATS_TIME_PUSH(svga_sws(svga), SVGA_STATS_TIME_EMITTCS);

   if (!tcs) {
      /* If there is no active tcs, then there should not be
       * active tes either
       */
      assert(!svga->curr.tes);
      if (svga->state.hw_draw.tcs != NULL) {

         /** The previous tessellation control shader is made inactive.
          *  Needs to unbind the tessellation control shader.
          */
         ret = svga_set_shader(svga, SVGA3D_SHADERTYPE_HS, NULL);
         if (ret != PIPE_OK)
            goto done;
         svga->state.hw_draw.tcs = NULL;
      }
      goto done;
   }

   make_tcs_key(svga, &key);

   /* See if we already have a TCS variant that matches the key */
   variant = svga_search_shader_key(&tcs->base, &key);

   if (!variant) {
      ret = svga_compile_shader(svga, &tcs->base, &key, &variant);
      if (ret != PIPE_OK)
         goto done;
   }

   if (variant != svga->state.hw_draw.tcs) {
      /* Bind the new variant */
      ret = svga_set_shader(svga, SVGA3D_SHADERTYPE_HS, variant);
      if (ret != PIPE_OK)
         goto done;

      svga->rebind.flags.tcs = false;
      svga->dirty |= SVGA_NEW_TCS_VARIANT;
      svga->state.hw_draw.tcs = variant;
   }

done:
   SVGA_STATS_TIME_POP(svga_sws(svga));
   return ret;
}


struct svga_tracked_state svga_hw_tcs =
{
   "tessellation control shader (hwtnl)",
   (SVGA_NEW_VS |
    SVGA_NEW_TCS |
    SVGA_NEW_TES |
    SVGA_NEW_TEXTURE_BINDING |
    SVGA_NEW_SAMPLER |
    SVGA_NEW_RAST |
    SVGA_NEW_TCS_RAW_BUFFER),
   emit_hw_tcs
};


static void
make_tes_key(struct svga_context *svga, struct svga_compile_key *key)
{
   struct svga_tes_shader *tes = svga->curr.tes;

   memset(key, 0, sizeof *key);

   /*
    * SVGA_NEW_TEXTURE_BINDING | SVGA_NEW_SAMPLER
    */
   svga_init_shader_key_common(svga, MESA_SHADER_TESS_EVAL, &tes->base, key);

   assert(svga->curr.tcs);

   key->tes.vertices_per_patch = tes->base.info.tes.reads_control_point ?
      svga->curr.tcs->base.info.tcs.vertices_out : 0;

   key->tes.need_prescale = svga->state.hw_clear.prescale[0].enabled &&
                            (svga->curr.gs == NULL);

   /* tcs emits tessellation factors as extra outputs.
    * Since tes depends on them, save the tessFactor output index
    * from tcs in the tes compile key, so that if a different
    * tcs is bound and if the tessFactor index is different,
    * a different tes variant will be generated.
    */
   key->tes.tessfactor_index = svga->curr.tcs->base.info.num_outputs;

   key->clip_plane_enable = svga->curr.rast->templ.clip_plane_enable;

   /* This is the last vertex stage if there is no geometry shader. */
   key->last_vertex_stage = !svga->curr.gs;

   key->tes.need_tessinner = svga->curr.tcs->base.info.tcs.writes_tess_factor;
   key->tes.need_tessouter = svga->curr.tcs->base.info.tcs.writes_tess_factor;
}


/**
 * Create a per control point input or output of the passthrough TCS.
 * nir_create_variable_with_location() takes only scalars, vectors and
 * unsized arrays, so it asserts on the array of control points. The
 * driver location is not set here, as nir_assign_io_var_locations()
 * does it once all the variables exist.
 */
static nir_variable *
create_tcs_io_variable(nir_shader *nir, nir_variable_mode mode,
                       unsigned slot, const struct glsl_type *type)
{
   nir_variable *var =
      nir_variable_create(nir, mode, type,
                          gl_varying_slot_name_for_stage(slot,
                                                         nir->info.stage));

   var->data.location = slot;
   return var;
}


/**
 * The NIR counterpart of util_make_tess_ctrl_passthrough_shader(), for a
 * vertex and evaluation shader compiled from NIR: the TES is linked with
 * the TCS by their NIR varying slots, see svga_link_shaders(), which a
 * TGSI TCS does not have.
 *
 * Each control point gets the vertex shader outputs the TES reads, and
 * the tess levels are the default ones, the first two vec4s of constant
 * buffer 0, see get_passthrough_tcs().
 */
static struct svga_tcs_shader *
create_nir_passthrough_tcs(struct svga_context *svga)
{
   const nir_shader *vs_nir = svga->curr.vs->base.nir;
   const nir_shader *tes_nir = svga->curr.tes->base.nir;
   const unsigned vertices = svga->curr.vertices_per_patch;
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_TESS_CTRL,
                                     svga->pipe.screen->nir_options[
                                        MESA_SHADER_TESS_CTRL],
                                     "svga passthrough tcs");
   nir_shader *nir = b.shader;
   nir_variable *var;

   /* As the state tracker leaves a uniform read, see
    * nir_lower_uniforms_to_ubo().
    */
   nir_def *buffer = nir_imm_int(&b, 0);
   nir_def *outer = nir_load_ubo(&b, 4, 32, buffer, nir_imm_int(&b, 0),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 32);
   nir_def *inner = nir_load_ubo(&b, 2, 32, buffer, nir_imm_int(&b, 16),
                                 .align_mul = 16, .align_offset = 0,
                                 .range_base = 0, .range = 32);
   nir->num_uniforms = 2;

   var = nir_create_variable_with_location(nir, nir_var_shader_out,
                                           VARYING_SLOT_TESS_LEVEL_OUTER,
                                           glsl_vec4_type());
   var->data.patch = true;
   nir_store_var(&b, var, outer, 0xf);

   var = nir_create_variable_with_location(nir, nir_var_shader_out,
                                           VARYING_SLOT_TESS_LEVEL_INNER,
                                           glsl_vec_type(2));
   var->data.patch = true;
   nir_store_var(&b, var, inner, 0x3);

   const struct glsl_type *type =
      glsl_array_type(glsl_vec4_type(), vertices, 0);
   nir_def *id = nir_load_invocation_id(&b);
   uint64_t slots = vs_nir->info.outputs_written &
                    tes_nir->info.inputs_read;

   u_foreach_bit64(slot, slots) {
      switch (slot) {
      case VARYING_SLOT_POS:
      case VARYING_SLOT_PSIZ:
      case VARYING_SLOT_COL0:
      case VARYING_SLOT_COL1:
      case VARYING_SLOT_BFC0:
      case VARYING_SLOT_BFC1:
      case VARYING_SLOT_CLIP_DIST0:
      case VARYING_SLOT_CLIP_DIST1:
      case VARYING_SLOT_CLIP_VERTEX:
      case VARYING_SLOT_FOGC:
         break;
      default:
         /* As util_make_tess_ctrl_passthrough_shader(): the texcoords
          * and generic varyings, and nothing else a TCS cannot take.
          */
         if (!(slot >= VARYING_SLOT_TEX0 && slot <= VARYING_SLOT_TEX7) &&
             !(slot >= VARYING_SLOT_VAR0 && slot < VARYING_SLOT_PATCH0))
            continue;
         break;
      }

      nir_variable *in =
         create_tcs_io_variable(nir, nir_var_shader_in, slot, type);
      nir_variable *out =
         create_tcs_io_variable(nir, nir_var_shader_out, slot, type);

      nir_store_array_var(&b, out, id, nir_load_array_var(&b, in, id), 0xf);
   }

   nir->info.tess.tcs_vertices_out = vertices;

   /* In order of location, as nir_recompute_io_bases() leaves the
    * state tracker's shaders.
    */
   nir_assign_io_var_locations(nir, nir_var_shader_in);
   nir_assign_io_var_locations(nir, nir_var_shader_out);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct pipe_shader_state templ = {0};

   templ.type = PIPE_SHADER_IR_NIR;
   templ.ir.nir = nir;
   return (struct svga_tcs_shader *)
      svga->pipe.create_tcs_state(&svga->pipe, &templ);
}


static void
get_passthrough_tcs(struct svga_context *svga)
{
   if (svga->tcs.passthrough_tcs &&
       svga->tcs.vs == svga->curr.vs &&
       svga->tcs.tes == svga->curr.tes &&
       svga->tcs.vertices_per_patch == svga->curr.vertices_per_patch) {
      svga->pipe.bind_tcs_state(&svga->pipe,
                                svga->tcs.passthrough_tcs);
   }
   else {
      struct svga_tcs_shader *new_tcs;

      /* delete older passthrough shader*/
      if (svga->tcs.passthrough_tcs) {
         svga->pipe.delete_tcs_state(&svga->pipe,
                                     svga->tcs.passthrough_tcs);
      }

      if (svga->curr.vs->base.type == PIPE_SHADER_IR_NIR &&
          svga->curr.vs->base.nir &&
          svga->curr.tes->base.type == PIPE_SHADER_IR_NIR &&
          svga->curr.tes->base.nir)
         new_tcs = create_nir_passthrough_tcs(svga);
      else
         new_tcs = (struct svga_tcs_shader *)
            util_make_tess_ctrl_passthrough_shader(&svga->pipe,
               svga->curr.vs->base.tgsi_info.num_outputs,
               svga->curr.tes->base.tgsi_info.num_inputs,
               svga->curr.vs->base.tgsi_info.output_semantic_name,
               svga->curr.vs->base.tgsi_info.output_semantic_index,
               svga->curr.tes->base.tgsi_info.input_semantic_name,
               svga->curr.tes->base.tgsi_info.input_semantic_index,
               svga->curr.vertices_per_patch);
      svga->pipe.bind_tcs_state(&svga->pipe, new_tcs);
      svga->tcs.passthrough_tcs = new_tcs;
      svga->tcs.vs = svga->curr.vs;
      svga->tcs.tes = svga->curr.tes;
      svga->tcs.vertices_per_patch = svga->curr.vertices_per_patch;
   }

   struct pipe_constant_buffer cb;

   cb.buffer = NULL;
   cb.user_buffer = (void *) svga->curr.default_tesslevels;
   cb.buffer_offset = 0;
   cb.buffer_size = 2 * 4 * sizeof(float);
   svga->pipe.set_constant_buffer(&svga->pipe, MESA_SHADER_TESS_CTRL, 0, &cb);
}


static enum pipe_error
emit_hw_tes(struct svga_context *svga, uint64_t dirty)
{
   struct svga_shader_variant *variant;
   struct svga_tes_shader *tes = svga->curr.tes;
   enum pipe_error ret = PIPE_OK;
   struct svga_compile_key key;

   assert(svga_have_sm5(svga));

   SVGA_STATS_TIME_PUSH(svga_sws(svga), SVGA_STATS_TIME_EMITTES);

   if (!tes) {
      /* The GL spec implies that TES is optional when there's a TCS,
       * but that's apparently a spec error. Assert if we have a TCS
       * but no TES.
       */
      assert(!svga->curr.tcs);
      if (svga->state.hw_draw.tes != NULL) {

         /** The previous tessellation evaluation shader is made inactive.
          *  Needs to unbind the tessellation evaluation shader.
          */
         ret = svga_set_shader(svga, SVGA3D_SHADERTYPE_DS, NULL);
         if (ret != PIPE_OK)
            goto done;
         svga->state.hw_draw.tes = NULL;
      }
      goto done;
   }

   if (!svga->curr.tcs) {
      /* TES state is processed before the TCS
       * shader and that's why we're checking for and creating the
       * passthough TCS in the emit_hw_tes() function.
       */
      get_passthrough_tcs(svga);
      svga->tcs.passthrough = true;
   }
   else {
      svga->tcs.passthrough = false;
   }

   make_tes_key(svga, &key);

   /* See if we already have a TES variant that matches the key */
   variant = svga_search_shader_key(&tes->base, &key);

   if (!variant) {
      ret = svga_compile_shader(svga, &tes->base, &key, &variant);
      if (ret != PIPE_OK)
         goto done;
   }

   if (variant != svga->state.hw_draw.tes) {
      /* Bind the new variant */
      ret = svga_set_shader(svga, SVGA3D_SHADERTYPE_DS, variant);
      if (ret != PIPE_OK)
         goto done;

      svga->rebind.flags.tes = false;
      svga->dirty |= SVGA_NEW_TES_VARIANT;
      svga->state.hw_draw.tes = variant;
   }

done:
   SVGA_STATS_TIME_POP(svga_sws(svga));
   return ret;
}


struct svga_tracked_state svga_hw_tes =
{
   "tessellation evaluation shader (hwtnl)",
   /* TBD SVGA_NEW_VS/SVGA_NEW_FS/SVGA_NEW_GS are required or not*/
   (SVGA_NEW_VS |
    SVGA_NEW_FS |
    SVGA_NEW_GS |
    SVGA_NEW_TCS |
    SVGA_NEW_TES |
    SVGA_NEW_TEXTURE_BINDING |
    SVGA_NEW_SAMPLER |
    SVGA_NEW_RAST |
    SVGA_NEW_TES_RAW_BUFFER),
   emit_hw_tes
};
