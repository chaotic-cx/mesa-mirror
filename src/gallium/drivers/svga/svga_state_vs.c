/*
 * Copyright (c) 2008-2024 Broadcom. All Rights Reserved.
 * The term “Broadcom” refers to Broadcom Inc.
 * and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */

#include "util/u_inlines.h"
#include "pipe/p_defines.h"
#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_bitmask.h"
#include "translate/translate.h"
#include "tgsi/tgsi_ureg.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#include "svga_context.h"
#include "svga_state.h"
#include "svga_cmd.h"
#include "svga_link.h"
#include "svga_shader.h"
#include "svga_shader_nir.h"
#include "svga_swtnl.h"
#include "svga_tgsi.h"

#include "svga_hw_reg.h"


/**
 * If we fail to compile a vertex shader we'll use a dummy/fallback shader
 * that simply emits a (0,0,0,1) vertex position.
 */
static const struct tgsi_token *
get_dummy_vertex_shader(void)
{
   static const float zero[4] = { 0.0, 0.0, 0.0, 1.0 };
   struct ureg_program *ureg;
   const struct tgsi_token *tokens;
   struct ureg_src src;
   struct ureg_dst dst;

   ureg = ureg_create(MESA_SHADER_VERTEX);
   if (!ureg)
      return NULL;

   dst = ureg_DECL_output(ureg, TGSI_SEMANTIC_POSITION, 0);
   src = ureg_DECL_immediate(ureg, zero, 4);
   ureg_MOV(ureg, dst, src);
   ureg_END(ureg);

   tokens = ureg_get_tokens(ureg, NULL);

   ureg_destroy(ureg);

   return tokens;
}


/**
 * Replace the given shader's instruction with a simple / dummy shader.
 * We use this when normal shader translation fails.
 */
struct svga_shader_variant *
svga_get_compiled_dummy_vertex_shader(struct svga_context *svga,
                                      struct svga_shader *shader,
                                      const struct svga_compile_key *key)
{
   struct svga_vertex_shader *vs = (struct svga_vertex_shader *)shader;
   const struct tgsi_token *dummy;
   struct svga_shader_variant *variant;

   if (shader->type == PIPE_SHADER_IR_NIR)
      return svga_nir_compile_dummy_shader(svga, shader, key);

   dummy = get_dummy_vertex_shader();
   if (!dummy) {
      return NULL;
   }

   FREE((void *) vs->base.tokens);
   vs->base.tokens = dummy;

   svga_tgsi_scan_shader(&vs->base);

   variant = svga_tgsi_compile_shader(svga, shader, key);
   return variant;
}


/* SVGA_NEW_PRESCALE, SVGA_NEW_RAST, SVGA_NEW_FS
 */
static void
make_vs_key(struct svga_context *svga, struct svga_compile_key *key)
{
   struct svga_vertex_shader *vs = svga->curr.vs;

   memset(key, 0, sizeof *key);

   if (svga->state.sw.need_swtnl && svga_have_vgpu10(svga)) {
      /* Set both of these flags, to match compile_passthrough_vs() */
      key->vs.passthrough = 1;
      key->vs.undo_viewport = 1;
      return;
   }

   if (svga_have_vgpu10(svga)) {
      key->vs.need_vertex_id_bias = 1;
   }

   /* SVGA_NEW_PRESCALE */
   key->vs.need_prescale = svga->state.hw_clear.prescale[0].enabled &&
                           (svga->curr.tes == NULL) &&
                           (svga->curr.gs == NULL);

   /* SVGA_NEW_RAST */
   key->vs.allow_psiz = svga->curr.rast->templ.point_size_per_vertex;

   /* SVGA_NEW_FS */
   key->vs.fs_generic_inputs = svga->curr.fs->base.info.generic_inputs_mask;

   svga_remap_generics(key->vs.fs_generic_inputs, key->generic_remap_table);

   /* SVGA_NEW_VELEMENT */
   key->vs.adjust_attrib_range = svga->curr.velems->adjust_attrib_range;
   key->vs.adjust_attrib_w_1 = svga->curr.velems->adjust_attrib_w_1;
   key->vs.attrib_is_pure_int = svga->curr.velems->attrib_is_pure_int;
   key->vs.adjust_attrib_itof = svga->curr.velems->adjust_attrib_itof;
   key->vs.adjust_attrib_utof = svga->curr.velems->adjust_attrib_utof;
   key->vs.attrib_is_bgra = svga->curr.velems->attrib_is_bgra;
   key->vs.attrib_puint_to_snorm = svga->curr.velems->attrib_puint_to_snorm;
   key->vs.attrib_puint_to_uscaled = svga->curr.velems->attrib_puint_to_uscaled;
   key->vs.attrib_puint_to_sscaled = svga->curr.velems->attrib_puint_to_sscaled;

   /* SVGA_NEW_TEXTURE_BINDING | SVGA_NEW_SAMPLER */
   svga_init_shader_key_common(svga, MESA_SHADER_VERTEX, &vs->base, key);

   /* SVGA_NEW_RAST */
   key->clip_plane_enable = svga->curr.rast->templ.clip_plane_enable;

   /* Determine if this shader is the last shader in the vertex
    * processing stage.
    */
   key->last_vertex_stage = !(svga->curr.gs ||
                              svga->curr.tcs || svga->curr.tes);
}


/**
 * svga_reemit_vs_bindings - Reemit the vertex shader bindings
 */
enum pipe_error
svga_reemit_vs_bindings(struct svga_context *svga)
{
   enum pipe_error ret;
   struct svga_winsys_gb_shader *gbshader = NULL;
   SVGA3dShaderId shaderId = SVGA3D_INVALID_ID;

   assert(svga->rebind.flags.vs);
   assert(svga_have_gb_objects(svga));

   if (svga->state.hw_draw.vs) {
      gbshader = svga->state.hw_draw.vs->gb_shader;
      shaderId = svga->state.hw_draw.vs->id;
   }

   if (!svga_need_to_rebind_resources(svga)) {
      ret =  svga->swc->resource_rebind(svga->swc, NULL, gbshader,
                                        SVGA_RELOC_READ);
   }
   else {
      if (svga_have_vgpu10(svga))
         ret = SVGA3D_vgpu10_SetShader(svga->swc, SVGA3D_SHADERTYPE_VS,
                                       gbshader, shaderId);
      else
         ret = SVGA3D_SetGBShader(svga->swc, SVGA3D_SHADERTYPE_VS, gbshader);
   }

   if (ret != PIPE_OK)
      return ret;

   svga->rebind.flags.vs = false;
   return PIPE_OK;
}


/**
 * The current vertex shader is already executed by the 'draw'
 * module, so we just need to generate a simple vertex shader
 * to pass through all those VS outputs that will
 * be consumed by the fragment shader.
 * Used when we employ the 'draw' module.
 */
static enum pipe_error
compile_passthrough_vs(struct svga_context *svga,
                       struct svga_vertex_shader *vs,
                       struct svga_fragment_shader *fs,
                       struct svga_shader_variant **out_variant)
{
   struct svga_shader_variant *variant = NULL;
   unsigned num_inputs;
   unsigned i;
   unsigned num_elements;
   struct svga_vertex_shader new_vs;
   struct ureg_src src[PIPE_MAX_SHADER_INPUTS];
   struct ureg_dst dst[PIPE_MAX_SHADER_OUTPUTS];
   struct ureg_program *ureg;
   struct svga_compile_key key;
   enum pipe_error ret;
   int8_t passthrough_color_index = -1;
   int8_t passthrough_fog_index = -1;
   uint64_t passthrough_generic_outputs = 0;

   assert(svga_have_vgpu10(svga));
   assert(fs);

   num_inputs = fs->base.tgsi_info.num_inputs;

   ureg = ureg_create(MESA_SHADER_VERTEX);
   if (!ureg)
      return PIPE_ERROR_OUT_OF_MEMORY;

   /* draw will always add position */
   dst[0] = ureg_DECL_output(ureg, TGSI_SEMANTIC_POSITION, 0);
   src[0] = ureg_DECL_vs_input(ureg, 0);
   num_elements = 1;

   /**
    * swtnl backend redefines the input layout based on the
    * fragment shader's inputs. So we only need to passthrough
    * those inputs that will be consumed by the fragment shader.
    * Note: DX10 requires the number of vertex elements
    * specified in the input layout to be no less than the
    * number of inputs to the vertex shader.
    */
   for (i = 0; i < num_inputs; i++) {
      uint8_t tgsi_semantic_name = fs->base.tgsi_info.input_semantic_name[i];
      uint8_t tgsi_index = fs->base.tgsi_info.input_semantic_index[i];
      if (tgsi_semantic_name == TGSI_SEMANTIC_GENERIC ||
          tgsi_semantic_name == TGSI_SEMANTIC_COLOR ||
	 tgsi_semantic_name ==  TGSI_SEMANTIC_FOG) {
         if (tgsi_semantic_name == TGSI_SEMANTIC_GENERIC) {
            passthrough_generic_outputs |= (uint64_t) 1 << tgsi_index;
         } else if (tgsi_semantic_name == TGSI_SEMANTIC_COLOR) {
            passthrough_color_index = tgsi_index;
         } else if (tgsi_semantic_name == TGSI_SEMANTIC_FOG) {
            passthrough_fog_index = tgsi_index;
         }
         dst[num_elements] = ureg_DECL_output(ureg, tgsi_semantic_name,
                                tgsi_index);
         src[num_elements] = ureg_DECL_vs_input(ureg, num_elements);
         num_elements++;
      }
   }

   for (i = 0; i < num_elements; i++) {
      ureg_MOV(ureg, dst[i], src[i]);
   }

   ureg_END(ureg);

   memset(&new_vs, 0, sizeof(new_vs));
   new_vs.base.tokens = ureg_get_tokens(ureg, NULL);
   svga_tgsi_scan_shader(&new_vs.base);

   memset(&key, 0, sizeof(key));

   key.vs.passthrough = 1;
   key.vs.undo_viewport = 1;
   key.vs.passthrough_generic_outputs = passthrough_generic_outputs;
   key.vs.passthrough_color_index = passthrough_color_index;
   key.vs.passthrough_fog_index = passthrough_fog_index;

   variant = svga_search_shader_key(&vs->base, &key);

   if (!variant) {
      ret = svga_compile_shader(svga, &new_vs.base, &key, &variant);
      if (ret != PIPE_OK)
         return ret;

      memcpy(&variant->key, &key, sizeof(variant->key));

      /* insert variant at head of linked list */
      variant->next = vs->base.variants;
      vs->base.variants = variant;
   }

   ureg_free_tokens(new_vs.base.tokens);
   ureg_destroy(ureg);

   *out_variant = variant;

   return PIPE_OK;
}


/**
 * The varying slots of a fragment shader's inputs, one bit each.
 */
static uint64_t
fs_input_slots(const nir_shader *fs_nir)
{
   uint64_t slots = 0;

   nir_foreach_shader_in_variable(var, fs_nir) {
      unsigned len = svga_nir_get_var_len(fs_nir, var);

      for (unsigned j = 0; j < len; j++) {
         if (var->data.location + j < 64)
            slots |= BITFIELD64_BIT(var->data.location + j);
      }
   }
   return slots;
}


/**
 * The varying slot of the fragment shader input at a driver location, or
 * -1 if there is none.
 */
static int
fs_input_slot(const nir_shader *fs_nir, unsigned driver_location)
{
   nir_foreach_shader_in_variable(var, fs_nir) {
      unsigned base = var->data.driver_location;
      unsigned len = svga_nir_get_var_len(fs_nir, var);

      if (driver_location >= base && driver_location < base + len)
         return var->data.location + (driver_location - base);
   }
   return -1;
}


/**
 * Copy vertex element `element` to the output in register `reg`, of the
 * varying slot `slot`.
 */
static void
passthrough_attrib(nir_builder *b, unsigned element, unsigned slot,
                   unsigned reg)
{
   nir_variable *in = nir_variable_create(b->shader, nir_var_shader_in,
                                          glsl_vec4_type(), NULL);
   nir_variable *out = nir_variable_create(b->shader, nir_var_shader_out,
                                           glsl_vec4_type(), NULL);

   in->data.location = VERT_ATTRIB_GENERIC0 + element;
   in->data.driver_location = element;
   out->data.location = slot;
   out->data.driver_location = reg;

   b->shader->num_inputs = MAX2(b->shader->num_inputs, element + 1);
   b->shader->num_outputs = MAX2(b->shader->num_outputs, reg + 1);

   nir_store_var(b, out, nir_load_var(b, in), 0xf);
}


/**
 * The NIR counterpart of compile_passthrough_vs(), for a fragment shader
 * compiled from NIR.
 *
 * The shader reads the vertex elements svga_swtnl_update_vdecl() lays
 * out, the position and then the fragment shader inputs that have one,
 * in the order of the inputs. It writes each to the register the
 * fragment shader reads it from: the fragment shader is linked with the
 * vertex shader the application bound, see emit_inputs() in
 * svga_nir_to_dxbc.c, not with this one, so the registers are those
 * svga_link_shaders() gives the same two shaders.
 *
 * The key names the fragment shader inputs, which together with the
 * vertex shader's outputs decide the registers.
 */
static enum pipe_error
compile_nir_passthrough_vs(struct svga_context *svga,
                           struct svga_vertex_shader *vs,
                           struct svga_fragment_shader *fs,
                           struct svga_shader_variant **out_variant)
{
   const nir_shader *fs_nir = fs->base.nir;
   struct svga_shader_variant *variant;
   struct svga_compile_key key;
   enum pipe_error ret;

   assert(svga_have_vgpu10(svga));

   memset(&key, 0, sizeof(key));
   key.vs.passthrough = 1;
   key.vs.undo_viewport = 1;
   key.vs.passthrough_fs_inputs = fs_input_slots(fs_nir);

   variant = svga_search_shader_key(&vs->base, &key);
   if (variant) {
      *out_variant = variant;
      return PIPE_OK;
   }

   struct svga_shader *prev =
      svga_get_previous_stage_shader(svga, MESA_SHADER_FRAGMENT);
   struct shader_linkage linkage;

   svga_link_shaders(prev ? &prev->info : NULL, &fs->base.info, &linkage);

   const struct tgsi_shader_info *fs_inputs = svga_swtnl_fs_inputs(fs);
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_VERTEX,
                                     svga->pipe.screen->nir_options[
                                        MESA_SHADER_VERTEX],
                                     "svga passthrough vs");
   unsigned element = 0;

   /* Draw always adds the position, first. */
   passthrough_attrib(&b, element++, VARYING_SLOT_POS,
                      linkage.position_index);

   for (unsigned i = 0; i < fs_inputs->num_inputs; i++) {
      if (!svga_swtnl_fs_input_has_element(
             fs_inputs->input_semantic_name[i]))
         continue;

      int slot = fs_input_slot(fs_nir, i);

      if (slot >= 0)
         passthrough_attrib(&b, element, slot, linkage.input_map[i]);

      /* The element is there either way. */
      element++;
   }

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct svga_vertex_shader new_vs;

   memset(&new_vs, 0, sizeof(new_vs));
   new_vs.base.type = PIPE_SHADER_IR_NIR;
   new_vs.base.stage = MESA_SHADER_VERTEX;
   new_vs.base.id = vs->base.id;
   new_vs.base.nir = b.shader;
   svga_nir_scan_shader(&new_vs.base, b.shader, &new_vs.base.info);

   ret = svga_compile_shader(svga, &new_vs.base, &key, &variant);
   ralloc_free(b.shader);
   if (ret != PIPE_OK)
      return ret;

   /* new_vs is gone once this returns, and the variant is kept with vs. */
   variant->shader = &vs->base;
   memcpy(&variant->key, &key, sizeof(variant->key));

   /* insert variant at head of linked list */
   variant->next = vs->base.variants;
   vs->base.variants = variant;

   *out_variant = variant;

   return PIPE_OK;
}


static enum pipe_error
emit_hw_vs(struct svga_context *svga, uint64_t dirty)
{
   struct svga_shader_variant *variant;
   struct svga_vertex_shader *vs = svga->curr.vs;
   struct svga_fragment_shader *fs = svga->curr.fs;
   enum pipe_error ret = PIPE_OK;
   struct svga_compile_key key;

   SVGA_STATS_TIME_PUSH(svga_sws(svga), SVGA_STATS_TIME_EMITVS);

   /* If there is an active geometry shader, and it has stream output
    * defined, then we will skip the stream output from the vertex shader
    */
   if (!svga_have_gs_streamout(svga)) {
      /* No GS stream out */
      if (svga_have_vs_streamout(svga)) {
         /* Set VS stream out */
         ret = svga_set_stream_output(svga, vs->base.stream_output);
      }
      else {
         /* turn off stream out */
         ret = svga_set_stream_output(svga, NULL);
      }
      if (ret != PIPE_OK) {
         goto done;
      }
   }

   /* SVGA_NEW_NEED_SWTNL */
   if (svga->state.sw.need_swtnl && !svga_have_vgpu10(svga)) {
      /* No vertex shader is needed */
      variant = NULL;
   }
   else {
      make_vs_key(svga, &key);

      /* See if we already have a VS variant that matches the key */
      variant = svga_search_shader_key(&vs->base, &key);

      if (!variant) {
         /* Create VS variant now */
         if (key.vs.passthrough && fs->base.type == PIPE_SHADER_IR_NIR &&
             fs->base.nir) {
            ret = compile_nir_passthrough_vs(svga, vs, fs, &variant);
         }
         else if (key.vs.passthrough) {
            ret = compile_passthrough_vs(svga, vs, fs, &variant);
         }
         else {
            ret = svga_compile_shader(svga, &vs->base, &key, &variant);
         }
         if (ret != PIPE_OK)
            goto done;
      }
   }

   if (variant != svga->state.hw_draw.vs) {
      /* Bind the new variant */
      if (variant) {
         ret = svga_set_shader(svga, SVGA3D_SHADERTYPE_VS, variant);
         if (ret != PIPE_OK)
            goto done;
         svga->rebind.flags.vs = false;
      }

      svga->dirty |= SVGA_NEW_VS_VARIANT;
      svga->state.hw_draw.vs = variant;
   }

done:
   SVGA_STATS_TIME_POP(svga_sws(svga));
   return ret;
}

struct svga_tracked_state svga_hw_vs =
{
   "vertex shader (hwtnl)",
   (SVGA_NEW_VS |
    SVGA_NEW_FS |
    SVGA_NEW_TEXTURE_BINDING |
    SVGA_NEW_SAMPLER |
    SVGA_NEW_RAST |
    SVGA_NEW_PRESCALE |
    SVGA_NEW_VELEMENT |
    SVGA_NEW_NEED_SWTNL |
    SVGA_NEW_VS_RAW_BUFFER),
   emit_hw_vs
};
