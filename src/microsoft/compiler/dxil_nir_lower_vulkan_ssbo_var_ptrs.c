/*
 * Copyright © Microsoft Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * on the rights to use, copy, modify, merge, publish, distribute, sub
 * license, and/or sell copies of the Software, and to permit persons to whom
 * the Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHOR(S) AND/OR THEIR SUPPLIERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

#include "dxil_nir_lower_vulkan_ssbo_var_ptrs.h"

#include "dxil_nir.h"

#include "nir_builder.h"
#include "util/ralloc.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"

/* Vulkan SSBO variable pointers in bound mode.
 *
 * Bound-mode SSBO handles are created from a (space, binding) range, and DXIL
 * doesn't allow handles in phis, selects, or comparisons. Direct SSBO accesses
 * keep their hoisted load_vulkan_descriptor untouched; only bindings that
 * participate in non-direct pointer uses (phis, selects, comparisons, or
 * reindexes) are assigned disjoint [base_id, base_id + count) sub-ranges of
 * the 32-bit id space (reserving ~0u for the null pointer) and lowered to
 * (id, offset) integers through initial NIR optimizations.
 *
 * Constant ids resolve back to real descriptors before load/store
 * vectorization so nir_chase_binding() never mistakes a lowered id for a GL
 * binding number; once access bit sizes are final, remaining dynamic ids
 * resolve through an if-ladder over only the participating SSBO bindings.
 */

struct dxil_nir_vulkan_ssbo_var_ptr_binding {
   nir_variable *var;
   uint32_t base_id;
   uint32_t count;
   bool non_writeable;
   bool is_array;
};

struct ssbo_binding_key {
   uint32_t desc_set;
   uint32_t binding;
};

struct ssbo_var_ptr_scan {
   struct util_dynarray participating_keys;
   bool needs_lowering;
   bool has_non_const_unresolved_ssbo_access;
};

struct resolve_ssbo_var_ptr_ctx {
   const struct dxil_nir_vulkan_ssbo_var_ptr_state *state;
   bool const_only;
};

static bool
is_resolved_ssbo_handle(nir_def *def)
{
   nir_scalar comp = nir_scalar_resolved(def, 0);
   return comp.comp == 0 && nir_def_is_intrinsic(comp.def) &&
          nir_def_as_intrinsic(comp.def)->intrinsic == nir_intrinsic_load_vulkan_descriptor;
}

static bool
is_ssbo_load_vulkan_descriptor_use(const nir_src *use_src)
{
   if (nir_src_is_if(use_src) ||
       nir_src_use_instr(use_src)->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_instr *intr =
      nir_instr_as_intrinsic(nir_src_use_instr(use_src));
   return intr->intrinsic == nir_intrinsic_load_vulkan_descriptor &&
          nir_intrinsic_desc_type(intr) == nir_descriptor_type_storage_buffer;
}

static bool
try_get_const_ssbo_id(nir_src src, uint32_t *id_out)
{
   while (true) {
      nir_scalar s = nir_scalar_resolved(src.ssa, 0);
      if (nir_scalar_is_const(s)) {
         *id_out = nir_scalar_as_uint(s);
         return true;
      }
      if (!nir_def_is_intrinsic(s.def) ||
          nir_def_as_intrinsic(s.def)->intrinsic != nir_intrinsic_read_first_invocation)
         return false;
      src = nir_def_as_intrinsic(s.def)->src[0];
   }
}

static bool
has_binding_key(const struct util_dynarray *keys,
                uint32_t desc_set, uint32_t binding)
{
   util_dynarray_foreach(keys, const struct ssbo_binding_key, key) {
      if (key->desc_set == desc_set && key->binding == binding)
         return true;
   }
   return false;
}

static void
add_binding_key(struct util_dynarray *keys,
                uint32_t desc_set, uint32_t binding)
{
   if (has_binding_key(keys, desc_set, binding))
      return;

   struct ssbo_binding_key key = {
      .desc_set = desc_set,
      .binding = binding,
   };
   util_dynarray_append(keys, key);
}

/* Collect every SSBO (desc_set, binding) that participates in a non-direct
 * pointer chain and detect whether bound-mode id lowering is needed.
 */
static void
scan_vulkan_ssbo_var_ptrs(nir_shader *s, struct ssbo_var_ptr_scan *scan)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_vulkan_resource_reindex &&
                nir_intrinsic_desc_type(intr) == nir_descriptor_type_storage_buffer) {
               scan->needs_lowering = true;
               continue;
            }

            if (intr->intrinsic == nir_intrinsic_vulkan_resource_index &&
                nir_intrinsic_desc_type(intr) == nir_descriptor_type_storage_buffer) {
               nir_foreach_use_including_if(use_src, &intr->def) {
                  if (!is_ssbo_load_vulkan_descriptor_use(use_src)) {
                     add_binding_key(&scan->participating_keys,
                                     nir_intrinsic_desc_set(intr),
                                     nir_intrinsic_binding(intr));
                     scan->needs_lowering = true;
                     break;
                  }
               }
               continue;
            }

            if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor &&
                nir_intrinsic_desc_type(intr) == nir_descriptor_type_storage_buffer) {
               nir_intrinsic_instr *src_intr = nir_src_as_intrinsic(intr->src[0]);
               if (!src_intr ||
                   src_intr->intrinsic != nir_intrinsic_vulkan_resource_index ||
                   nir_intrinsic_desc_type(src_intr) != nir_descriptor_type_storage_buffer) {
                  scan->needs_lowering = true;
                  continue;
               }

               nir_foreach_use_including_if(use_src, &intr->def) {
                  if (!dxil_nir_is_direct_ssbo_desc_use(use_src)) {
                     add_binding_key(&scan->participating_keys,
                                     nir_intrinsic_desc_set(src_intr),
                                     nir_intrinsic_binding(src_intr));
                     scan->needs_lowering = true;
                     break;
                  }
               }
               continue;
            }

            unsigned buf_src_idx = 0;
            if (dxil_nir_is_ssbo_resource_intrinsic(intr, &buf_src_idx) &&
                !is_resolved_ssbo_handle(intr->src[buf_src_idx].ssa)) {
               uint32_t const_id;
               if (!try_get_const_ssbo_id(intr->src[buf_src_idx], &const_id) ||
                   const_id != ~0u) {
                  scan->needs_lowering = true;
                  scan->has_non_const_unresolved_ssbo_access = true;
               }
            }
         }
      }
   }
}

static bool
build_vulkan_ssbo_var_ptr_bindings(
   nir_shader *s,
   void *mem_ctx,
   const struct ssbo_var_ptr_scan *scan,
   struct dxil_nir_vulkan_ssbo_var_ptr_state *state)
{
   /* Fail open if an unresolved non-null SSBO access exists without any
    * recorded participating vulkan_resource_index.
    */
   bool collect_all =
      scan->has_non_const_unresolved_ssbo_access &&
      util_dynarray_num_elements(&scan->participating_keys,
                                 struct ssbo_binding_key) == 0;

   unsigned max_vars = 0;
   nir_foreach_variable_with_modes(var, s, nir_var_mem_ssbo) {
      if (collect_all ||
          has_binding_key(&scan->participating_keys,
                          var->data.descriptor_set, var->data.binding))
         max_vars++;
   }

   if (max_vars > 0) {
      state->bindings =
         ralloc_array(mem_ctx, struct dxil_nir_vulkan_ssbo_var_ptr_binding, max_vars);
      if (!state->bindings)
         return false;

      nir_foreach_variable_with_modes(var, s, nir_var_mem_ssbo) {
         if (!collect_all &&
             !has_binding_key(&scan->participating_keys,
                              var->data.descriptor_set, var->data.binding))
            continue;

         bool non_writeable = (var->data.access & ACCESS_NON_WRITEABLE) != 0;
         uint32_t count = glsl_type_is_array(var->type) ? glsl_get_aoa_size(var->type) : 1;
         bool is_array = count != 1;
         unsigned slot = state->num_bindings;
         for (unsigned k = 0; k < state->num_bindings; k++) {
            if (state->bindings[k].var->data.descriptor_set == var->data.descriptor_set &&
                state->bindings[k].var->data.binding == var->data.binding) {
               slot = k;
               break;
            }
         }

         if (slot == state->num_bindings) {
            state->bindings[slot] = (struct dxil_nir_vulkan_ssbo_var_ptr_binding){
               .var = var,
               .count = count,
               .non_writeable = non_writeable,
               .is_array = is_array,
            };
            state->num_bindings++;
         } else {
            /* A binding aliased by both a NonWritable and a writable SSBO
             * variable must stay writable in the lowered id table.
             */
            if (!non_writeable && state->bindings[slot].non_writeable)
               state->bindings[slot].var = var;
            state->bindings[slot].non_writeable &= non_writeable;
            if (count == 0 || state->bindings[slot].count == 0)
               state->bindings[slot].count = 0;
            else
               state->bindings[slot].count = MAX2(state->bindings[slot].count, count);
            state->bindings[slot].is_array |= is_array;
         }
      }
   }

   /* Assign disjoint [base_id, base_id + count) ranges, reserving ~0u for the
    * null SSBO pointer.
    */
   uint64_t sized_total = 0;
   unsigned num_unsized = 0;
   for (unsigned k = 0; k < state->num_bindings; k++) {
      if (state->bindings[k].count == 0)
         num_unsized++;
      else
         sized_total += state->bindings[k].count;
   }

   if (sized_total > UINT32_MAX ||
       (num_unsized > 0 && (sized_total >= UINT32_MAX ||
                            (UINT32_MAX - sized_total) / num_unsized == 0)))
      return false;

   uint32_t unsized_chunk =
      num_unsized ? (uint32_t)((UINT32_MAX - sized_total) / num_unsized) : 0;
   uint64_t next_id = 0;
   for (unsigned k = 0; k < state->num_bindings; k++) {
      uint32_t count = state->bindings[k].count ? state->bindings[k].count : unsized_chunk;
      state->bindings[k].base_id = (uint32_t)next_id;
      state->bindings[k].count = count;
      next_id += count;
   }

   assert(next_id <= UINT32_MAX);
   state->total_ids = (uint32_t)next_id;
   return true;
}

/* Strip bound-mode SSBO load_vulkan_descriptor uses that cannot take a DXIL
 * handle directly while leaving direct SSBO memory accesses on the hoisted
 * descriptor load. Any load_vulkan_descriptor not sourced directly from
 * vulkan_resource_index cannot be emitted in bound mode and is unwrapped
 * completely.
 */
static bool
strip_non_direct_ssbo_desc_loads_instr(nir_builder *b, nir_intrinsic_instr *intr,
                                       UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor ||
       nir_intrinsic_desc_type(intr) != nir_descriptor_type_storage_buffer)
      return false;

   nir_intrinsic_instr *src_intr = nir_src_as_intrinsic(intr->src[0]);
   if (!src_intr ||
       src_intr->intrinsic != nir_intrinsic_vulkan_resource_index ||
       nir_intrinsic_desc_type(src_intr) != nir_descriptor_type_storage_buffer) {
      nir_def_replace(&intr->def, intr->src[0].ssa);
      return true;
   }

   bool has_non_direct = false;
   nir_foreach_use_including_if(use_src, &intr->def) {
      if (!dxil_nir_is_direct_ssbo_desc_use(use_src)) {
         has_non_direct = true;
         break;
      }
   }
   if (!has_non_direct)
      return false;

   bool progress =
      dxil_nir_replace_non_direct_ssbo_desc_uses(b, &intr->def, intr->src[0].ssa);
   if (nir_def_is_unused(&intr->def)) {
      nir_instr_remove(&intr->instr);
      progress = true;
   }
   return progress;
}

static bool
lower_vulkan_ssbo_var_ptr_ids_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct dxil_nir_vulkan_ssbo_var_ptr_state *state = data;
   if (!nir_intrinsic_has_desc_type(intr) ||
       nir_intrinsic_desc_type(intr) != nir_descriptor_type_storage_buffer)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      bool has_non_lvd_use = false;
      nir_foreach_use_including_if(use_src, &intr->def) {
         if (!is_ssbo_load_vulkan_descriptor_use(use_src)) {
            has_non_lvd_use = true;
            break;
         }
      }
      if (!has_non_lvd_use)
         return false;

      unsigned set = nir_intrinsic_desc_set(intr);
      unsigned binding = nir_intrinsic_binding(intr);
      nir_def *repl = nir_imm_ivec2(b, -1, -1);
      for (unsigned k = 0; k < state->num_bindings; k++) {
         if (state->bindings[k].var->data.descriptor_set == set &&
             state->bindings[k].var->data.binding == binding) {
            nir_def *id = state->bindings[k].is_array ?
               nir_iadd_imm(b, intr->src[0].ssa, state->bindings[k].base_id) :
               nir_imm_int(b, state->bindings[k].base_id);
            repl = nir_vec2(b, id, nir_imm_int(b, 0));
            break;
         }
      }

      nir_foreach_use_including_if_safe(use_src, &intr->def) {
         if (!is_ssbo_load_vulkan_descriptor_use(use_src))
            nir_src_rewrite(use_src, repl);
      }
      if (nir_def_is_unused(&intr->def))
         nir_instr_remove(&intr->instr);
      return true;
   }
   case nir_intrinsic_vulkan_resource_reindex:
      nir_def_replace(&intr->def,
                      nir_vec2(b,
                               nir_iadd(b, nir_channel(b, intr->src[0].ssa, 0),
                                        intr->src[1].ssa),
                               nir_imm_int(b, 0)));
      return true;
   default:
      return false;
   }
}

static nir_def *
build_vulkan_ssbo_var_handle(nir_builder *b,
                             const struct dxil_nir_vulkan_ssbo_var_ptr_binding *binding,
                             nir_def *elem)
{
   /* Only descriptor arrays can have a non-zero element. */
   nir_def *arr_elem = binding->is_array ? elem : nir_imm_int(b, 0);
   nir_def *vri = nir_vulkan_resource_index(b, 2, 32, arr_elem,
                                            .desc_set = binding->var->data.descriptor_set,
                                            .binding = binding->var->data.binding,
                                            .desc_type = nir_descriptor_type_storage_buffer,
                                            .resource_type = binding->var->data.resource_type);
   nir_def *lvd = nir_load_vulkan_descriptor(b, 2, 32, vri,
                                             .desc_type = nir_descriptor_type_storage_buffer);
   return nir_channel(b, lvd, 0);
}

static const struct dxil_nir_vulkan_ssbo_var_ptr_binding *
find_vulkan_ssbo_var_ptr_binding(const struct dxil_nir_vulkan_ssbo_var_ptr_state *state,
                                 uint32_t id)
{
   if (id >= state->total_ids)
      return NULL;

   unsigned lo = 0, hi = state->num_bindings;
   while (lo < hi) {
      unsigned mid = lo + (hi - lo) / 2;
      const struct dxil_nir_vulkan_ssbo_var_ptr_binding *binding = &state->bindings[mid];
      if (id < binding->base_id)
         hi = mid;
      else if (id - binding->base_id >= binding->count)
         lo = mid + 1;
      else
         return binding;
   }
   return NULL;
}

/* Without state (bindless mode, or bound mode without SSBO variable pointers),
 * this only drops accesses through null SSBO pointers. Otherwise it maps the
 * ids from lower_vulkan_ssbo_var_ptr_ids_instr() back to descriptors. Writes
 * are never routed to NonWritable SSBOs.
 */
static bool
resolve_vulkan_ssbo_var_ptr_access_instr(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct resolve_ssbo_var_ptr_ctx *ctx = data;
   const struct dxil_nir_vulkan_ssbo_var_ptr_state *state = ctx->state;
   unsigned buf_src_idx = 0;
   if (!dxil_nir_is_ssbo_resource_intrinsic(intr, &buf_src_idx) ||
       is_resolved_ssbo_handle(intr->src[buf_src_idx].ssa))
      return false;

   bool has_dest = nir_intrinsic_infos[intr->intrinsic].has_dest;
   b->cursor = nir_before_instr(&intr->instr);

   if (!state) {
      uint32_t id;
      if (!try_get_const_ssbo_id(intr->src[buf_src_idx], &id) || id != ~0u)
         return false;
      if (has_dest)
         nir_def_rewrite_uses(&intr->def,
                              nir_imm_zero(b, intr->def.num_components, intr->def.bit_size));
      nir_instr_remove(&intr->instr);
      return true;
   }

   bool is_write = intr->intrinsic == nir_intrinsic_store_ssbo ||
                   intr->intrinsic == nir_intrinsic_ssbo_atomic ||
                   intr->intrinsic == nir_intrinsic_ssbo_atomic_swap;

   uint32_t const_id;
   if (try_get_const_ssbo_id(intr->src[buf_src_idx], &const_id)) {
      const struct dxil_nir_vulkan_ssbo_var_ptr_binding *binding =
         find_vulkan_ssbo_var_ptr_binding(state, const_id);
      if (!binding || (is_write && binding->non_writeable)) {
         if (has_dest)
            nir_def_rewrite_uses(&intr->def,
                                 nir_imm_zero(b, intr->def.num_components, intr->def.bit_size));
         nir_instr_remove(&intr->instr);
         return true;
      }
      nir_src_rewrite(&intr->src[buf_src_idx],
                      build_vulkan_ssbo_var_handle(b, binding,
                                                   nir_imm_int(b, const_id - binding->base_id)));
      return true;
   }

   if (ctx->const_only)
      return false;

   nir_def *id = intr->src[buf_src_idx].ssa;
   nir_def *res = has_dest ? nir_imm_zero(b, intr->def.num_components, intr->def.bit_size) : NULL;

   for (unsigned k = 0; k < state->num_bindings; k++) {
      const struct dxil_nir_vulkan_ssbo_var_ptr_binding *binding = &state->bindings[k];
      if (is_write && binding->non_writeable)
         continue;
      nir_def *elem = binding->is_array ?
         (binding->base_id ? nir_iadd_imm(b, id, (uint32_t)(0u - binding->base_id)) : id) :
         nir_imm_int(b, 0);
      nir_def *cond = binding->is_array ?
         nir_ult_imm(b, elem, binding->count) :
         nir_ieq_imm(b, id, binding->base_id);
      nir_if *nif = nir_push_if(b, cond);
      nir_def *handle = build_vulkan_ssbo_var_handle(b, binding, elem);
      nir_intrinsic_instr *clone =
         nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      nir_builder_instr_insert(b, &clone->instr);
      nir_src_rewrite(&clone->src[buf_src_idx], handle);
      nir_pop_if(b, nif);
      if (has_dest)
         res = nir_if_phi(b, &clone->def, res);
   }

   if (has_dest)
      nir_def_rewrite_uses(&intr->def, res);
   nir_instr_remove(&intr->instr);
   return true;
}

bool
dxil_nir_lower_vulkan_ssbo_var_ptrs_prepare(
   nir_shader *s,
   void *mem_ctx,
   struct dxil_nir_vulkan_ssbo_var_ptr_state *state,
   bool *needs_lowering_out)
{
   *state = (struct dxil_nir_vulkan_ssbo_var_ptr_state){ 0 };
   *needs_lowering_out = false;

   struct ssbo_var_ptr_scan scan = { 0 };
   util_dynarray_init(&scan.participating_keys, NULL);
   scan_vulkan_ssbo_var_ptrs(s, &scan);

   bool ok = !scan.needs_lowering ||
             build_vulkan_ssbo_var_ptr_bindings(s, mem_ctx, &scan, state);
   util_dynarray_fini(&scan.participating_keys);
   if (!ok)
      return false;

   *needs_lowering_out = scan.needs_lowering;
   return true;
}

bool
dxil_nir_lower_vulkan_ssbo_var_ptrs(
   nir_shader *s,
   const struct dxil_nir_vulkan_ssbo_var_ptr_state *state)
{
   assert(state);
   struct dxil_nir_vulkan_ssbo_var_ptr_state state_copy = *state;
   bool progress = nir_shader_intrinsics_pass(s, strip_non_direct_ssbo_desc_loads_instr,
                                              nir_metadata_control_flow, NULL);
   progress |= nir_shader_intrinsics_pass(s, lower_vulkan_ssbo_var_ptr_ids_instr,
                                          nir_metadata_control_flow, &state_copy);
   return progress;
}

bool
dxil_nir_resolve_vulkan_ssbo_var_ptrs_const(
   nir_shader *s,
   const struct dxil_nir_vulkan_ssbo_var_ptr_state *state)
{
   struct resolve_ssbo_var_ptr_ctx ctx = {
      .state = state,
      .const_only = true,
   };
   return nir_shader_intrinsics_pass(s, resolve_vulkan_ssbo_var_ptr_access_instr,
                                     nir_metadata_control_flow, &ctx);
}

bool
dxil_nir_resolve_vulkan_ssbo_var_ptrs(
   nir_shader *s,
   const struct dxil_nir_vulkan_ssbo_var_ptr_state *state)
{
   struct resolve_ssbo_var_ptr_ctx ctx = {
      .state = state,
      .const_only = false,
   };
   return nir_shader_intrinsics_pass(s, resolve_vulkan_ssbo_var_ptr_access_instr,
                                     state ? nir_metadata_none : nir_metadata_control_flow,
                                     &ctx);
}
