/*
 * Copyright (c) Qualcomm Technologies, Inc. and/or its susidiaries.
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"
#include "nir_vla.h"
#include "nir_builder.h"

#include "vtn_private.h"
#include "vtn_asm.y.h"

/* An implementation of a simplified nir syntax for inline asm() statements.
 * The syntax is private to mesa, intended for example to implement cl
 * extensions which introduce new built-in functions, or other shader code
 * generated at build time.  For example, nir instructions can be added,
 * removed, or renamed at will, so it does not provide a stable interface
 * for external shaders.
 *
 * The syntax, for various reasons, does _not_ try to match nir_print, but
 * instead is designed to be easy to parse.  It has some limitations compared
 * to full blown nir_print style asm, such as no flow control.  If flow
 * control is needed for builtin functions, it can be handled outside of
 * the asm().
 *
 * A simplified inline asm string consists of one or more instructions
 * separated by ';'.  An instruction is specified by <instr_type> : <opcode>,
 * followed by a ',' separated list of arguments.  If an instruction
 * returns a value, that is the first argument.
 *
 * For example, a re-implementation of read_imagef() and write_imagef():
 *
 *    __attribute__((overloadable))
 *    float4 my_read_imagef(__read_only image2d_t img, sampler_t s, int2 coords)
 *    {
 *      float4 result;
 *      float lod = 0;
 *      float2 hlf = (0.5, 0.5);
 *      __asm__("i2f32 $0, %1.xy;"
 *              "fadd $1, $0.xy, %5.xy;"
 *              "txl (float32)%0, $1 (coord), %2 (lod), %3 (texture_offset), %4 (sampler_offset) 2D"
 *              : "=r" (result)
 *              : "r" (coords), "r" (lod), "r" (img), "r" (s), "r" (hlf));
 *      return result;
 *    }
 *
 *    __attribute__((overloadable))
 *    void my_write_imagef(__write_only image2d_t img, int2 coord, float4 color)
 *    {
 *       int4 coord4;
 *       coord4.xy = coord;
 *       coord4.zw = (0, 0);
 *       __asm__("image_store.4:b32 %0, %1, %2, %3, %4 (image_dim=2D, src_type=float32)"
 *               :
 *               : "r" (img), "r" (coord4), "r" (0), "r" (color), "r" (0));
 *    }
 */

void
vtn_asm_handle_prepass_instruction(struct vtn_builder *b, SpvOp opcode,
                                   const uint32_t *w, unsigned count)
{
   if (opcode == SpvOpAsmTargetINTEL) {
      /* I don't think much interesting we can do with this now?  spirv-translator
       * gives us a target triplet like "spirv64-unknown-unknown", and there does
       * not seem to be any way to have asm instructions targetting a specific
       * triplit (ie. like spirv64-nir-private or something like that) in clang.
       */
   } else if (opcode == SpvOpAsmINTEL) {
      /* Generate a nir_function from the asm.  An OpAsmCallINTEL will emit a call
       * to this function.  We skip the vtn_function indirection because there is
       * no traditional function body contained within the spv.
       *
       * 1: result type  - redundant with both OpAsmCallINTEL and the OpTypeFunction?
       * 2: function id  - OpTypeFunction which describes the in/out params of
       *                   the __asm__() "call"
       * 3: triplet      - refers back to the OpAsmTargetINTEL
       * 5+: asm string  - null terminated.. followed by constraints also null
       *                   terminated (which I think we can ignore)
       */
      const struct glsl_type *result_type = vtn_get_type(b, w[1])->type;

      struct vtn_type *func_type = vtn_get_type(b, w[3]);
      vtn_assert(func_type->return_type->type == result_type);

      const char *name = ralloc_asprintf(b, "__asm_%u", w[2]);
      nir_function *func = nir_function_create(b->shader, name);

      func->should_inline = true;

      /* Only expecting "simple" types.. I think.  Otherwise see what
       * vtn_cfg_handle_prepass_instruction() does
       */
      unsigned num_params = func_type->length;
      if (func_type->return_type->base_type != vtn_base_type_void)
         num_params++;

      func->num_params = num_params;
      func->params = rzalloc_array(b->shader, nir_parameter, num_params);

      unsigned idx = 0;
      if (func_type->return_type->base_type != vtn_base_type_void) {
         nir_address_format addr_format =
            vtn_mode_to_address_format(b, vtn_variable_mode_function);
         /* The return value is a regular pointer */
         func->params[idx++] = (nir_parameter) {
            .num_components = nir_address_format_num_components(addr_format),
            .bit_size = nir_address_format_bit_size(addr_format),
            .is_return = true,
            .type = func_type->return_type->type,
         };
      }

      for (unsigned i = 0; i < func_type->length; i++) {
         const struct glsl_type *type = func_type->params[i]->type;

         vtn_assert(glsl_type_is_vector_or_scalar(type));
         vtn_assert(func_type->params[i]->base_type != vtn_base_type_pointer);

         func->params[idx++] = (nir_parameter) {
            .num_components = glsl_get_vector_elements(type),
            .bit_size = glsl_get_bit_size(type),
            .type = type,
         };
      }

      nir_function_impl *impl = nir_function_impl_create(func);
      nir_builder nb = nir_builder_at(nir_before_impl(impl));

      NIR_VLA_ZERO(nir_def *, params, func->num_params);

      /* Pre-populate the input params, so the parser doesn't have to
       * deal with the load_params:
       */
      idx = (func_type->return_type->base_type == vtn_base_type_void) ? 0 : 1;
      for (unsigned i = 0; i < func_type->length; i++, idx++) {
         params[idx] = nir_load_param(&nb, idx);
      }

      char *src = (char *)&w[5];
      if (vtn_asm_parse(b, &nb, src, params, func->num_params, result_type))
         vtn_fail("asm parse failed");

      if (!nir_validate_function(func, "asm"))
         vtn_fail("invalid asm");

      /* If there is a return value, pull it out and generate the store: */
      if (func_type->return_type->base_type != vtn_base_type_void) {
         vtn_assert(params[0]);
         const struct glsl_type *ret_type =
            glsl_get_bare_type(func_type->return_type->type);
         nir_deref_instr *ret_deref =
            nir_build_deref_cast(&nb, nir_load_param(&nb, 0),
                                 nir_var_function_temp, ret_type, 0);
         nir_store_deref(&nb, ret_deref, params[0], ~0);
      }

      struct vtn_function *vtn_func = vtn_zalloc(b, struct vtn_function);

      list_inithead(&vtn_func->body);
      vtn_func->linkage = SpvLinkageTypeMax;
      vtn_func->control = SpvFunctionControlInlineMask;
      vtn_func->type = func_type;
      vtn_func->nir_func = func;

      struct vtn_value *val = vtn_push_value(b, w[2], vtn_value_type_function);
      val->func = vtn_func;
   }
}
