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

#ifndef DXIL_NIR_LOWER_VULKAN_SSBO_VAR_PTRS_H
#define DXIL_NIR_LOWER_VULKAN_SSBO_VAR_PTRS_H

#include <stdbool.h>
#include <stdint.h>

#include "nir.h"

#ifdef __cplusplus
extern "C" {
#endif

struct dxil_nir_vulkan_ssbo_var_ptr_binding;

struct dxil_nir_vulkan_ssbo_var_ptr_state {
   struct dxil_nir_vulkan_ssbo_var_ptr_binding *bindings;
   unsigned num_bindings;
   uint32_t total_ids;
};

bool
dxil_nir_lower_vulkan_ssbo_var_ptrs_prepare(
   nir_shader *s,
   void *mem_ctx,
   struct dxil_nir_vulkan_ssbo_var_ptr_state *state,
   bool *needs_lowering_out);

bool
dxil_nir_lower_vulkan_ssbo_var_ptrs(
   nir_shader *s,
   const struct dxil_nir_vulkan_ssbo_var_ptr_state *state);

bool
dxil_nir_resolve_vulkan_ssbo_var_ptrs_const(
   nir_shader *s,
   const struct dxil_nir_vulkan_ssbo_var_ptr_state *state);

bool
dxil_nir_resolve_vulkan_ssbo_var_ptrs(
   nir_shader *s,
   const struct dxil_nir_vulkan_ssbo_var_ptr_state *state);

#ifdef __cplusplus
}
#endif

#endif /* DXIL_NIR_LOWER_VULKAN_SSBO_VAR_PTRS_H */
