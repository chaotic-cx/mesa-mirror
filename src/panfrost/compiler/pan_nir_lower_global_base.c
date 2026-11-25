/*
 * Copyright © 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "pan_nir.h"

static bool
lower_global_base(nir_builder *b, nir_intrinsic_instr *intr, void *cb_data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant: {
      enum gl_access_qualifier access = nir_intrinsic_access(intr);

      if (intr->intrinsic == nir_intrinsic_load_global_constant)
         access |= ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE;

      b->cursor = nir_before_instr(&intr->instr);
      nir_def *def = nir_load_global_pan(b, intr->def.num_components,
                                         intr->def.bit_size,
                                         intr->src[0].ssa,
                                         .base = 0, .access = access);
      def->divergent = intr->def.divergent;
      def->loop_invariant = intr->def.loop_invariant;
      nir_def_replace(&intr->def, def);

      return true;
   }

   case nir_intrinsic_store_global:
      assert(nir_intrinsic_write_mask(intr) ==
             nir_component_mask(intr->src[0].ssa->num_components));

      b->cursor = nir_instr_remove(&intr->instr);
      nir_store_global_pan(b, intr->src[0].ssa, intr->src[1].ssa,
                           .base = 0,
                           .access = nir_intrinsic_access(intr));
      return true;

   case nir_intrinsic_global_atomic: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *def = nir_global_atomic_pan(b, intr->def.bit_size,
                                          intr->src[0].ssa, intr->src[1].ssa,
                                          .base = 0,
                                          .access = nir_intrinsic_access(intr),
                                          .atomic_op = nir_intrinsic_atomic_op(intr));
      def->divergent = intr->def.divergent;
      def->loop_invariant = intr->def.loop_invariant;
      nir_def_replace(&intr->def, def);

      return true;
   }

   case nir_intrinsic_global_atomic_swap: {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *def = nir_global_atomic_swap_pan(b, intr->def.bit_size,
                                                intr->src[0].ssa, intr->src[1].ssa, intr->src[2].ssa,
                                                .base = 0,
                                                .access = nir_intrinsic_access(intr),
                                                .atomic_op = nir_intrinsic_atomic_op(intr));
      def->divergent = intr->def.divergent;
      def->loop_invariant = intr->def.loop_invariant;
      nir_def_replace(&intr->def, def);

      return true;
   }

   default:
      return false;
   }
}

bool
pan_nir_lower_global_base(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, lower_global_base,
                                     nir_metadata_control_flow, NULL);
}
