/*
 * Copyright © 2025 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"
#include "nir_builder.h"

static bool
nir_lower_halt_to_return_impl(nir_function_impl *impl)
{
   bool progress = false;

   nir_foreach_block(block, impl) {
      if (exec_list_is_empty(&block->instr_list))
         continue;

      nir_instr *instr = nir_block_last_instr(block);
      if (instr->type != nir_instr_type_jump)
         continue;

      nir_jump_instr *jump = nir_instr_as_jump(instr);
      if (jump->type != nir_jump_halt)
         continue;

      jump->type = nir_jump_return;
      progress = true;
   }

   return nir_progress(progress, impl,
                       nir_metadata_all & ~nir_metadata_divergence);
}

bool
nir_lower_halt_to_return(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir)
      progress |= nir_lower_halt_to_return_impl(impl);

   return progress;
}
