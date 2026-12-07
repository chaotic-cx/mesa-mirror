/*
 * Copyright 2026 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include "util/bitset.h"
#include "jay_builder.h"
#include "jay_builder_opcodes.h"
#include "jay_ir.h"
#include "jay_opcodes.h"
#include "jay_private.h"

/*
 * Jay's RA handles only a single homogenous bitsize for indices in the IR,
 * but our pre-RA IR has both 16-bit and 32-bit defs for conveniences. Teaching
 * RA to handle mixed bitsizes is possible but challenging. Here we opt for a
 * much simpler solution: lower everything to 16-bit definitions and treat
 * 32-bit as a vec2. Thanks to Jay's implicit vector handling, this is a better
 * idea than it might sound.
 *
 * Lowering to 16-bit has a few steps. First we remap all indices and lower all
 * sizes to 16-bit. As we go, we lower and copy propagate away unpack
 * instructions. Then we split phi sources in a second pass and lower packs. Now
 * we have something 16-bit enough for RA to ingest.
 *
 * From there we need to clean up (via dead code elimination) and recalculate
 * liveness since the metadata is all wrong now.
 *
 * The last step is to shrink, since the above process leaves partially dead
 * phis, which DCE can't eliminate (it only knows about scalar phis) but RA
 * cannot tolerate (phi destinations are assumed live). That's easy to do using
 * the results of liveness analysis.
 */

static void
lower_dst(jay_function *f, jay_inst *I, uint32_t *remap, jay_def *def)
{
   if (!jay_is_null(*def)) {
      jay_foreach_comp(*def, c) {
         remap[jay_channel(*def, c)] = f->ssa_alloc + (c << def->size);
      }

      def->_payload = f->ssa_alloc;
      def->num_values_m1 = (jay_num_values(*def) << def->size) - 1;
      def->size = JAY_SIZE_16;
      f->ssa_alloc += jay_num_values(*def);
   }
}

static void
pass(jay_function *f)
{
   uint32_t *remap = calloc(f->ssa_alloc, sizeof(*remap));
   f->ssa_alloc = 1;

   /* First pass: lowering & remapping */
   jay_foreach_inst_in_func_safe(f, block, I) {
      jay_foreach_ssa_src(I, s) {
         uint32_t indices[JAY_MAX_DEF_LENGTH] = {};
         unsigned n = 0;
         jay_foreach_comp(I->src[s], c) {
            for (unsigned i = 0; i < jay_size_regs(I->src[s].size); ++i) {
               unsigned idx = jay_channel(I->src[s], c);
               indices[n++] = idx ? remap[idx] + i : 0;
            }
         }

         jay_builder b = jay_init_builder(f, jay_before_inst(I));
         jay_def c = jay_collect(&b, I->src[s].file, 16, indices, n);
         jay_replace_src(&I->src[s], c);
      }

      if (I->op == JAY_OPCODE_UNPACK) {
         remap[jay_channel(I->dst, 0)] = jay_channel(I->src[0], 0);
         remap[jay_channel(I->dst, 1)] = jay_channel(I->src[0], 1);
         jay_remove_instruction(I);
      } else {
         lower_dst(f, I, remap, &I->dst);
         lower_dst(f, I, remap, &I->cond_flag);

         if (I->op == JAY_OPCODE_PRELOAD) {
            jay_set_preload_reg(I, jay_preload_reg(I) * 2);
         }
      }
   }

   /* Second pass: lowering after remapping */
   jay_foreach_inst_in_func_safe(f, block, I) {
      jay_builder b = jay_init_builder(f, jay_after_inst(I));

      if (I->op == JAY_OPCODE_PHI_SRC) {
         jay_set_phi_src_index(I, remap[jay_phi_src_index(I)]);
      }

      if (I->op == JAY_OPCODE_PHI_SRC && I->type == JAY_TYPE_U32) {
         I->type = JAY_TYPE_U16;
         jay_builder b = jay_init_builder(f, jay_before_inst(I));
         jay_inst *clone = jay_clone_inst(&b, I, I->num_srcs);
         jay_replace_src(&I->src[0], jay_extract(I->src[0], 0));
         jay_replace_src(&clone->src[0], jay_extract(clone->src[0], 1));
         jay_set_phi_src_index(clone, jay_phi_src_index(clone) + 1);
         jay_builder_insert(&b, clone);
      } else if (I->op == JAY_OPCODE_PACK) {
         b.cursor = jay_before_inst(I);

         if (I->dst.file == GPR) {
            I->src[0] = jay_as_gpr(&b, I->src[0]);
            I->src[1] = jay_as_gpr(&b, I->src[1]);
         }

         if (jay_defs_equivalent(I->src[0], I->src[1])) {
            jay_def copy = jay_alloc_def(&b, I->src[0].file, 16, 1);
            jay_MOV(&b, copy, I->src[1])->type = JAY_TYPE_U16;
            I->src[1] = copy;
         }

         I->op = JAY_OPCODE_MOV;
         I->src[0] = jay_collect_two(&b, I->src[0], I->src[1]);
         jay_shrink_isa_sources(I, 1);
      }
   }

   free(remap);

   /* Clean up and recalculate liveness */
   jay_opt_dead_code(f->shader);
   jay_compute_liveness(f);
   jay_validate(f->shader, "after 16-bit lowering");
   jay_calculate_last_use(f);

   /* Shrink phis to ensure there are no dead phi indices. RA relies on that
    * invariant.
    */
   jay_foreach_inst_in_func_safe(f, block, I) {
      if (I->op == JAY_OPCODE_PHI_DST && I->type == JAY_TYPE_U32) {
         if (BITSET_TEST(f->dead_defs, jay_channel(I->dst, 0))) {
            I->type = JAY_TYPE_U16;
            I->dst.num_values_m1--;
            I->dst._payload++;
         } else if (BITSET_TEST(f->dead_defs, jay_channel(I->dst, 1))) {
            I->type = JAY_TYPE_U16;
            I->dst.num_values_m1--;
         }
      }

      if (I->op == JAY_OPCODE_PHI_SRC &&
          BITSET_TEST(f->dead_defs, jay_phi_src_index(I))) {
         jay_remove_instruction(I);
      }
   }
}

JAY_DEFINE_FUNCTION_PASS(jay_lower_to_16b, pass);
