/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pdsc_fence.h"

#include "pdsc/pdsc_internal.h"
#include "pdsc/pdsc_isa.h"
#include "pdsc/pdsc_isa_pack.h"

#include "common/pvr_iface.h"

#include <stdbool.h>
#include <stdint.h>

enum pvr_shared_storing_patch_id {
   PVR_SHARED_STORING_PATCH_ID_DOUTU,
   PVR_SHARED_STORING_PATCH_ID_SHARED_0_DOUTW,
   PVR_SHARED_STORING_PATCH_ID_SHARED_0_VALUE,
};

#define PVR_SHARED_STORING_PATCHES_PER_SHARED 2

#define PVR_SHARED_STORING_PATCH_ID_SHARED_DOUTW(N) \
   (PVR_SHARED_STORING_PATCH_ID_SHARED_0_DOUTW +    \
    PVR_SHARED_STORING_PATCHES_PER_SHARED * N)

#define PVR_SHARED_STORING_PATCH_ID_SHARED_VALUE(N) \
   (PVR_SHARED_STORING_PATCH_ID_SHARED_0_VALUE +    \
    PVR_SHARED_STORING_PATCHES_PER_SHARED * N)

#define PVR_SHARED_STORING_PATCH_COUNT \
   PVR_SHARED_STORING_PATCH_ID_SHARED_VALUE(2)

pdsc_program *pdsc_fence_gen(void *mem_ctx, enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "fence");

   DECL_PTEMP64(p, fence_ptemp, PVR_CDM_PTEMP_FENCE);
   ALLOC_VAL_CONST64(p, zero, 0);

   pdsc_instr_t branch = pdsc_branch_push(p, PDSC_PRED_IF1, true);
   pdsc_add64(p, fence_ptemp, zero, zero);
   pdsc_branch_pop(p, branch);

   pdsc_doutc(p, .end = false);
   pdsc_halt(p);

   return p;
}

void pdsc_patch_fence(pdsc_program *p, uint32_t *const_buffer)
{
   pdsc_patch_program(p, 0, NULL, const_buffer);
}

#define SW_FENCE true

pdsc_program *pdsc_fence_terminate_gen(void *mem_ctx,
                                       enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "fence_terminate");

   DECL_PTEMP64(p, fence_ptemp, PVR_CDM_PTEMP_FENCE);
   ALLOC_VAL_CONST64(p, one, 1);

   pdsc_bra(p, 1, .srcc = PDSC_PRED_IF0, .setc = PDSC_PRED_IF1);
   pdsc_halt(p, .cc = true);
   pdsc_bra(p, 3, .srcc = PDSC_PRED_IF0, .setc = PDSC_PRED_IF0);

   if (SW_FENCE) {
      pdsc_lock(p);
      pdsc_add64(p, fence_ptemp, fence_ptemp, one);
      pdsc_release(p);
      pdsc_instr_t target = pdsc_cmp(p, fence_ptemp, pdsc_ref_imm(1));
      pdsc_bra(p, target, .neg = true);
   }

   pdsc_doutc(p, .end = false);
   pdsc_halt(p);

   return p;
}

void pdsc_patch_fence_terminate(pdsc_program *p, uint32_t *const_buffer)
{
   pdsc_patch_program(p, 0, NULL, const_buffer);
}

pdsc_program *pdsc_shared_storing_gen(void *mem_ctx, enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "shared_storing");

   pdsc_bra(p, 1, .srcc = PDSC_PRED_IF0, .setc = PDSC_PRED_IF1);
   pdsc_halt(p, .cc = true);
   pdsc_bra(p, 3, .srcc = PDSC_PRED_IF0, .setc = PDSC_PRED_IF0);

   for (unsigned i = 0; i < 2; i++) {
      ALLOC_CONST64(p, value, PVR_SHARED_STORING_PATCH_ID_SHARED_VALUE(i));

      pdsc_doutw(p,
                 value,
                 PVR_SHARED_STORING_PATCH_ID_SHARED_DOUTW(i),
                 pdsc_ref_null(),
                 false);
   }

   pdsc_doutu(p,
              PVR_SHARED_STORING_PATCH_ID_DOUTU,
              false,
              .mods.cc = true,
              .mods.end = true);
   pdsc_halt(p);

   return p;
}

void pdsc_patch_shared_storing(pdsc_program *p,
                               struct pdsc_shared_storing_arguments *args,
                               uint32_t *const_buffer)
{
   pdsc_patch patches[PVR_SHARED_STORING_PATCH_COUNT] = {};
   unsigned patch = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(args->values); i++) {
      struct pdsc_doutw_src1 doutw = {
         .ao = i * 2,
         .bsize = PDSC_DOUTW_BSIZE_ALL64,
         .store_dest = PDSC_STORE_DEST_UNIFIED,
         .last_issue = i == ARRAY_SIZE(args->values) - 1,
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_SHARED_STORING_PATCH_ID_SHARED_DOUTW(i),
         .value = pdsc_doutw_src1_pack(p, &doutw),
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_SHARED_STORING_PATCH_ID_SHARED_VALUE(i),
         .value = (args->values[i] << 32ull) | (args->values[i] >> 32ull),
      };
   }

   struct pdsc_doutu_src0 doutu = {
      .sample_rate = PDSC_DOUTU_SAMPLE_RATE_INSTANCE,
      .temps = args->temps,
      .exe_off = args->addr,
   };

   patches[patch++] = (pdsc_patch){
      .patch_id = PVR_SHARED_STORING_PATCH_ID_DOUTU,
      .value = pdsc_doutu_src0_pack(p, &doutu),
   };

   pdsc_patch_program(p, patch, patches, const_buffer);
}
