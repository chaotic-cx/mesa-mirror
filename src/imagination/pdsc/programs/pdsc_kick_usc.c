/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pdsc_kick_usc.h"

#include "pdsc/pdsc_internal.h"
#include "pdsc/pdsc_isa_pack.h"

#include "common/pvr_iface.h"

#include <stdbool.h>
#include <stdint.h>

enum pvr_kick_usc_id {
   /** Ref ID for CS zero load dest. */
   PVR_KICK_USC_ID_DOUTU_SRC0,
};

pdsc_program *pdsc_kick_usc_gen(void *mem_ctx, enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "kick_usc");

   pdsc_doutu(p, PVR_KICK_USC_ID_DOUTU_SRC0, false);

   pdsc_halt(p);

   return p;
}

void pdsc_patch_kick_usc(pdsc_program *p,
                         struct pdsc_doutu_src0 *doutu,
                         uint32_t *const_buffer)
{
   pdsc_patch patch = {
      .patch_id = PVR_KICK_USC_ID_DOUTU_SRC0,
      .value = pdsc_doutu_src0_pack(p, doutu),
   };

   pdsc_patch_program(p, 1, &patch, const_buffer);
}
