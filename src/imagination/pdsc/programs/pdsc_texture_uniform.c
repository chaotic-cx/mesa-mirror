/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pdsc_texture_uniform.h"

#include "pdsc/pdsc.h"
#include "pdsc/pdsc_internal.h"
#include "pdsc/pdsc_isa_pack.h"

#include <stdbool.h>
#include <stdint.h>

/* PDSC texture uniform program */
enum pvr_texture_uniform_id {
   PVR_TEXTURE_UNIFORM_PATCH_ID_TEXTURE_DOUTD_SRC0,
   PVR_TEXTURE_UNIFORM_PATCH_ID_TEXTURE_DOUTD_SRC1,
};

pdsc_program *pdsc_texture_uniform_gen(void *mem_ctx,
                                       enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "texture_uniform");

   pdsc_doutd(p,
              PVR_TEXTURE_UNIFORM_PATCH_ID_TEXTURE_DOUTD_SRC0,
              PVR_TEXTURE_UNIFORM_PATCH_ID_TEXTURE_DOUTD_SRC1,
              false,
              .mods.end = true);

   return p;
}

void pdsc_patch_texture_uniform(pdsc_program *p,
                                struct pdsc_texture_uniform_arguments *args,
                                uint32_t *const_buffer)
{
   struct pdsc_doutd_src0 src0 = {
      .sbase = args->buffer_addr,
   };
   struct pdsc_doutd_src1 src1 = {
      .ao = args->buffer_start,
      .bsize = args->buffer_count,
      .store_dest = PDSC_STORE_DEST_COMMON,
      .last_issue = true,
   };
   pdsc_patch patches[] = {
      {
         .patch_id = PVR_TEXTURE_UNIFORM_PATCH_ID_TEXTURE_DOUTD_SRC0,
         .value = pdsc_doutd_src0_pack(p, &src0),
      },
      {
         .patch_id = PVR_TEXTURE_UNIFORM_PATCH_ID_TEXTURE_DOUTD_SRC1,
         .value = pdsc_doutd_src1_pack(p, &src1),
      },
   };

   pdsc_patch_program(p, ARRAY_SIZE(patches), patches, const_buffer);
}
