/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pdsc_pixel_event.h"

#include "pdsc/pdsc_internal.h"
#include "pdsc/pdsc_isa_pack.h"

#include <stdbool.h>
#include <stdint.h>

/* PDSC pixel_event patch IDs */

enum pvr_pixel_event_id {
   PVR_PIXEL_EVENT_ID_DOUTU,
   PVR_PIXEL_EVENT_ID_DOUTW_0,
   PVR_PIXEL_EVENT_ID_DOUTW_1,
   PVR_PIXEL_EVENT_ID_DOUTW_2,
   PVR_PIXEL_EVENT_ID_EMIT_WORD_0,
   PVR_PIXEL_EVENT_ID_EMIT_WORD_1,
   PVR_PIXEL_EVENT_ID_EMIT_WORD_2,
};

pdsc_program *pdsc_pixel_event_gen(void *mem_ctx, enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "pixel_event");

   for (uint32_t i = 0; i < 3; i++) {
      uint32_t id = PVR_PIXEL_EVENT_ID_DOUTW_0 + i;
      uint32_t word_id = PVR_PIXEL_EVENT_ID_EMIT_WORD_0 + i;
      ALLOC_CONST64(p, word, word_id);
      pdsc_doutw(p, word, id, pdsc_ref_null(), false);
   }
   pdsc_doutu(p, PVR_PIXEL_EVENT_ID_DOUTU, false, .mods.end = true);
   pdsc_halt(p);

   return p;
}

/* For the end of render case we never need a doutw */
pdsc_program *pdsc_pixel_event_eor_gen(void *mem_ctx,
                                       enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "pixel_event_eor");

   pdsc_doutu(p, PVR_PIXEL_EVENT_ID_DOUTU, false, .mods.end = true);
   pdsc_halt(p);

   return p;
}

void pdsc_patch_pixel_event(pdsc_program *p,
                            uint32_t temps,
                            uint64_t addr,
                            uint32_t emit_count,
                            uint64_t *emit_words,
                            uint32_t *const_buffer)
{
   struct pdsc_doutu_src0 doutu = {
      .sample_rate = PDSC_DOUTU_SAMPLE_RATE_INSTANCE,
      .temps = temps,
      .exe_off = addr,
   };

   pdsc_patch patches[7] = {
      {
         .patch_id = PVR_PIXEL_EVENT_ID_DOUTU,
         .value = pdsc_doutu_src0_pack(p, &doutu),
      },
   };
   unsigned patch = 1;

   if (emit_words) {
      for (unsigned i = 0; i < 3; i++) {
         struct pdsc_doutw_src1 doutw = {
            .ao = i * 2,
            .bsize = emit_count > i ? PDSC_DOUTW_BSIZE_ALL64
                                    : PDSC_DOUTW_BSIZE_NONE,
            .last_issue = i == 2,
            .store_dest = PDSC_STORE_DEST_COMMON,
         };
         patches[patch++] = (pdsc_patch){
            .patch_id = PVR_PIXEL_EVENT_ID_DOUTW_0 + i,
            .value = pdsc_doutw_src1_pack(p, &doutw),
         };
         patches[patch++] = (pdsc_patch){
            .patch_id = PVR_PIXEL_EVENT_ID_EMIT_WORD_0 + i,
            .value = emit_count > i ? emit_words[i] : 0,
         };
      }
   }

   pdsc_patch_program(p, patch, patches, const_buffer);
}
