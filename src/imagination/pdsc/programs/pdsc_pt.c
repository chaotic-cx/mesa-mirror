/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pdsc_pt.h"

#include "pdsc/pdsc_internal.h"
#include "pdsc/pdsc_isa_pack.h"

#include <stdbool.h>
#include <stdint.h>

#define QWORDS_PER_LOAD 4
#define DWORDS_PER_STORE 8

#define PVR_PT_LOAD_COUNT \
   (PDSC_PT_LOAD_STORE_MAX_BUFFER_SIZE / (sizeof(uint64_t) * QWORDS_PER_LOAD))

#define PVR_PT_LOAD_REF_ID_PTEMP_BASE(i) i
#define PVR_PT_LOAD_PATCH_ID_LD_SRC0(i) i

#define PVR_PT_STORE_COUNT \
   (PDSC_PT_LOAD_STORE_MAX_BUFFER_SIZE / (sizeof(uint32_t) * DWORDS_PER_STORE))

#define PVR_PT_STORE_REF_ID_PTEMP_BASE(i) i
#define PVR_PT_STORE_PATCH_ID_ST_SRC0(i) i

pdsc_program *pdsc_pt_load_gen(void *mem_ctx, enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "pt_load");
   for (unsigned i = 0; i < PVR_PT_LOAD_COUNT; i++) {
      pdsc_ld(p,
              pdsc_ref_ptemp64(2 * i * QWORDS_PER_LOAD),
              PVR_PT_LOAD_REF_ID_PTEMP_BASE(i),
              PVR_PT_LOAD_PATCH_ID_LD_SRC0(i),
              false);
   }
   pdsc_wdf(p);
   pdsc_halt(p);

   return p;
}

pdsc_program *pdsc_pt_store_gen(void *mem_ctx, enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "pt_store");
   for (unsigned i = 0; i < PVR_PT_STORE_COUNT; i++) {
      pdsc_st(p,
              pdsc_ref_ptemp32(i * DWORDS_PER_STORE),
              PVR_PT_STORE_REF_ID_PTEMP_BASE(i),
              PVR_PT_STORE_PATCH_ID_ST_SRC0(i),
              true);
   }
   pdsc_wdf(p);
   pdsc_halt(p);

   return p;
}

void pdsc_patch_pt_load(pdsc_program *p,
                        struct pdsc_pt_arguments *args,
                        uint32_t *const_buffer)
{
   pdsc_patch patches[PVR_PT_LOAD_COUNT];
   unsigned patch = 0;

   for (unsigned i = 0; i < PVR_PT_LOAD_COUNT; i++) {
      struct pdsc_ld64_src0 ld64 = {
         .dest = pdsc_load_ref(p, PVR_PT_LOAD_REF_ID_PTEMP_BASE(i)),
         .srcadd = args->buffer_addr + i * sizeof(uint64_t) * QWORDS_PER_LOAD,
         .count8 = QWORDS_PER_LOAD,
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_PT_LOAD_PATCH_ID_LD_SRC0(i),
         .value = pdsc_ld64_src0_pack(p, &ld64),
      };
   }

   pdsc_patch_program(p, patch, patches, const_buffer);
}

void pdsc_patch_pt_store(pdsc_program *p,
                         struct pdsc_pt_arguments *args,
                         uint32_t *const_buffer)
{
   pdsc_patch patches[PVR_PT_STORE_COUNT];
   unsigned patch = 0;

   for (unsigned i = 0; i < PVR_PT_STORE_COUNT; i++) {
      struct pdsc_st32_src0 st32 = {
         .src = pdsc_load_ref(p, PVR_PT_STORE_REF_ID_PTEMP_BASE(i)),
         .dstadd = args->buffer_addr + i * sizeof(uint32_t) * DWORDS_PER_STORE,
         .count4 = DWORDS_PER_STORE,
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_PT_STORE_PATCH_ID_ST_SRC0(i),
         .value = pdsc_st32_src0_pack(p, &st32),
      };
   }

   pdsc_patch_program(p, patch, patches, const_buffer);
}
