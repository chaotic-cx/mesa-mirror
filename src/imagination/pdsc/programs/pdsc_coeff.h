/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_COEFF_H
#define PDSC_COEFF_H

#include "pdsc/pdsc.h"
#include "pdsc/pdsc_isa_pack.h"
#include "pdsc/pdsc_internal.h"
#include "pdsc/pdsc_ops.h"

#include <stdint.h>

#define PVR_COEFF_LOADING_ID_DOUTI_0 0
#define PVR_COEFF_LOADING_ID_DOUTI(i) (PVR_COEFF_LOADING_ID_DOUTI_0 + i)

static inline pdsc_program *pdsc_coeff_loading(void *mem_ctx,
                                               enum pdsc_feature features,
                                               unsigned num_fpu_iterators)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "coeff_loading");

   for (unsigned i = 0; i < num_fpu_iterators; i++)
      pdsc_douti(p, PVR_COEFF_LOADING_ID_DOUTI_0 + i, false);

   pdsc_halt(p);

   pdsc_finalize_program(p);
   pdsc_validate_program(p);
   pdsc_encode_program(p);

   return p;
}

static inline void
pdsc_patch_coeff_loading(pdsc_program *p,
                         uint32_t *data,
                         unsigned num_fpu_iterators,
                         const struct pdsc_douti_src0 *fpu_iterators)
{
   pdsc_patch patches[num_fpu_iterators];

   for (unsigned i = 0; i < num_fpu_iterators; i++) {
      patches[i] = (pdsc_patch){
         .patch_id = PVR_COEFF_LOADING_ID_DOUTI(i),
         .value = pdsc_douti_src0_pack(p, &fpu_iterators[i]),
      };
   }

   pdsc_patch_program(p, num_fpu_iterators, patches, data);
}

#endif /* PDSC_COEFF_H */
