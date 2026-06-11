/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_FENCE_H
#define PDSC_FENCE_H

#include <stdint.h>

typedef struct _pdsc_program pdsc_program;
enum pdsc_feature;

pdsc_program *pdsc_fence_gen(void *mem_ctx, enum pdsc_feature features);

void pdsc_patch_fence(pdsc_program *p, uint32_t *const_buffer);

pdsc_program *pdsc_fence_terminate_gen(void *mem_ctx,
                                       enum pdsc_feature features);

void pdsc_patch_fence_terminate(pdsc_program *p, uint32_t *const_buffer);

struct pdsc_shared_storing_arguments {
   uint64_t values[2];
   uint32_t temps;
   uint64_t addr;
};

pdsc_program *pdsc_shared_storing_gen(void *mem_ctx,
                                      enum pdsc_feature features);

void pdsc_patch_shared_storing(pdsc_program *p,
                               struct pdsc_shared_storing_arguments *args,
                               uint32_t *const_buffer);

#endif /* PDSC_FENCE_H */
