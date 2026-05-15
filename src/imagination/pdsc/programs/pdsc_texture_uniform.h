/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_TEXTURE_UNIFORM_H
#define PDSC_TEXTURE_UNIFORM_H

#include <stdint.h>

typedef struct _pdsc_program pdsc_program;
enum pdsc_feature;

pdsc_program *pdsc_texture_uniform_gen(void *mem_ctx,
                                       enum pdsc_feature features);

struct pdsc_texture_uniform_arguments {
   uint64_t buffer_addr;
   uint32_t buffer_start;
   uint32_t buffer_count;
};

void pdsc_patch_texture_uniform(pdsc_program *p,
                                struct pdsc_texture_uniform_arguments *args,
                                uint32_t *const_buffer);

#endif /* PDSC_TEXTURE_UNIFORM_H */
