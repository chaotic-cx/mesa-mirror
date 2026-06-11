/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_PT_H
#define PDSC_PT_H

#include <stdint.h>

#define PDSC_PT_LOAD_STORE_MAX_BUFFER_SIZE 128

typedef struct _pdsc_program pdsc_program;
enum pdsc_feature;

pdsc_program *pdsc_pt_load_gen(void *mem_ctx, enum pdsc_feature features);

pdsc_program *pdsc_pt_store_gen(void *mem_ctx, enum pdsc_feature features);

struct pdsc_pt_arguments {
   uint64_t buffer_addr;
   uint32_t buffer_count;
};

void pdsc_patch_pt_load(pdsc_program *p,
                        struct pdsc_pt_arguments *args,
                        uint32_t *const_buffer);

void pdsc_patch_pt_store(pdsc_program *p,
                         struct pdsc_pt_arguments *args,
                         uint32_t *const_buffer);

#endif /* PDSC_PT_H */
