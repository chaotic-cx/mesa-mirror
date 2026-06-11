/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_DRAW_INDIRECT_H
#define PDSC_DRAW_INDIRECT_H

#include <stdint.h>

typedef struct _pdsc_program pdsc_program;
enum pdsc_feature;

#define DECL_ALIGN(name, n)                             \
   pdsc_program *pdsc_##name##_##n##_gen(void *mem_ctx, \
                                         enum pdsc_feature features);

#define DECL_ALIGNS(name) \
   DECL_ALIGN(name, 0)    \
   DECL_ALIGN(name, 1)    \
   DECL_ALIGN(name, 2)    \
   DECL_ALIGN(name, 3)

DECL_ALIGNS(draw_indirect)
DECL_ALIGNS(draw_indexed_indirect)

struct pdsc_draw_indirect_arguments {
   uint32_t draw_index;

   uint64_t index_buffer_addr;
   uint32_t index_buffer_stride;

   uint64_t indirect_buffer_addr;
   uint8_t indirect_buffer_align;

   uint64_t vdm_buffer_addr;

   uint32_t word0;
};

void pdsc_patch_draw_indirect(pdsc_program *p,
                              struct pdsc_draw_indirect_arguments *args,
                              uint32_t *const_buffer);

#endif /* PDSC_DRAW_INDIRECT_H */
