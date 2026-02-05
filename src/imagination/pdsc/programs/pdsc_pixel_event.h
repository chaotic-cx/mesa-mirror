/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_PIXEL_EVENT_H
#define PDSC_PIXEL_EVENT_H

#include <stdint.h>

typedef struct _pdsc_program pdsc_program;
enum pdsc_feature;

pdsc_program *pdsc_pixel_event_gen(void *mem_ctx, enum pdsc_feature features);

/* For the end of render case we never need a doutw */
pdsc_program *pdsc_pixel_event_eor_gen(void *mem_ctx,
                                       enum pdsc_feature features);

void pdsc_patch_pixel_event(pdsc_program *p,
                            uint32_t temps,
                            uint64_t addr,
                            uint32_t emit_count,
                            uint64_t *emit_words,
                            uint32_t *const_buffer);

#endif /* PDSC_PIXEL_EVENT_H */
