/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_KICK_USC_H
#define PDSC_KICK_USC_H

#include <stdint.h>

typedef struct _pdsc_program pdsc_program;
enum pdsc_feature;
struct pdsc_doutu_src0;

pdsc_program *pdsc_kick_usc_gen(void *mem_ctx, enum pdsc_feature features);

void pdsc_patch_kick_usc(pdsc_program *p,
                         struct pdsc_doutu_src0 *doutu,
                         uint32_t *const_buffer);

#endif /* PDSC_KICK_USC_H */
