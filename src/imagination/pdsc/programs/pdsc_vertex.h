/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef PDSC_VERTEX_H
#define PDSC_VERTEX_H

#include <stdbool.h>
#include <stdint.h>

typedef struct _pdsc_program pdsc_program;
enum pdsc_feature;

pdsc_program *pdsc_vertex_shader_gen(void *mem_ctx, enum pdsc_feature features);

pdsc_program *pdsc_vertex_shader_sa_gen(void *mem_ctx,
                                        enum pdsc_feature features);

void pdsc_patch_vertex_shader(pdsc_program *p,
                              uint32_t stream_count,
                              uint64_t stream_addr,
                              uint32_t stride,
                              bool writeout,
                              uint16_t reg,
                              uint32_t temps,
                              uint64_t addr,
                              uint32_t *const_buffer);
void pdsc_patch_vertex_shader_sa(pdsc_program *p,
                                 uint32_t shareds,
                                 uint64_t shareds_addr,
                                 uint32_t temps,
                                 uint64_t addr,
                                 uint32_t *const_buffer);

#endif /* PDSC_VERTEX_H */
