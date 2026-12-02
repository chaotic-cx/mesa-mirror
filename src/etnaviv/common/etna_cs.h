/*
 * Copyright © 2026 Igalia S.L.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <assert.h>
#include <stdint.h>

struct etna_cs {
   uint32_t *buffer;
   uint32_t offset; /* in 32-bit words */
   uint32_t size;   /* in 32-bit words */
};

static inline void
etna_cs_emit(struct etna_cs *cs, uint32_t data)
{
   assert(cs->offset < cs->size);
   cs->buffer[cs->offset++] = data;
}
