/*
 * Copyright (c) 2012-2015 Etnaviv Project
 * Copyright © 2026 Igalia S.L.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "etna_cs.h"
#include "hw/cmdstream.xml.h"
#include "hw/common.xml.h"
#include "hw/state.xml.h"
#include "hw/state_blt.xml.h"
#include "util/macros.h"

#define ETNA_CS_LOAD_STATE_MAX_COUNT 1023

static inline void
etna_cs_emit_load_state(struct etna_cs *cs, uint32_t offset,
                        uint16_t count, bool fixp)
{
   assert(offset <= VIV_FE_LOAD_STATE_HEADER_OFFSET__MASK);

   etna_cs_emit(cs, VIV_FE_LOAD_STATE_HEADER_OP_LOAD_STATE |
                    (fixp ? VIV_FE_LOAD_STATE_HEADER_FIXP : 0) |
                    VIV_FE_LOAD_STATE_HEADER_OFFSET(offset) |
                    VIV_FE_LOAD_STATE_HEADER_COUNT(count));
}

static inline void
etna_cs_set_state(struct etna_cs *cs, uint32_t address, uint32_t value)
{
   etna_cs_emit_load_state(cs, address >> 2, 1, false);
   etna_cs_emit(cs, value);
}

static inline void
etna_cs_set_state_multi(struct etna_cs *cs, uint32_t base,
                        uint32_t num, const uint32_t *values)
{
   /* A single LOAD_STATE can update at most 1023 states due to the count being
    * 10 bits wide in HW. Split larger updates into batches. */
   while (num > 0) {
      const uint32_t batch_words = MIN2(num, ETNA_CS_LOAD_STATE_MAX_COUNT);

      etna_cs_emit_load_state(cs, base >> 2, batch_words, false);

      for (uint32_t i = 0; i < batch_words; i++)
         etna_cs_emit(cs, values[i]);

      /* add potential padding */
      if ((batch_words % 2) == 0)
         etna_cs_emit(cs, 0);

      num -= batch_words;
      base += batch_words * 4;
      values += batch_words;
   }
}

struct etna_cs_coalesce {
   uint32_t start;
   uint32_t last_reg;
   bool last_fixp;
};

static inline void
etna_cs_coalesce_start(struct etna_cs *cs,
                       struct etna_cs_coalesce *coalesce)
{
   coalesce->start = cs->offset;
   coalesce->last_reg = 0;
   coalesce->last_fixp = false;
}

static inline void
etna_cs_coalesce_end(struct etna_cs *cs,
                     struct etna_cs_coalesce *coalesce)
{
   const uint32_t end = cs->offset;
   const uint32_t size = end - coalesce->start;

   if (size)
      cs->buffer[coalesce->start - 1] |= VIV_FE_LOAD_STATE_HEADER_COUNT(size);

   /* append needed padding */
   if (end % 2 == 1)
      etna_cs_emit(cs, 0xdeadbeef);
}

static inline void
etna_cs_coalesce_reg(struct etna_cs *cs,
                     struct etna_cs_coalesce *coalesce, uint32_t reg, bool fixp)
{
   if (coalesce->last_reg != 0) {
      if (((coalesce->last_reg + 4) != reg) || (coalesce->last_fixp != fixp)) {
         etna_cs_coalesce_end(cs, coalesce);
         etna_cs_emit_load_state(cs, reg >> 2, 0, fixp);
         coalesce->start = cs->offset;
      }
   } else {
      etna_cs_emit_load_state(cs, reg >> 2, 0, fixp);
      coalesce->start = cs->offset;
   }

   coalesce->last_reg = reg;
   coalesce->last_fixp = fixp;
}

static inline void
etna_cs_coalesce_emit(struct etna_cs *cs,
                      struct etna_cs_coalesce *coalesce, uint32_t reg,
                      uint32_t value)
{
   etna_cs_coalesce_reg(cs, coalesce, reg, false);
   etna_cs_emit(cs, value);
}

static inline void
etna_cs_coalesce_emit_fixp(struct etna_cs *cs,
                           struct etna_cs_coalesce *coalesce, uint32_t reg,
                           uint32_t value)
{
   etna_cs_coalesce_reg(cs, coalesce, reg, true);
   etna_cs_emit(cs, value);
}

static inline void
etna_cs_stall(struct etna_cs *cs, uint32_t from, uint32_t to)
{
   const bool blt = (from == SYNC_RECIPIENT_BLT) || (to == SYNC_RECIPIENT_BLT);

   if (blt)
      etna_cs_set_state(cs, VIVS_BLT_ENABLE, 1);

   /* TODO: set bit 28/29 of token after BLT COPY_BUFFER */
   etna_cs_set_state(cs, VIVS_GL_SEMAPHORE_TOKEN,
                     VIVS_GL_SEMAPHORE_TOKEN_FROM(from) |
                     VIVS_GL_SEMAPHORE_TOKEN_TO(to));

   if (from == SYNC_RECIPIENT_FE) {
      /* if the frontend is to be stalled, queue a STALL frontend command */
      etna_cs_emit(cs, VIV_FE_STALL_HEADER_OP_STALL);
      etna_cs_emit(cs, VIV_FE_STALL_TOKEN_FROM(from) |
                       VIV_FE_STALL_TOKEN_TO(to));
   } else {
      /* otherwise, load the STALL token state */
      etna_cs_set_state(cs, VIVS_GL_STALL_TOKEN,
                        VIVS_GL_STALL_TOKEN_FROM(from) |
                        VIVS_GL_STALL_TOKEN_TO(to));
   }

   if (blt)
      etna_cs_set_state(cs, VIVS_BLT_ENABLE, 0);
}

static inline void
etna_cs_draw_primitives(struct etna_cs *cs,
                        uint32_t primitive_type, uint32_t start,
                        uint32_t count)
{
   etna_cs_emit(cs, VIV_FE_DRAW_PRIMITIVES_HEADER_OP_DRAW_PRIMITIVES);
   etna_cs_emit(cs, primitive_type);
   etna_cs_emit(cs, start);
   etna_cs_emit(cs, count);
}

static inline void
etna_cs_draw_indexed_primitives(struct etna_cs *cs,
                                uint32_t primitive_type, uint32_t start,
                                uint32_t count, uint32_t offset)
{
   etna_cs_emit(cs, VIV_FE_DRAW_INDEXED_PRIMITIVES_HEADER_OP_DRAW_INDEXED_PRIMITIVES);
   etna_cs_emit(cs, primitive_type);
   etna_cs_emit(cs, start);
   etna_cs_emit(cs, count);
   etna_cs_emit(cs, offset);
   etna_cs_emit(cs, 0);
}

/* important: this takes a vertex count, not a primitive count */
static inline void
etna_cs_draw_instanced(struct etna_cs *cs, bool indexed,
                       uint32_t primitive_type, uint32_t instance_count,
                       uint32_t vertex_count, uint32_t offset)
{
   etna_cs_emit(cs,
      VIV_FE_DRAW_INSTANCED_HEADER_OP_DRAW_INSTANCED |
      (indexed ? VIV_FE_DRAW_INSTANCED_HEADER_INDEXED : 0) |
      VIV_FE_DRAW_INSTANCED_HEADER_TYPE(primitive_type) |
      VIV_FE_DRAW_INSTANCED_HEADER_INSTANCE_COUNT_LO(instance_count & 0xffff));
   etna_cs_emit(cs,
      VIV_FE_DRAW_INSTANCED_COUNT_INSTANCE_COUNT_HI(instance_count >> 16) |
      VIV_FE_DRAW_INSTANCED_COUNT_VERTEX_COUNT(vertex_count));
   etna_cs_emit(cs, VIV_FE_DRAW_INSTANCED_START_INDEX(offset));
   etna_cs_emit(cs, 0);
}
