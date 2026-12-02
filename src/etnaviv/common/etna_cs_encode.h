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
