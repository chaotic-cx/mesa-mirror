/*
 * Copyright (c) 2012-2015 Etnaviv Project
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sub license,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 *
 * Authors:
 *    Wladimir J. van der Laan <laanwj@gmail.com>
 */

#ifndef H_ETNA_EMIT
#define H_ETNA_EMIT

#include "etna_cs_encode.h"
#include "etnaviv_screen.h"
#include "etnaviv_resource.h"
#include "etnaviv_util.h"
#include "hw/cmdstream.xml.h"

struct etna_context;

static inline void
etna_emit_load_state(struct etna_cmd_stream *stream, const uint32_t offset,
                     const uint16_t count, const int fixp)
{
   etna_cs_emit_load_state(&stream->cs, offset, count, fixp);
}

static inline void
etna_set_state(struct etna_cmd_stream *stream, uint32_t address, uint32_t value)
{
   etna_cmd_stream_reserve(stream, 2);
   etna_cs_set_state(&stream->cs, address, value);
}

static inline void
etna_set_state_reloc(struct etna_cmd_stream *stream, uint32_t address,
                     const struct etna_reloc *reloc)
{
   etna_cmd_stream_reserve(stream, 2);
   etna_emit_load_state(stream, address >> 2, 1, 0);
   etna_cmd_stream_reloc(stream, reloc);
}

static inline void
etna_set_state_multi(struct etna_cmd_stream *stream, uint32_t base,
                     int num, const uint32_t *values)
{
   if (num == 0)
      return;

   /* Reserve one header word per batch, num words of data and one word for
    * potential alignment */
   etna_cmd_stream_reserve(stream,
                           DIV_ROUND_UP(num, ETNA_CS_LOAD_STATE_MAX_COUNT) +
                           num + 1);
   etna_cs_set_state_multi(&stream->cs, base, num, values);
}

void
etna_stall(struct etna_cmd_stream *stream, uint32_t from, uint32_t to);

static inline void
etna_draw_primitives(struct etna_cmd_stream *stream, uint32_t primitive_type,
                     uint32_t start, uint32_t count)
{
   etna_cmd_stream_reserve(stream, 4);

   etna_cmd_stream_emit(stream, VIV_FE_DRAW_PRIMITIVES_HEADER_OP_DRAW_PRIMITIVES);
   etna_cmd_stream_emit(stream, primitive_type);
   etna_cmd_stream_emit(stream, start);
   etna_cmd_stream_emit(stream, count);
}

static inline void
etna_draw_indexed_primitives(struct etna_cmd_stream *stream,
                             uint32_t primitive_type, uint32_t start,
                             uint32_t count, uint32_t offset)
{
   etna_cmd_stream_reserve(stream, 5 + 1);

   etna_cmd_stream_emit(stream, VIV_FE_DRAW_INDEXED_PRIMITIVES_HEADER_OP_DRAW_INDEXED_PRIMITIVES);
   etna_cmd_stream_emit(stream, primitive_type);
   etna_cmd_stream_emit(stream, start);
   etna_cmd_stream_emit(stream, count);
   etna_cmd_stream_emit(stream, offset);
   etna_cmd_stream_emit(stream, 0);
}

/* important: this takes a vertex count, not a primitive count */
static inline void
etna_draw_instanced(struct etna_cmd_stream *stream,
                    uint32_t indexed, uint32_t primitive_type,
                    uint32_t instance_count,
                    uint32_t vertex_count, uint32_t offset)
{
   etna_cmd_stream_reserve(stream, 3 + 1);
   etna_cmd_stream_emit(stream,
      VIV_FE_DRAW_INSTANCED_HEADER_OP_DRAW_INSTANCED |
      COND(indexed, VIV_FE_DRAW_INSTANCED_HEADER_INDEXED) |
      VIV_FE_DRAW_INSTANCED_HEADER_TYPE(primitive_type) |
      VIV_FE_DRAW_INSTANCED_HEADER_INSTANCE_COUNT_LO(instance_count & 0xffff));
   etna_cmd_stream_emit(stream,
      VIV_FE_DRAW_INSTANCED_COUNT_INSTANCE_COUNT_HI(instance_count >> 16) |
      VIV_FE_DRAW_INSTANCED_COUNT_VERTEX_COUNT(vertex_count));
   etna_cmd_stream_emit(stream,
      VIV_FE_DRAW_INSTANCED_START_INDEX(offset));
   etna_cmd_stream_emit(stream, 0);
}

static inline void
etna_draw_indirect(struct etna_cmd_stream *stream,
                   uint32_t primitive_type,
                   struct pipe_resource *buffer,
                   unsigned offset,
                   bool indexed)
{
   etna_cmd_stream_reserve(stream, 2);
   etna_cmd_stream_emit(stream,
      VIV_FE_DRAW_INDIRECT_HEADER_OP_DRAW_INDIRECT |
      VIV_FE_DRAW_INDIRECT_HEADER_TYPE(primitive_type) |
      COND(indexed, VIV_FE_DRAW_INDIRECT_HEADER_INDEXED));
   etna_cmd_stream_reloc(stream, &(struct etna_reloc) {
      .bo = etna_buffer_resource(buffer)->bo,
      .flags = ETNA_RELOC_READ,
      .offset = offset,
   });
}

static inline void
etna_coalesce_start(struct etna_cmd_stream *stream,
                    struct etna_cs_coalesce *coalesce)
{
   etna_cs_coalesce_start(&stream->cs, coalesce);
}

static inline void
etna_coalesce_end(struct etna_cmd_stream *stream,
                  struct etna_cs_coalesce *coalesce)
{
   etna_cs_coalesce_end(&stream->cs, coalesce);
}

static inline void
etna_coalsence_emit(struct etna_cmd_stream *stream,
                    struct etna_cs_coalesce *coalesce, uint32_t reg,
                    uint32_t value)
{
   etna_cs_coalesce_emit(&stream->cs, coalesce, reg, value);
}

static inline void
etna_coalsence_emit_fixp(struct etna_cmd_stream *stream,
                         struct etna_cs_coalesce *coalesce, uint32_t reg,
                         uint32_t value)
{
   etna_cs_coalesce_emit_fixp(&stream->cs, coalesce, reg, value);
}

static inline void
etna_coalsence_emit_reloc(struct etna_cmd_stream *stream,
                          struct etna_cs_coalesce *coalesce, uint32_t reg,
                          const struct etna_reloc *r)
{
   if (r->bo) {
      etna_cs_coalesce_reg(&stream->cs, coalesce, reg, false);
      etna_cmd_stream_reloc(stream, r);
   }
}

void
etna_reserve_emit_space(struct etna_context *ctx);

void
etna_emit_state(struct etna_context *ctx);

#endif
