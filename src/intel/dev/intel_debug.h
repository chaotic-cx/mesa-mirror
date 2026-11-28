/*
 * Copyright 2003 VMware, Inc.
 * Copyright © 2007 Intel Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial
 * portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE COPYRIGHT OWNER(S) AND/OR ITS SUPPLIERS BE
 * LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
 * OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
 * WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef INTEL_DEBUG_H
#define INTEL_DEBUG_H

#include <stdint.h>
#include "compiler/shader_enums.h"
#include "util/bitset.h"
#include "util/macros.h"

#ifdef __cplusplus
extern "C" {
#endif
/**
 * \file intel_debug.h
 *
 * Basic INTEL_DEBUG environment variable handling.  This file defines the
 * list of debugging flags, as well as some macros for handling them.
 */

enum intel_debug_flag {
   DEBUG_TEXTURE = 0,
   DEBUG_BLIT,
   DEBUG_PERF,
   DEBUG_PERFMON,
   DEBUG_BATCH,
   DEBUG_BUFMGR,
   DEBUG_SYNC,
   DEBUG_SF,
   DEBUG_SUBMIT,
   DEBUG_URB,
   DEBUG_CLIP,
   DEBUG_STALL,
   DEBUG_NO_RESOURCE_BARRIER,
   DEBUG_BLORP,
   DEBUG_NO_DUAL_OBJECT_GS,
   DEBUG_OPTIMIZER,
   DEBUG_MDA,
   DEBUG_INTERNAL,
   DEBUG_ANNOTATION,
   DEBUG_NO_OACONFIG,
   DEBUG_NO_FILL_OPT,
   DEBUG_SPILL_FS,
   DEBUG_SPILL_VEC4,
   DEBUG_HEX,
   DEBUG_NO_COMPACTION,
   DEBUG_L3,
   DEBUG_NO_CCS,
   DEBUG_NO_HIZ,
   DEBUG_NO_CCS_MODIFIER,
   DEBUG_COLOR,
   DEBUG_REEMIT,
   DEBUG_SOFT64,
   DEBUG_BT,
   DEBUG_PIPE_CONTROL,
   DEBUG_NO_FAST_CLEAR,
   DEBUG_CAPTURE_ALL,
   DEBUG_PERF_SYMBOL_NAMES,
   DEBUG_SWSB_STALL,
   DEBUG_HEAPS,
   DEBUG_ISL,
   DEBUG_SPARSE,
   DEBUG_DRAW_BKP,
   DEBUG_DISPATCH_BKP,
   DEBUG_BATCH_STATS,
   DEBUG_REG_PRESSURE,
   DEBUG_CL_QUIET,
   DEBUG_BVH_BLAS,
   DEBUG_BVH_TLAS,
   DEBUG_BVH_BLAS_IR_HDR,
   DEBUG_BVH_TLAS_IR_HDR,
   DEBUG_BVH_BLAS_IR_AS,
   DEBUG_BVH_TLAS_IR_AS,
   DEBUG_BVH_PCREL_MAP,
   DEBUG_BVH_UPDATE_AS,
   DEBUG_BVH_NO_BUILD,
   DEBUG_NO_SEND_GATHER,
   DEBUG_NO_VRT,
   DEBUG_NO_JAY,
   DEBUG_RT_NO_TRACE,
   DEBUG_RT_NO_AHS,
   DEBUG_RT_NO_CHS,
   DEBUG_SHADERS_LINENO,
   DEBUG_SHADER_HASH,
   DEBUG_CMAT_CONVERT,
   /* Keep the stages grouped */
   DEBUG_VS,
   DEBUG_TCS,
   DEBUG_TES,
   DEBUG_GS,
   DEBUG_WM,
   DEBUG_TASK,
   DEBUG_MESH,
   DEBUG_CS,
   DEBUG_RT,

   /* Must be the last entry */
   INTEL_DEBUG_MAX,
};

extern BITSET_WORD intel_debug[BITSET_WORDS(INTEL_DEBUG_MAX)];


/* Check if a debug flag is enabled by testing its bit position */
#define INTEL_DEBUG(flag) unlikely(BITSET_TEST(intel_debug, (flag)))

/* These flags are not compatible with the disk shader cache */
#define DEBUG_DISK_CACHE_DISABLE_MASK 0

/* Flags to determine what bvh to dump out */
#define INTEL_DEBUG_BVH_ANY (unlikely(INTEL_DEBUG(DEBUG_BVH_BLAS) ||    \
                                      INTEL_DEBUG(DEBUG_BVH_TLAS) ||    \
                                      INTEL_DEBUG(DEBUG_BVH_BLAS_IR_HDR) || \
                                      INTEL_DEBUG(DEBUG_BVH_TLAS_IR_HDR) || \
                                      INTEL_DEBUG(DEBUG_BVH_BLAS_IR_AS) || \
                                      INTEL_DEBUG(DEBUG_BVH_TLAS_IR_AS) || \
                                      INTEL_DEBUG(DEBUG_BVH_UPDATE_AS) || \
                                      INTEL_DEBUG(DEBUG_BVH_PCREL_MAP)))

extern uint64_t intel_simd;
extern uint32_t intel_simd_overridden; /**< bit per stage if overridden */
extern uint32_t intel_debug_bkp_before_draw_count;
extern uint32_t intel_debug_bkp_after_draw_count;
extern uint32_t intel_debug_bkp_before_dispatch_count;
extern uint32_t intel_debug_bkp_after_dispatch_count;
extern uint64_t intel_debug_batch_frame_start;
extern uint64_t intel_debug_batch_frame_stop;
extern uint64_t intel_shader_dump_filter;
extern uint32_t intel_threads_per_eu_min;
extern uint32_t intel_threads_per_eu_set;
extern uint64_t intel_threads_per_eu_srchash;
extern uint64_t intel_simd_srchash;
extern uint64_t intel_simd_srchash_flags;

/* Sentinel for unset *_SRCHASH debug variables */
#define INTEL_SRCHASH_EMPTY ((uint64_t)-1)

#define INTEL_SIMD(type, size)        (!!(intel_simd & (DEBUG_ ## type ## _SIMD ## size)))

/* VS, TCS, TES and GS stages are dispatched in one size */
#define DEBUG_FS_SIMD8    (1ull << 0)
#define DEBUG_FS_SIMD16   (1ull << 1)
#define DEBUG_FS_SIMD32   (1ull << 2)
#define DEBUG_FS_SIMD2X8  (1ull << 3)
#define DEBUG_FS_SIMD4X8  (1ull << 4)
#define DEBUG_FS_SIMD2X16 (1ull << 5)

#define DEBUG_CS_SIMD8    (1ull << 6)
#define DEBUG_CS_SIMD16   (1ull << 7)
#define DEBUG_CS_SIMD32   (1ull << 8)

#define DEBUG_TS_SIMD8    (1ull << 9)
#define DEBUG_TS_SIMD16   (1ull << 10)
#define DEBUG_TS_SIMD32   (1ull << 11)

#define DEBUG_MS_SIMD8    (1ull << 12)
#define DEBUG_MS_SIMD16   (1ull << 13)
#define DEBUG_MS_SIMD32   (1ull << 14)

#define DEBUG_RT_SIMD8    (1ull << 15)
#define DEBUG_RT_SIMD16   (1ull << 16)
#define DEBUG_RT_SIMD32   (1ull << 17)

#define DEBUG_FS_SIMD  (DEBUG_FS_SIMD8   | DEBUG_FS_SIMD16  | DEBUG_FS_SIMD32 |\
                        DEBUG_FS_SIMD2X8 | DEBUG_FS_SIMD4X8 | DEBUG_FS_SIMD2X16)
#define DEBUG_CS_SIMD  (DEBUG_CS_SIMD8  | DEBUG_CS_SIMD16  | DEBUG_CS_SIMD32)
#define DEBUG_TS_SIMD  (DEBUG_TS_SIMD8  | DEBUG_TS_SIMD16  | DEBUG_TS_SIMD32)
#define DEBUG_MS_SIMD  (DEBUG_MS_SIMD8  | DEBUG_MS_SIMD16  | DEBUG_MS_SIMD32)
#define DEBUG_RT_SIMD  (DEBUG_RT_SIMD8  | DEBUG_RT_SIMD16  | DEBUG_RT_SIMD32)

/**
 * Returns the modes that the given INTEL_SIMD_DEBUG flags enable for a stage
 * as a bitmask: bit 0 is SIMD8, bit 1 SIMD16 and bit 2 SIMD32, plus the
 * multipolygon modes in bits 3-5 for fragment shaders. This always fits in a
 * uint8_t.
 */
static inline uint8_t
intel_simd_stage_modes(uint64_t simd, mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_KERNEL:
      return (simd & DEBUG_CS_SIMD) >> (ffsll(DEBUG_CS_SIMD8) - 1);
   case MESA_SHADER_TASK:
      return (simd & DEBUG_TS_SIMD) >> (ffsll(DEBUG_TS_SIMD8) - 1);
   case MESA_SHADER_MESH:
      return (simd & DEBUG_MS_SIMD) >> (ffsll(DEBUG_MS_SIMD8) - 1);
   case MESA_SHADER_RAYGEN:
   case MESA_SHADER_ANY_HIT:
   case MESA_SHADER_CLOSEST_HIT:
   case MESA_SHADER_MISS:
   case MESA_SHADER_INTERSECTION:
   case MESA_SHADER_CALLABLE:
      return (simd & DEBUG_RT_SIMD) >> (ffsll(DEBUG_RT_SIMD8) - 1);
   case MESA_SHADER_FRAGMENT:
      return (simd & DEBUG_FS_SIMD) >> (ffsll(DEBUG_FS_SIMD8) - 1);
   default:
      return 0;
   }
}

/**
 * Returns the SIMD modes allowed for a shader as a bitmask, in the layout of
 * intel_simd_stage_modes(): the shader's own modes if the driver gave it a
 * per-shader override (non-zero), INTEL_SIMD_DEBUG otherwise.
 */
static inline unsigned
intel_simd_debug_allowed_modes_for_shader(mesa_shader_stage stage,
                                          uint8_t simd_override)
{
   return simd_override ? simd_override :
                          intel_simd_stage_modes(intel_simd, stage);
}

/**
 * Return true if the shader's SIMD modes are forced, by its per-shader
 * override or by INTEL_SIMD_DEBUG.
 */
static inline bool
intel_simd_debug_forced_for_shader(mesa_shader_stage stage,
                                   uint8_t simd_override)
{
   return simd_override != 0 || (intel_simd_overridden & (1 << stage));
}

/**
 * Returns the per-shader SIMD modes for a shader with the given stage and
 * source hash, in the layout of intel_simd_stage_modes(): the modes
 * INTEL_SIMD_DEBUG gives that stage if the hash matches
 * INTEL_SIMD_DEBUG_SRCHASH, 0 otherwise. A stage INTEL_SIMD_DEBUG doesn't
 * mention also gets 0, so it keeps its default modes.
 */
static inline uint8_t
intel_simd_override_for_shader(mesa_shader_stage stage, uint64_t source_hash)
{
   if (intel_simd_srchash == INTEL_SRCHASH_EMPTY ||
       intel_simd_srchash != source_hash)
      return 0;

   return intel_simd_stage_modes(intel_simd_srchash_flags, stage);
}

#define SIMD_DISK_CACHE_MASK ((1ull << 18) - 1)

#ifdef HAVE_ANDROID_PLATFORM
#define LOG_TAG "INTEL-MESA"
#include <android/log.h>
#define dbg_printf(...)	__android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#else
#define dbg_printf(...)	fprintf(stderr, __VA_ARGS__)
#endif /* HAVE_ANDROID_PLATFORM */

#define DBG(...) do {                  \
   if (INTEL_DEBUG(FILE_DEBUG_FLAG))   \
      dbg_printf(__VA_ARGS__);         \
} while(0)

extern uint64_t intel_debug_flag_for_shader_stage(mesa_shader_stage stage);

struct intel_device_info;
struct nir_shader;

extern bool intel_use_jay_for_stage(const struct intel_device_info *devinfo,
                          mesa_shader_stage stage);
extern bool intel_use_jay(const struct intel_device_info *devinfo,
                          struct nir_shader *nir);
extern void process_intel_debug_variable(void);

#ifdef __cplusplus
}
#endif

#endif /* INTEL_DEBUG_H */
