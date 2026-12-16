/*
 * Copyright (C) 2019-2020 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef __BI_QUIRKS_H
#define __BI_QUIRKS_H

#include "panfrost/model/pan_model.h"

/* Model-specific quirks requiring compiler workarounds/etc. Quirks
 * may be errata requiring a workaround, or features. We're trying to be
 * quirk-positive here; quirky is the best! */

/* Whether this GPU lacks support for fp32 transcendentals, requiring backend
 * lowering to low-precision lookup tables and polynomial approximation */

#define BIFROST_NO_FP32_TRANSCENDENTALS (1 << 0)

/* Derivative support level, a two-bit field ordered from best to worst.
 * This order follows from these being quirks: 0 (CLPER_FULL) is the lowest
 * quirk level and 3 (NONE) the highest, i.e. the worst case.
 *   CLPER_FULL:    full CLPER (v7.2+)
 *   CLPER_LIMITED: CLPER_OLD only, no inactive_result/subgroup/lane_op
 *   DELTA:         no CLPER, derivatives via DELTA/DAVG (G71)
 *   NONE:          no derivatives (v6 precompiled, model unknown)
 */

#define BIFROST_DERIV_MASK          (3 << 1)
#define BIFROST_DERIV_CLPER_FULL    (0 << 1)
#define BIFROST_DERIV_CLPER_LIMITED (1 << 1)
#define BIFROST_DERIV_DELTA         (2 << 1)
#define BIFROST_DERIV_NONE          (3 << 1)

static inline unsigned
bifrost_get_quirks(unsigned arch, const struct pan_model *model)
{
   /* If we don't know the model, be conservative and use arch_minor = 0.
    *
    * All Bifrost quirks are really just features added in subarchitecture
    * versions.
    */
   unsigned arch_minor = 0;
   if (model)
      arch_minor = PAN_PROD_ID_ARCH_MINOR(model->gpu_prod_id);

   /* Applies to archs before 6.2 */
   unsigned quirks = 0;
   if (arch < 7 && arch_minor < 2)
      quirks |= BIFROST_NO_FP32_TRANSCENDENTALS;

   if (arch == 6 && !model)
      quirks |= BIFROST_DERIV_NONE;
   else if (arch == 6 && arch_minor == 0)
      quirks |= BIFROST_DERIV_DELTA;
   else if (arch < 7 || (arch == 7 && arch_minor < 2))
      quirks |= BIFROST_DERIV_CLPER_LIMITED;
   else
      quirks |= BIFROST_DERIV_CLPER_FULL;

   return quirks;
}

#endif
