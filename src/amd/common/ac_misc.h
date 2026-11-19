/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef AC_MISC_H
#define AC_MISC_H

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ac_binning_settings {
   unsigned context_states_per_bin;    /* allowed range: [1, 6] */
   unsigned persistent_states_per_bin; /* allowed range: [1, 32] */
   /* allowed range:
    *    gfx9-10: [0, 255] (0 = unlimited)
    *    gfx11: [1, 255] (255 = unlimited)
    */
   unsigned fpovs_per_batch;
};

/**
 * Description of the various HiZ workarounds for GFX12.
 *
 * - disabled: None of the HiZ/HiS workarounds are enabled. This is very risky and should only be
 *   used when we guarantee no issues. Performance is optimal.
 *
 * - partial: Emit BOTTOM_OF_PIPE_TS events after every draw to mitigate the issue. This is
 *   potentially risky because it doesn't mitigate the issue completely but it helps in most cases.
 *   Performance should be mostly optimal.
 *
 * - full: Disable HiZ/HiS at draw time when required to prevent the issue to happen. This solution
 *   should be completely safe but it might decrease performance in some cases.
 *
 * - full_rez: Disable HiZ/HiS like full and force the fragment Z-order to early-Z-then-ReZ to recover
 *   some of the early-Z rejection lost by disabling HiZ.
 */
enum ac_gfx12_hiz_wa {
   AC_GFX12_HIZ_WA_DISABLED,
   AC_GFX12_HIZ_WA_PARTIAL,
   AC_GFX12_HIZ_WA_FULL,
   AC_GFX12_HIZ_WA_FULL_REZ,
};

static inline enum ac_gfx12_hiz_wa
ac_parse_gfx12_hiz_wa(const char *option_name, const char *value, bool allow_full_rez)
{
   if (!value[0] || !strcmp(value, "full"))
      return AC_GFX12_HIZ_WA_FULL;

   if (!strcmp(value, "disabled"))
      return AC_GFX12_HIZ_WA_DISABLED;

   if (!strcmp(value, "partial"))
      return AC_GFX12_HIZ_WA_PARTIAL;

   if (allow_full_rez && !strcmp(value, "full_rez"))
      return AC_GFX12_HIZ_WA_FULL_REZ;

   fprintf(stderr, "Invalid value found for %s. Accepted values are: disabled, partial%s.\n",
           option_name, allow_full_rez ? ", full or full_rez" : " or full");

   return AC_GFX12_HIZ_WA_FULL;
}

#ifdef __cplusplus
}
#endif

#endif
