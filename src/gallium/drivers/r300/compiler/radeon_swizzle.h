/*
 * Copyright 2009 Nicolai Haehnle.
 * SPDX-License-Identifier: MIT
 */

#ifndef RADEON_SWIZZLE_H
#define RADEON_SWIZZLE_H

#include "radeon_program.h"

/**
 * Describe the swizzling capability of target hardware.
 */
struct rc_swizzle_caps {
   /**
    * Check whether the given swizzle, absolute and negate combination
    * can be implemented natively by the hardware for this opcode.
    *
    * \return 1 if the swizzle is native for the given opcode
    */
   int (*IsNative)(rc_opcode opcode, struct rc_src_register reg);
};

extern const struct rc_swizzle_caps r300_vertprog_swizzle_caps;

#endif /* RADEON_SWIZZLE_H */
