/*
 * Copyright 2009 Nicolai Haehnle.
 * SPDX-License-Identifier: MIT
 */

#ifndef RADEON_SWIZZLE_H
#define RADEON_SWIZZLE_H

#include <stdbool.h>

#include "radeon_program.h"

bool rc_swizzle_is_native(const struct radeon_compiler *c, rc_opcode opcode,
                          struct rc_src_register reg);

#endif /* RADEON_SWIZZLE_H */
