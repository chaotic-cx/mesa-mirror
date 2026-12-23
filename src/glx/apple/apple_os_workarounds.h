/*
 * Copyright (c) 2026 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

/*
 * Runtime toggle for OS bug workarounds.
 */

#ifndef APPLE_OS_WORKAROUNDS_H
#define APPLE_OS_WORKAROUNDS_H

#include <stdbool.h>

/* OS bug workarounds have no upper OS version bound.  Setting APPLEGL_DISABLE_OS_WORKAROUNDS in the environment
 * disables them, allowing newer OS releases to be tested without the workarounds.
 */
bool apple_os_workarounds_enabled(void);

#endif /* APPLE_OS_WORKAROUNDS_H */
