/*
 * Copyright (c) 2012 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#include "apple_glx_log.h"

#if defined(MAC_OS_X_VERSION_10_12) && MAC_OS_X_VERSION_MIN_REQUIRED >= MAC_OS_X_VERSION_10_12

os_log_t apple_glx_oslog;

void apple_glx_log_init(void) {
    apple_glx_oslog = os_log_create("org.freedesktop.mesa.AppleGLX", "default");
}

#else

void apple_glx_log_init(void) {
}

#endif
