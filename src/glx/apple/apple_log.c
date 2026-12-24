/*
 * Copyright (c) 2012 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#include "apple_log.h"

#if defined(MAC_OS_X_VERSION_10_12) && MAC_OS_X_VERSION_MIN_REQUIRED >= MAC_OS_X_VERSION_10_12

#include <pthread.h>

static os_log_t apple_oslog;

static void
apple_log_init_once(void)
{
   apple_oslog = os_log_create("org.freedesktop.mesa.Apple", "default");
}

os_log_t
apple_log_get(void)
{
   static pthread_once_t once = PTHREAD_ONCE_INIT;

   pthread_once(&once, apple_log_init_once);
   return apple_oslog;
}

#endif
