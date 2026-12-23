/*
 * Copyright (c) 2026 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>

#include "apple_os_workarounds.h"

static bool os_workarounds_enabled;
static pthread_mutex_t cgl_drawable_lock = PTHREAD_MUTEX_INITIALIZER;

static void
os_workarounds_init(void)
{
   os_workarounds_enabled = getenv("APPLEGL_DISABLE_OS_WORKAROUNDS") == NULL;
}

bool
apple_os_workarounds_enabled(void)
{
   static pthread_once_t once = PTHREAD_ONCE_INIT;

   pthread_once(&once, os_workarounds_init);

   return os_workarounds_enabled;
}

void
apple_os_workarounds_cgl_drawable_lock(void)
{
   if (apple_os_workarounds_enabled())
      pthread_mutex_lock(&cgl_drawable_lock);
}

void
apple_os_workarounds_cgl_drawable_unlock(void)
{
   if (apple_os_workarounds_enabled())
      pthread_mutex_unlock(&cgl_drawable_lock);
}
