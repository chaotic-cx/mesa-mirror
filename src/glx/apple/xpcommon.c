/*
 * Copyright (c) 2026 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>

#include "apple_os_workarounds.h"
#include "xpcommon.h"

/* __glXInitialize() creates the display state without a lock, so several threads can reach the first call at once, and
 * xp_init() asserts when two threads run it together.  client_id_lock serializes the setup.  The cached id is atomic,
 * so a call after the setup takes no lock.
 */
static pthread_mutex_t client_id_lock = PTHREAD_MUTEX_INITIALIZER;
static atomic_uint client_id;
static bool xp_started;         /* Protected by client_id_lock. */
static bool failure_logged;     /* Protected by client_id_lock. */

static void
log_failure_once(const char *function, xp_error error)
{
   if (failure_logged)
      return;

   failure_logged = true;
   fprintf(stderr, "libGL: %s failed: %d\n", function, (int) error);
}

xp_client_id
apple_xp_client_id(void)
{
   xp_client_id id = atomic_load_explicit(&client_id, memory_order_acquire);

   if (id != 0)
      return id;

   pthread_mutex_lock(&client_id_lock);

   id = atomic_load_explicit(&client_id, memory_order_relaxed);

   if (id == 0) {
      xp_error error = XP_Success;

      /* A successful xp_init() is never repeated.  A failed one is tried again, because the window server can be
       * unavailable for a short time while a session starts.
       */
      if (!xp_started) {
         error = xp_init(XP_IN_BACKGROUND);
         if (error == XP_Success)
            xp_started = true;
         else
            log_failure_once("xp_init", error);
      }

      if (xp_started) {
         error = xp_get_client_id(&id);
         if (error != XP_Success || id == 0) {
            if (error == XP_Success)
               error = XP_BadImplementation;   /* A client never has id 0. */
            log_failure_once("xp_get_client_id", error);
            id = 0;
         } else {
            atomic_store_explicit(&client_id, id, memory_order_release);
         }
      }
   }

   pthread_mutex_unlock(&client_id_lock);

   return id;
}

xp_error
apple_xp_attach_gl_context(void *cgl_ctx, xp_surface_id sid)
{
   xp_error error;

   apple_os_workarounds_cgl_drawable_lock();
   error = xp_attach_gl_context(cgl_ctx, sid);
   apple_os_workarounds_cgl_drawable_unlock();

   return error;
}

xp_error
apple_xp_update_gl_context(void *cgl_ctx)
{
   xp_error error;

   apple_os_workarounds_cgl_drawable_lock();
   error = xp_update_gl_context(cgl_ctx);
   apple_os_workarounds_cgl_drawable_unlock();

   return error;
}
