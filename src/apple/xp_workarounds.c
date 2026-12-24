/*
 * Copyright (c) 2026 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#include "apple_cgl_workarounds.h"
#include "xp_workarounds.h"

xp_error
apple_xp_attach_gl_context(void *cgl_ctx, xp_surface_id sid)
{
   xp_error error;

   apple_cgl_workarounds_drawable_lock();
   error = xp_attach_gl_context(cgl_ctx, sid);
   apple_cgl_workarounds_drawable_unlock();

   return error;
}

xp_error
apple_xp_update_gl_context(void *cgl_ctx)
{
   xp_error error;

   apple_cgl_workarounds_drawable_lock();
   error = xp_update_gl_context(cgl_ctx);
   apple_cgl_workarounds_drawable_unlock();

   return error;
}
