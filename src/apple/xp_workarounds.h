/*
 * Copyright (c) 2026 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

/*
 * Workarounds for OS bugs that affect libXplugin.
 */

#ifndef APPLE_XP_WORKAROUNDS_H
#define APPLE_XP_WORKAROUNDS_H

#include "xpcommon.h"

/* Wrappers for xp_attach_gl_context() (which calls CGLSetSurface()) and xp_update_gl_context() (which calls
 * CGLUpdateContext()) that hold the CGL drawable workaround lock from apple_cgl_workarounds.h around each call.
 */
xp_error apple_xp_attach_gl_context(void *cgl_ctx, xp_surface_id sid);
xp_error apple_xp_update_gl_context(void *cgl_ctx);

#endif /* APPLE_XP_WORKAROUNDS_H */
