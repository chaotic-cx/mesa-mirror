/*
 * Copyright (c) 2026 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

/*
 * The parts of Xplugin that the AppleGL code of libGL shares.
 */

#ifndef APPLE_XPCOMMON_H
#define APPLE_XPCOMMON_H

#define XP_NO_X_HEADERS
#include <Xplugin.h>
#undef XP_NO_X_HEADERS

/* The client id that the X server knows this process by.  The first call starts Xplugin without a window server
 * connection to the foreground (XP_IN_BACKGROUND) and asks for the id.  Any thread can call it: xp_init() must not run
 * on two threads at once, so one thread runs it while the others wait.  The result is cached.  A failure is logged
 * once and the next call tries again.  The function returns 0 when Xplugin fails, and a caller must treat 0 as an
 * error.
 */
xp_client_id apple_xp_client_id(void);

/* Wrappers for xp_attach_gl_context() (which calls CGLSetSurface()) and xp_update_gl_context() (which calls
 * CGLUpdateContext()) that hold the CGL drawable workaround lock from apple_os_workarounds.h around each call.
 */
xp_error apple_xp_attach_gl_context(void *cgl_ctx, xp_surface_id sid);
xp_error apple_xp_update_gl_context(void *cgl_ctx);

#endif /* APPLE_XPCOMMON_H */
