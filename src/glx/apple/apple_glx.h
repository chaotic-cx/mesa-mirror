/*
 * Copyright (c) 2008 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef APPLE_GLX_H
#define APPLE_GLX_H

#include <stdbool.h>
#include <GL/gl.h>
#include <X11/Xlib.h>

#include "apple_glx_log.h"
#include "xpcommon.h"

bool apple_glx_os_workarounds_enabled(void);
bool apple_init_glx(Display * dpy);
void apple_glx_swap_buffers(Display * dpy, void *ptr);
void apple_glx_waitx(Display * dpy, void *ptr);
int apple_get_dri_event_base(void);

void apple_mesa_glapi_set_dispatch(void);
void apple_glapi_oglfw_viewport_scissor(GLint x, GLint y, GLsizei width, GLsizei height);

#endif
