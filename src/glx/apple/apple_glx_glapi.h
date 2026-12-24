/*
 * Copyright (c) 2008 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef APPLE_GLX_GLAPI_H
#define APPLE_GLX_GLAPI_H

#include <GL/gl.h>

/* Install the OpenGL.framework dispatch table with GLX wrappers. */
void apple_glx_glapi_set_dispatch(void);

/* Set the current OpenGL.framework context's viewport and scissor box. */
void apple_glx_glapi_viewport_scissor(GLint x, GLint y, GLsizei width, GLsizei height);

#endif
