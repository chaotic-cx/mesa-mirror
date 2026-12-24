/*
 * Copyright (c) 2008 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef APPLE_GLAPI_H
#define APPLE_GLAPI_H

struct _glapi_table;

/* Return the shared OpenGL.framework dispatch table without wrappers.
 * The returned table is owned by apple_glapi for the lifetime of the process;
 * callers must not free or modify it in place.
 */
struct _glapi_table *apple_glapi_get_table(void);

#endif
