/*
 * Copyright (c) 2009-2011 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#include "glxclient.h"
#include "apple_glx_context.h"
#include "apple_xgl_api.h"
#include "glapi.h"
#include "dispatch.h"

extern struct _glapi_table * __ogl_framework_api;

void
__applegl_glViewport(GLint x, GLint y, GLsizei width, GLsizei height)
{
   struct glx_context *gc = __glXGetCurrentContext();
   Display *dpy = glXGetCurrentDisplay();

   if (gc != &dummyContext && gc->driContext)
      apple_glx_context_update(dpy, gc->driContext);

   CALL_Viewport(__ogl_framework_api, (x, y, width, height));
}
