/*
 * Copyright (c) 2009-2011 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

/* This should be removed once stereo hardware bugs are fixed
 * <rdar://problem/6729006>
 */

#include <stdbool.h>

#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <GL/glext.h>

#include "glxclient.h"
#include "apple_glx_context.h"
#include "apple_xgl_api.h"
#include "glapi.h"
#include "dispatch.h"

extern struct _glapi_table * __ogl_framework_api;

/* 
 * These are special functions for stereoscopic support 
 * differences in MacOS X.
 */
#define MAX_STEREO_DRAW_BUFFERS 32

void
__applegl_glDrawBuffer(GLenum mode)
{
   struct glx_context * gc = __glXGetCurrentContext();

   if (gc != &dummyContext && gc->driContext &&
       apple_glx_context_uses_stereo(gc->driContext)) {
      GLenum buf[2];

      switch (mode) {
      case GL_BACK:
         buf[0] = GL_BACK_LEFT;
         buf[1] = GL_BACK_RIGHT;
         CALL_DrawBuffers(__ogl_framework_api, (2, buf));
         return;
      case GL_FRONT:
         buf[0] = GL_FRONT_LEFT;
         buf[1] = GL_FRONT_RIGHT;
         CALL_DrawBuffers(__ogl_framework_api, (2, buf));
         return;
      default:
         break;
      }
   }

   CALL_DrawBuffer(__ogl_framework_api, (mode));
}


void
__applegl_glDrawBuffers(GLsizei n, const GLenum * bufs)
{
   struct glx_context * gc = __glXGetCurrentContext();

   if (n > 0 && n <= MAX_STEREO_DRAW_BUFFERS && bufs != NULL &&
       gc != &dummyContext && gc->driContext &&
       apple_glx_context_uses_stereo(gc->driContext)) {
      GLenum newbuf[MAX_STEREO_DRAW_BUFFERS + 2];
      GLsizei i, outi = 0;
      bool have_back = false;
      bool have_front = false;

      for (i = 0; i < n; ++i) {
         if (GL_BACK == bufs[i]) {
            have_back = true;
         }
         else if (GL_FRONT == bufs[i]) {
            have_front = true;
         }
         else {
            newbuf[outi++] = bufs[i];
         }
      }

      if (have_back) {
         newbuf[outi++] = GL_BACK_LEFT;
         newbuf[outi++] = GL_BACK_RIGHT;
      }

      if (have_front) {
         newbuf[outi++] = GL_FRONT_LEFT;
         newbuf[outi++] = GL_FRONT_RIGHT;
      }

      CALL_DrawBuffers(__ogl_framework_api, (outi, newbuf));
      return;
   }

   CALL_DrawBuffers(__ogl_framework_api, (n, bufs));
}
