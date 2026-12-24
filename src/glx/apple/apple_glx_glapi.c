/*
 * GLX implementation that uses Apple's OpenGL.framework
 *
 * Copyright (c) 2008-2011 Apple Inc.
 * Copyright (c) 2004 Torrey T. Lyons. All Rights Reserved.
 * Copyright (c) 2002 Greg Parker. All Rights Reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define GL_GLEXT_PROTOTYPES
#include <GL/gl.h>
#include <GL/glext.h>

#include "glxclient.h"
#include "apple_glx_context.h"
#include "apple_glapi.h"
#include "apple_glx_glapi.h"
#include "glapi.h"
#include "dispatch.h"

#define MAX_STEREO_DRAW_BUFFERS 32

static struct _glapi_table *ogl_framework_api;
static struct _glapi_table *applegl_api;

/*
 * This works with the glXMakeContextCurrent readable drawable.
 *
 * The way it works is by swapping the currentDrawable for the currentReadable
 * drawable if they are different.
 */
struct apple_xgl_saved_state
{
   bool swapped;
};

static void
SetRead(struct apple_xgl_saved_state *saved)
{
   struct glx_context *gc = __glXGetCurrentContext();

   /*
    * By default indicate that the state was not swapped, so that UnsetRead
    * functions correctly.
    */
   saved->swapped = false;

   /*
    * If the readable drawable isn't the same as the drawable then
    * the user has requested a readable drawable with glXMakeContextCurrent().
    * We emulate this behavior by switching the current drawable.
    */
   if (None != gc->currentReadable
       && gc->currentReadable != gc->currentDrawable) {
      Display *dpy = glXGetCurrentDisplay();

      saved->swapped = true;

      if (apple_glx_make_current_context(dpy, gc->driContext, gc->driContext,
                                         gc->currentReadable)) {
         /* An error occurred, so try to restore the old context state. */
         (void) apple_glx_make_current_context(dpy, gc->driContext, gc->driContext,
                                               gc->currentDrawable);
         saved->swapped = false;
      }
   }
}

static void
UnsetRead(struct apple_xgl_saved_state *saved)
{
   if (saved->swapped) {
      struct glx_context *gc = __glXGetCurrentContext();
      Display *dpy = glXGetCurrentDisplay();

      if (apple_glx_make_current_context(dpy, gc->driContext, gc->driContext,
                                         gc->currentDrawable)) {
         /*
          * An error occurred restoring the drawable.
          * It's unclear what to do about that.
          */
      }
   }
}

static void
__applegl_glReadPixels(GLint x, GLint y, GLsizei width, GLsizei height,
             GLenum format, GLenum type, void *pixels)
{
   struct apple_xgl_saved_state saved;

   SetRead(&saved);
   CALL_ReadPixels(ogl_framework_api, (x, y, width, height, format, type, pixels));

   UnsetRead(&saved);
}

static void
__applegl_glCopyPixels(GLint x, GLint y, GLsizei width, GLsizei height, GLenum type)
{
   struct apple_xgl_saved_state saved;

   SetRead(&saved);

   CALL_CopyPixels(ogl_framework_api, (x, y, width, height, type));

   UnsetRead(&saved);
}

/* This should be removed once stereo hardware bugs are fixed
 * <rdar://problem/6729006>
 */

/*
 * These are special functions for stereoscopic support
 * differences in MacOS X.
 */
static void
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
         CALL_DrawBuffers(ogl_framework_api, (2, buf));
         return;
      case GL_FRONT:
         buf[0] = GL_FRONT_LEFT;
         buf[1] = GL_FRONT_RIGHT;
         CALL_DrawBuffers(ogl_framework_api, (2, buf));
         return;
      default:
         break;
      }
   }

   CALL_DrawBuffer(ogl_framework_api, (mode));
}


static void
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

      CALL_DrawBuffers(ogl_framework_api, (outi, newbuf));
      return;
   }

   CALL_DrawBuffers(ogl_framework_api, (n, bufs));
}

static void
__applegl_glViewport(GLint x, GLint y, GLsizei width, GLsizei height)
{
   struct glx_context *gc = __glXGetCurrentContext();
   Display *dpy = glXGetCurrentDisplay();

   if (gc != &dummyContext && gc->driContext)
      apple_glx_context_update(dpy, gc->driContext);

   CALL_Viewport(ogl_framework_api, (x, y, width, height));
}

static void
create_table_once(void)
{
   size_t glapi_table_size = _mesa_glapi_get_dispatch_table_size() * sizeof(_glapi_proc);

   ogl_framework_api = apple_glapi_get_table();

   applegl_api = malloc(glapi_table_size);
   assert(applegl_api);
   memcpy(applegl_api, ogl_framework_api, glapi_table_size);

   _glapi_table_patch(applegl_api, "ReadPixels", __applegl_glReadPixels);
   _glapi_table_patch(applegl_api, "CopyPixels", __applegl_glCopyPixels);
   _glapi_table_patch(applegl_api, "DrawBuffer", __applegl_glDrawBuffer);
   _glapi_table_patch(applegl_api, "DrawBuffers", __applegl_glDrawBuffers);
   _glapi_table_patch(applegl_api, "Viewport", __applegl_glViewport);
}

void
apple_glx_glapi_set_dispatch(void)
{
   static pthread_once_t table_once = PTHREAD_ONCE_INIT;

   pthread_once(&table_once, create_table_once);
   _mesa_glapi_set_dispatch(applegl_api);
}

void
apple_glx_glapi_viewport_scissor(GLint x, GLint y, GLsizei width, GLsizei height)
{
   struct _glapi_table *oglfw = apple_glapi_get_table();

   CALL_Viewport(oglfw, (x, y, width, height));
   CALL_Scissor(oglfw, (x, y, width, height));
}
