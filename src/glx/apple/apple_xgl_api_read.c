/*
 * Copyright (c) 2008-2011 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

/*
 * This file works with the glXMakeContextCurrent readable drawable. 
 *
 * The way it works is by swapping the currentDrawable for the currentReadable
 * drawable if they are different.
 */
#include <stdbool.h>
#include "glxclient.h"
#include "apple_glx_context.h"
#include "apple_xgl_api.h"
#include "glapi.h"
#include "dispatch.h"

extern struct _glapi_table * __ogl_framework_api;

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

void
__applegl_glReadPixels(GLint x, GLint y, GLsizei width, GLsizei height,
             GLenum format, GLenum type, void *pixels)
{
   struct apple_xgl_saved_state saved;

   SetRead(&saved);
   CALL_ReadPixels(__ogl_framework_api, (x, y, width, height, format, type, pixels));

   UnsetRead(&saved);
}

void
__applegl_glCopyPixels(GLint x, GLint y, GLsizei width, GLsizei height, GLenum type)
{
   struct apple_xgl_saved_state saved;

   SetRead(&saved);

   CALL_CopyPixels(__ogl_framework_api, (x, y, width, height, type));

   UnsetRead(&saved);
}
