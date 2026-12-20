/*
 Copyright (c) 2008, 2009 Apple Inc.
 
 Permission is hereby granted, free of charge, to any person
 obtaining a copy of this software and associated documentation files
 (the "Software"), to deal in the Software without restriction,
 including without limitation the rights to use, copy, modify, merge,
 publish, distribute, sublicense, and/or sell copies of the Software,
 and to permit persons to whom the Software is furnished to do so,
 subject to the following conditions:
 
 The above copyright notice and this permission notice shall be
 included in all copies or substantial portions of the Software.
 
 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 NONINFRINGEMENT.  IN NO EVENT SHALL THE ABOVE LISTED COPYRIGHT
 HOLDER(S) BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
 WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 DEALINGS IN THE SOFTWARE.
 
 Except as contained in this notice, the name(s) of the above
 copyright holders shall not be used in advertising or otherwise to
 promote the sale, use or other dealings in this Software without
 prior written authorization.
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <stdarg.h>
#include <dlfcn.h>
#include <pthread.h>
#include <inttypes.h>
#include "appledri.h"
#include "apple_glx.h"
#include "apple_glx_context.h"
#include "apple_glx_surface_mask.h"
#include "apple_cgl.h"

static bool initialized = false;
static int dri_event_base = 0;

int
apple_get_dri_event_base(void)
{
   if (!initialized) {
      fprintf(stderr,
              "error: dri_event_base called before apple_init_glx!\n");
      abort();
   }
   return dri_event_base;
}

/* Xlib invokes this callback with the display lock held.  Do no window-server work here.  Mark the surface or the
 * contexts instead.  A GL thread applies the update later, in swap buffers or glViewport.
 */
static void
surface_notify_handler(Display * dpy, unsigned int uid, int kind)
{

   switch (kind) {
   case AppleDRISurfaceNotifyDestroyed:
      apple_glx_log_debug("%s: surface destroyed %u", __func__, uid);
      apple_glx_surface_mask_forget(uid);
      apple_glx_surface_destroy(uid);
      break;

   case AppleDRISurfaceNotifyChanged:{
         int updated;

         updated = apple_glx_context_surface_changed(uid);

         apple_glx_log_debug("surface notify updated %d", updated);
      }
      break;

   default:
      fprintf(stderr, "unhandled kind of event: %d in %s\n", kind, __func__);
   }
}

static bool os_workarounds_enabled;

static void
os_workarounds_init(void)
{
   os_workarounds_enabled = getenv("APPLEGL_DISABLE_OS_WORKAROUNDS") == NULL;
}

/* The workarounds for OS bugs have no upper OS version bound.  Setting APPLEGL_DISABLE_OS_WORKAROUNDS in the
 * environment turns them off.  This lets us test and validate newer OS versions without the workarounds.
 */
bool
apple_glx_os_workarounds_enabled(void)
{
   static pthread_once_t once = PTHREAD_ONCE_INIT;

   pthread_once(&once, os_workarounds_init);

   return os_workarounds_enabled;
}

static Bool
surface_shape_handler(Display * dpy, unsigned int uid, unsigned int width, unsigned int height, int nboxes,
                      const short *boxes)
{
   return apple_glx_surface_mask_set_shape(uid, width, height, nboxes, boxes) ? True : False;
}

xp_client_id
apple_glx_get_client_id(void)
{
   static xp_client_id id;

   if (0 == id) {
      if ((XP_Success != xp_init(XP_IN_BACKGROUND)) ||
          (Success != xp_get_client_id(&id))) {
         return 0;
      }
   }

   return id;
}

/* Return true if an error occurred. */
bool
apple_init_glx(Display * dpy)
{
   int eventBase, errorBase;
   int major, minor, patch;

   if (!XAppleDRIQueryExtension(dpy, &eventBase, &errorBase))
      return true;

   if (!XAppleDRIQueryVersion(dpy, &major, &minor, &patch))
      return true;

   if (!initialized) {
      apple_glx_log_init();

      apple_glx_log_info("Initializing libGL.");

      apple_cgl_init();
      (void) apple_glx_get_client_id();

      XAppleDRISetSurfaceNotifyHandler(surface_notify_handler);
      XAppleDRISetSurfaceShapeHandler(surface_shape_handler);

      /* This should really be per display. */
      dri_event_base = eventBase;
      initialized = true;
   }

   /* The server sends the visible region of each surface from AppleDRI 1.1 on. */
   if ((major > 1 || (major == 1 && minor >= 1)) &&
       apple_glx_os_workarounds_enabled() && apple_glx_surface_mask_enable())
      XAppleDRISelectSurfaceShape(dpy, True);

   return false;
}

void
apple_glx_swap_buffers(Display * dpy, void *ptr)
{
   struct apple_glx_context *ac = ptr;

   XAppleDRIResendSurfaceShape(dpy);

   apple_glx_context_apply_update(ac);

   apple_cgl.flush_drawable(ac->context_obj);
}

void
apple_glx_waitx(Display * dpy, void *ptr)
{
   struct apple_private_context *ac = ptr;

   (void) ac;

   glFlush();
   glFinish();
   XSync(dpy, False);
}
