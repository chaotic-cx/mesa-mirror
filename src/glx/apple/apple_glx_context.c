/*
 * Copyright (c) 2008, 2009 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <assert.h>
#include <pthread.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

// Get the newer glext.h first
#include <GL/gl.h>
#include <GL/glext.h>

#include <OpenGL/CGLTypes.h>
#include <OpenGL/CGLCurrent.h>
#include <OpenGL/OpenGL.h>

#include "glxclient.h"

#include "apple_glx.h"
#include "apple_glx_context.h"
#include "appledri.h"
#include "apple_visual.h"
#include "apple_cgl.h"
#include "apple_glx_drawable.h"
#include "xpcommon.h"

#include "util/u_debug.h"

/*
 * context_lock guards context_list as well as set_drawable() updates to ac->drawable and the cached surface uid fields.
 * surface_notify_handler acquires this lock while holding the display lock, so it must be a leaf lock (never acquire
 * the display lock, drawables_lock, or a drawable lock while holding context_lock).
 */
static pthread_mutex_t context_lock = PTHREAD_MUTEX_INITIALIZER;

static struct apple_glx_context *context_list = NULL;

static void
lock_context_list(void)
{
   int err;

   err = pthread_mutex_lock(&context_lock);

   if (err) {
      fprintf(stderr, "pthread_mutex_lock failure in %s: %d\n",
              __func__, err);
      abort();
   }
}

static void
unlock_context_list(void)
{
   int err;

   err = pthread_mutex_unlock(&context_lock);

   if (err) {
      fprintf(stderr, "pthread_mutex_unlock failure in %s: %d\n",
              __func__, err);
      abort();
   }
}

/* Update ac->drawable and the cached surface uid read by the notify handler.  A surface's uid never changes after
 * creation.  The caller attaches the context after this call, so the attach reads any change that the handler could
 * not match before the uid was cached, and clearing need_update loses no change.
 */
static void
set_drawable(struct apple_glx_context *ac, struct apple_glx_drawable *d)
{
   lock_context_list();

   ac->drawable = d;
   ac->has_surface_uid = d && APPLE_GLX_DRAWABLE_SURFACE == d->type;
   ac->surface_uid = ac->has_surface_uid ? d->types.surface.uid : 0;
   atomic_store_explicit(&ac->need_update, false, memory_order_relaxed);

   unlock_context_list();
}

/* Detach ac->drawable before dropping its reference so the notify handler cannot see a stale surface uid during
 * destruction.
 */
static void
clear_drawable(struct apple_glx_context *ac)
{
   struct apple_glx_drawable *d = ac->drawable;

   if (d) {
      set_drawable(ac, NULL);
      d->destroy(d);
   }
}

static bool
is_context_valid(struct apple_glx_context *ac)
{
   struct apple_glx_context *i;

   lock_context_list();

   for (i = context_list; i; i = i->next) {
      if (ac == i) {
         unlock_context_list();
         return true;
      }
   }

   unlock_context_list();

   return false;
}

/* This creates an apple_private_context struct.  
 *
 * It's typically called to save the struct in a GLXContext.
 *
 * This is also where the CGLContextObj is created, and the CGLPixelFormatObj.
 */
bool
apple_glx_create_context(void **ptr, Display * dpy, int screen,
                         const void *mode, void *sharedContext,
                         int major_version, int minor_version,
                         int profile_mask, int flags,
                         int *errorptr, bool * x11errorptr)
{
   struct apple_glx_context *ac;
   struct apple_glx_context *sharedac = sharedContext;
   CGLError error;

   /* CGL has no equivalent for GLX_CONTEXT_FLAGS_ARB, so the caller-visible
    * flags are informational only: GLX_CONTEXT_DEBUG_BIT_ARB and
    * GLX_CONTEXT_ROBUST_ACCESS_BIT_ARB have no CGL analog, and
    * GLX_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB is implied by asking for the
    * core profile.  Keep the parameter so we can validate / record it as
    * requested behavior evolves.
    */
   (void) flags;

   *ptr = NULL;

   ac = malloc(sizeof *ac);

   if (NULL == ac) {
      *errorptr = BadAlloc;
      *x11errorptr = true;
      return true;
   }

   if (sharedac && !is_context_valid(sharedac)) {
      *errorptr = GLXBadContext;
      *x11errorptr = false;
      free(ac);
      return true;
   }

   ac->context_obj = NULL;
   ac->pixel_format_obj = NULL;
   ac->drawable = NULL;
   ac->has_surface_uid = false;
   ac->surface_uid = 0;
   ac->screen = screen;
   ac->double_buffered = false;
   ac->uses_stereo = false;
   ac->need_update = false;
   ac->is_current = false;
   ac->made_current = false;
   ac->last_surface_window = None;
   ac->profile_mask = profile_mask;

   error = apple_visual_create_pfobj(&ac->pixel_format_obj, mode,
                                     major_version, minor_version, profile_mask,
                                     &ac->double_buffered, &ac->uses_stereo,
                                     /*offscreen */ false);

   if (error) {
      free(ac);

      *errorptr = GLXBadFBConfig;
      *x11errorptr = false;

      DebugMessageF("apple_visual_create_pfobj error: %s\n",
                    apple_cgl.error_string(error));

      return true;
   }

   error = apple_cgl.create_context(ac->pixel_format_obj,
                                    sharedac ? sharedac->context_obj : NULL,
                                    &ac->context_obj);


   if (error) {
      (void) apple_cgl.destroy_pixel_format(ac->pixel_format_obj);

      free(ac);

      if (kCGLBadMatch == error) {
         *errorptr = BadMatch;
         *x11errorptr = true;
      }
      else {
         *errorptr = GLXBadContext;
         *x11errorptr = false;
      }

      DebugMessageF("error: %s\n", apple_cgl.error_string(error));

      return true;
   }

   /* The context creation succeeded, so we can link in the new context. */
   lock_context_list();

   if (context_list)
      context_list->previous = ac;

   ac->previous = NULL;
   ac->next = context_list;
   context_list = ac;

   *ptr = ac;

   apple_glx_log_debug("%s: ac %p ac->context_obj %p",
                       __func__, (void *) ac, (void *) ac->context_obj);

   unlock_context_list();

   return false;
}

/* Bind drawable d to context ac, taking ownership of the caller's reference. */
static void
context_bind_drawable(struct apple_glx_context *ac, struct apple_glx_drawable *d)
{
   set_drawable(ac, d);
   apple_glx_surface_increment_context_use(d);
}

/* Unbind ac's current drawable and release the context's reference to it. */
static void
context_unbind_drawable(struct apple_glx_context *ac)
{
   struct apple_glx_drawable *d = ac->drawable;

   if (!d)
      return;

   apple_glx_surface_decrement_context_use(d);
   clear_drawable(ac);
}

/* Like context_unbind_drawable(), but also hide a window surface once no
 * contexts remain bound to it so its last frame does not obscure X11 drawing.
 */
static void
context_unbind_drawable_and_hide(struct apple_glx_context *ac)
{
   struct apple_glx_drawable *d = ac->drawable;

   if (!d)
      return;

   apple_glx_surface_decrement_context_use_and_hide(d);
   clear_drawable(ac);
}

/*
 * Clean up after a failed bind since no subsequent unbind will run.
 * When apple_glx_context_update() fails to recreate a surface, it passes
 * oldac == ac and expects the context to remain current.
 */
static void
context_drop_failed_bind(struct apple_glx_context *ac, struct apple_glx_context *oldac)
{
   if (oldac != ac) {
      apple_cgl.set_current_context(NULL);
      ac->is_current = false;
   }

   context_unbind_drawable_and_hide(ac);
}

void
apple_glx_destroy_context(void **ptr, Display * dpy)
{
   struct apple_glx_context *ac = *ptr;

   if (NULL == ac)
      return;

   apple_glx_log_debug("%s: ac %p ac->context_obj %p",
                        __func__, (void *) ac, (void *) ac->context_obj);

   if (apple_cgl.get_current_context() == ac->context_obj) {
      apple_glx_log_error("%s: context ac->context_obj %p is still current at time of destruction!",
                          __func__, (void *) ac->context_obj);
      if (apple_cgl.set_current_context(NULL)) {
         abort();
      }
   }

   /* Remove ac from the context_list as soon as possible. */
   lock_context_list();

   if (ac->previous) {
      ac->previous->next = ac->next;
   }
   else {
      context_list = ac->next;
   }

   if (ac->next) {
      ac->next->previous = ac->previous;
   }

   unlock_context_list();


   if (apple_cgl.clear_drawable(ac->context_obj)) {
      fprintf(stderr, "error: while clearing drawable!\n");
      abort();
   }

   /*
    * This potentially causes surface_notify_handler to be called in
    * apple_glx.c... 
    * We can NOT have a lock held at this point.  It would result in 
    * an abort due to an attempted deadlock.  This is why we earlier
    * removed the ac pointer from the double-linked list.
    */
   context_unbind_drawable(ac);

   if (apple_cgl.destroy_pixel_format(ac->pixel_format_obj)) {
      fprintf(stderr, "error: destroying pixel format in %s\n", __func__);
      abort();
   }

   if (apple_cgl.destroy_context(ac->context_obj)) {
      fprintf(stderr, "error: destroying context_obj in %s\n", __func__);
      abort();
   }

   free(ac);

   *ptr = NULL;

   apple_glx_surface_reap_destroyed();
   apple_glx_garbage_collect_drawables(dpy);
}


/* Return true if an error occurred. */
static bool
make_current_context(Display * dpy, void *oldptr, void *ptr,
                     GLXDrawable drawable)
{
   struct apple_glx_context *oldac = oldptr;
   struct apple_glx_context *ac = ptr;
   struct apple_glx_drawable *newagd = NULL;
   CGLError cglerr;
   bool same_drawable = false;

   if (dpy != NULL)
      XAppleDRIResendSurfaceShape(dpy);

   apple_glx_surface_reap_destroyed();

#if 0
   apple_glx_log_debug("%s: oldac %p ac %p drawable 0x%lx",
                        __func__, (void *) oldac, (void *) ac, drawable);

   apple_glx_log_debug("%s: oldac->context_obj %p ac->context_obj %p",
                        __func__,
                        (void *) (oldac ? oldac->context_obj : NULL),
                        (void *) (ac ? ac->context_obj : NULL));
#endif

   /* Switching to another context.  For a non-None drawable, apple_glx_make_current_context() already took the
    * drawable of the old context and hides it after the bind.  Releases (ac == NULL) are handled below.
    */
   if (oldac && ac && oldac != ac) {
      oldac->is_current = false;

      if (None == drawable)
         context_unbind_drawable_and_hide(oldac);

      /* Invalidate this to prevent surface recreation. */
      oldac->last_surface_window = None;
   }

   /* This a common path for GLUT and other apps, so special case it. */
   if (ac && ac->drawable && ac->drawable->drawable == drawable
       && !(APPLE_GLX_DRAWABLE_SURFACE == ac->drawable->type
            && atomic_load_explicit(&ac->drawable->types.surface.pending_destroy, memory_order_acquire))) {
      same_drawable = true;

      if (ac->is_current)
         return false;
   }

   if (NULL == ac) {
      /*Clear the current context for this thread. */
      apple_cgl.set_current_context(NULL);

      if (oldac) {
         oldac->is_current = false;

         /* Detach the CGL context from the surface before releasing and hiding it. */
         if (apple_cgl.clear_drawable(oldac->context_obj))
            apple_glx_log_error("%s: error while clearing the drawable of the released context", __func__);

         context_unbind_drawable_and_hide(oldac);

         /* Invalidate this to prevent surface recreation. */
         oldac->last_surface_window = None;
      }

      return false;
   }

   if (None == drawable) {
      bool error = false;

      /* Clear the current drawable for this context_obj. */

      if (apple_cgl.set_current_context(ac->context_obj))
         error = true;

      if (apple_cgl.clear_drawable(ac->context_obj))
         error = true;

      context_unbind_drawable_and_hide(ac);

      /* Invalidate this to prevent surface recreation. */
      ac->last_surface_window = None;

      if (error) {
         apple_glx_log_error("%s: drawable is None, error is: %d",
                              __func__, error);

         context_drop_failed_bind(ac, oldac);
      } else {
         apple_glx_log_debug("%s: drawable is None", __func__);

         ac->is_current = true;
      }

      return error;
   }

   /* This is an optimisation to avoid searching for the current drawable. */
   if (same_drawable) {
      newagd = ac->drawable;
   }
   else {
      /* Find the drawable if possible, and retain a reference to it. */
      newagd =
         apple_glx_drawable_find(drawable, APPLE_GLX_DRAWABLE_REFERENCE);

      /* Do not bind to a surface the server has already destroyed; create a new one instead. */
      if (newagd && APPLE_GLX_DRAWABLE_SURFACE == newagd->type
          && atomic_load_explicit(&newagd->types.surface.pending_destroy, memory_order_acquire)) {
         newagd->destroy(newagd);
         newagd = NULL;
      }
   }

   /*
    * Try to destroy the old drawable, so long as the new one
    * isn't the old. 
    */
   if (ac->drawable && !same_drawable) {
      /* A call with oldac == ac swaps the read drawable for a moment.  Keep the surface visible then. */
      if (oldac == ac)
         context_unbind_drawable(ac);
      else
         context_unbind_drawable_and_hide(ac);
   }

   if (NULL == newagd) {
      if (apple_glx_surface_create(dpy, ac->screen, drawable, &newagd)) {
         context_drop_failed_bind(ac, oldac);
         return true;
      }

      /* apple_glx_surface_create() takes two references: one for the context and one for the surface itself. */

      /*
       * The surface keeps its own reference, so it survives when the context moves to another window.  This may leave
       * surfaces that nothing uses, say when an application draws with X after OpenGL rendering.  This matches the
       * behavior of the old libGL.
       *
       * Someday the X11 and OpenGL rendering must be unified at some
       * layer.  I suspect we can do that via shared memory and
       * multiple threads in the X server (1 for each context created
       * by a client).  This would also allow users to render from
       * multiple clients to the same OpenGL surface.  In fact it could
       * all be OpenGL.
       */

      /* Save the new drawable with the context structure. */
      context_bind_drawable(ac, newagd);
   }
   else {
      /* We are reusing an existing drawable structure. */

      if (same_drawable) {
         assert(ac->drawable == newagd);
         /* The drawable_find above retained a reference for us. */
      }
      else {
         context_bind_drawable(ac, newagd);
      }
   }

   /* 
    * Avoid this costly path if this is the same drawable and the
    * context is already current. 
    */

   if (same_drawable && ac->is_current) {
      apple_glx_log_debug("same_drawable and ac->is_current");
      return false;
   }

   cglerr = apple_cgl.set_current_context(ac->context_obj);

   if (kCGLNoError != cglerr) {
      fprintf(stderr, "set current error: %s\n",
              apple_cgl.error_string(cglerr));

      context_drop_failed_bind(ac, oldac);
      return true;
   }

   ac->is_current = true;

   assert(NULL != ac->context_obj);
   assert(NULL != ac->drawable);

   /* This will be set if the pending_destroy code indicates it should be: */
   ac->last_surface_window = None;

   switch (ac->drawable->type) {
   case APPLE_GLX_DRAWABLE_PBUFFER:
   case APPLE_GLX_DRAWABLE_SURFACE:
   case APPLE_GLX_DRAWABLE_PIXMAP:
      if (ac->drawable->callbacks.make_current) {
         if (ac->drawable->callbacks.make_current(ac, ac->drawable)) {
            context_drop_failed_bind(ac, oldac);
            return true;
         }
      }
      break;

   default:
      fprintf(stderr, "internal error: invalid drawable type: %d\n",
              ac->drawable->type);
      abort();
   }

   return false;
}

/* Return true if an error occurred. */
bool
apple_glx_make_current_context(Display * dpy, void *oldptr, void *ptr,
                               GLXDrawable drawable)
{
   struct apple_glx_context *oldac = oldptr;
   struct apple_glx_drawable *old_d = NULL;
   bool error;

   /* The old context leaves its window for another context.  Keep its
    * drawable until the new context has bound its own, so that the surface
    * stays visible when the new context takes over the same window.
    */
   if (oldac && ptr && oldac != ptr && None != drawable && oldac->drawable) {
      old_d = oldac->drawable;
      set_drawable(oldac, NULL);
      apple_glx_surface_decrement_context_use(old_d);
   }

   error = make_current_context(dpy, oldptr, ptr, drawable);

   if (old_d) {
      apple_glx_surface_hide_if_unused(old_d);
      old_d->destroy(old_d);
   }

   return error;
}

bool
apple_glx_is_current_drawable(Display * dpy, void *ptr, GLXDrawable drawable)
{
   struct apple_glx_context *ac = ptr;

   if (ac->drawable && ac->drawable->drawable == drawable) {
      return true;
   }
   else if (NULL == ac->drawable && None != ac->last_surface_window) {
      apple_glx_context_update(dpy, ac);

      return (ac->drawable && ac->drawable->drawable == drawable);
   }

   return false;
}

bool
apple_glx_copy_context(void *currentptr, void *srcptr, void *destptr,
                       unsigned long mask, int *errorptr, bool * x11errorptr)
{
   struct apple_glx_context *src, *dest;
   CGLError err;

   src = srcptr;
   dest = destptr;

   if (src->screen != dest->screen) {
      *errorptr = BadMatch;
      *x11errorptr = true;
      return true;
   }

   if (dest == currentptr || dest->is_current) {
      *errorptr = BadAccess;
      *x11errorptr = true;
      return true;
   }

   /* 
    * If srcptr is the current context then we should do an implicit glFlush.
    */
   if (currentptr == srcptr)
      glFlush();

   err = apple_cgl.copy_context(src->context_obj, dest->context_obj,
                                (GLbitfield) mask);

   if (kCGLNoError != err) {
      *errorptr = GLXBadContext;
      *x11errorptr = false;
      return true;
   }

   return false;
}

/*
 * Called by the notify handler with the display lock held, so this only marks affected contexts for a deferred update.
 * Returns the number of contexts marked, for debugging/introspection.
 */
int
apple_glx_context_surface_changed(unsigned int uid)
{
   struct apple_glx_context *ac;
   int updated = 0;

   lock_context_list();

   for (ac = context_list; ac; ac = ac->next) {
      if (ac->has_surface_uid && ac->surface_uid == uid) {
         atomic_store_explicit(&ac->need_update, true, memory_order_relaxed);
         ++updated;
      }
   }

   unlock_context_list();

   return updated;
}

/* Reap any surfaces destroyed by the server, then apply any surface update deferred by the notify handler.  Must be
 * called on the thread using the context.
 */
void
apple_glx_context_apply_update(void *ptr)
{
   struct apple_glx_context *ac = ptr;

   apple_glx_surface_reap_destroyed();

   /* Clear the flag before updating so a notification arriving mid-update sets it again. */
   if (!atomic_exchange_explicit(&ac->need_update, false, memory_order_relaxed))
      return;

   /* The server already destroyed the surface, so there is nothing left to update. */
   if (ac->drawable && APPLE_GLX_DRAWABLE_SURFACE == ac->drawable->type
       && atomic_load_explicit(&ac->drawable->types.surface.pending_destroy, memory_order_acquire))
      return;

   /* Workarounds for macOS 26 bugs: SkyLight moves the surface to the window bottom after an update
    * (https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16523) and ignores the shape of the surface
    * (https://github.com/XQuartz/XQuartz/issues/505).
    */
   if (ac->drawable && APPLE_GLX_DRAWABLE_SURFACE == ac->drawable->type)
      apple_glx_surface_update_context(&ac->drawable->types.surface, ac->context_obj);
   else
      apple_xp_update_gl_context(ac->context_obj);

   apple_glx_log_debug("%s: updating context %p", __func__, ptr);
}

void
apple_glx_context_update(Display * dpy, void *ptr)
{
   struct apple_glx_context *ac = ptr;

   if (dpy != NULL)
      XAppleDRIResendSurfaceShape(dpy);

   if (NULL == ac->drawable && None != ac->last_surface_window) {
      bool failed;

      /* Attempt to recreate the surface for a destroyed drawable. */
      failed =
         apple_glx_make_current_context(dpy, ac, ac, ac->last_surface_window);

      if (failed)
         apple_glx_log_error("%s: surface recreation failed", __func__);
      else
         apple_glx_log_debug("%s: surface recreation succeeded", __func__);
   }

   apple_glx_context_apply_update(ac);

   if (ac->drawable && APPLE_GLX_DRAWABLE_SURFACE == ac->drawable->type
       && atomic_load_explicit(&ac->drawable->types.surface.pending_destroy, memory_order_acquire)) {
      apple_glx_log_debug("%s: clearing drawable %p", __func__, ptr);
      apple_cgl.clear_drawable(ac->context_obj);

      if (ac->drawable) {
         struct apple_glx_drawable *d = ac->drawable;

         apple_glx_log_debug("%s: attempting to destroy drawable %p (ac->drawable->drawable is 0x%lx)",
                             __func__, ptr, d->drawable);

         ac->last_surface_window = d->drawable;

         /* 
          * This will destroy the surface drawable if there are 
          * no references to it.  
          * It also subtracts 1 from the reference_count.
          * If there are references to it, then it's probably made
          * current in another context.
          */
         context_unbind_drawable(ac);
      }
   }
}

bool
apple_glx_context_uses_stereo(void *ptr)
{
   struct apple_glx_context *ac = ptr;

   return ac->uses_stereo;
}

bool
apple_glx_context_set_swap_interval(void *ptr, int interval)
{
   struct apple_glx_context *ac = ptr;
   GLint value = interval;
   CGLError error;

   if (!ac)
      return false;

   error = apple_cgl.set_parameter(ac->context_obj, kCGLCPSwapInterval, &value);
   if (kCGLNoError != error) {
      apple_glx_log_error("%s: CGLSetParameter failed: %s", __func__,
                          apple_cgl.error_string(error));
      return false;
   }

   return true;
}

bool
apple_glx_context_get_swap_interval(void *ptr, int *interval)
{
   struct apple_glx_context *ac = ptr;
   GLint value = 0;
   CGLError error;

   if (!ac)
      return false;

   error = apple_cgl.get_parameter(ac->context_obj, kCGLCPSwapInterval, &value);
   if (kCGLNoError != error) {
      apple_glx_log_error("%s: CGLGetParameter failed: %s", __func__,
                          apple_cgl.error_string(error));
      return false;
   }

   *interval = value;

   return true;
}
