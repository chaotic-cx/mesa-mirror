/*
 * Copyright (c) 2009 Apple Inc.
 * SPDX-License-Identifier: MIT
 */
#include <assert.h>
#include <CoreGraphics/CGGeometry.h>
#include <CoreGraphics/CGError.h>
#include "glxclient.h"
#include "apple_glx_glapi.h"
#include "apple_glx.h"
#include "appledri.h"
#include "apple_glx_drawable.h"
#include "apple_glx_surface_mask.h"
#include "apple_cgl.h"
#include "apple_os_workarounds.h"
#include "xpcommon.h"

static bool surface_make_current(struct apple_glx_context *ac,
                                 struct apple_glx_drawable *d);

static void surface_destroy(Display * dpy, struct apple_glx_drawable *d);


static struct apple_glx_drawable_callbacks callbacks = {
   .type = APPLE_GLX_DRAWABLE_SURFACE,
   .make_current = surface_make_current,
   .destroy = surface_destroy
};

static void
update_viewport_and_scissor(Display * dpy, GLXDrawable drawable)
{
   Window root;
   int x, y;
   unsigned int width = 0, height = 0, bd, depth;

   XGetGeometry(dpy, drawable, &root, &x, &y, &width, &height, &bd, &depth);

   apple_glx_glapi_viewport_scissor(0, 0, width, height);
}

/* Workaround for a macOS 26 bug.  See https://gitlab.freedesktop.org/mesa/mesa/-/work_items/16523
 *
 * SkyLight on macOS 26 and later places the layer of an OpenGL surface at the bottom of the window each time
 * CGLUpdateContext() binds the surface.  It skips a set of the same bounds after that.  A move of one pixel and
 * back makes SkyLight place the layer from the real bounds.  The moves change nothing when SkyLight already places
 * the layer correctly.  Call this after apple_xp_update_gl_context() and apple_xp_attach_gl_context().  The move
 * blanks the layer until the next flush, so the function flushes the drawable.
 */
/* These CoreGraphics functions are not public API, so no header declares them.  The workaround for the macOS 26 bug
 * needs them.
 */
extern CGError CGSGetSurfaceBounds(uint32_t cid, uint32_t wid, uint32_t sid, CGRect *bounds);
extern CGError CGSMoveSurface(uint32_t cid, uint32_t wid, uint32_t sid, CGPoint location);
extern CGError CGSGetWindowBounds(uint32_t cid, uint32_t wid, CGRect *bounds);

typedef enum {
   kCGSOrderOut = 0,
   kCGSOrderAbove = 1,
} CGSOrderOp;

extern CGError CGSOrderSurface(uint32_t cid, uint32_t wid, uint32_t sid, CGSOrderOp op, uint32_t relative_to);

void
apple_glx_surface_fix_position(const struct apple_glx_surface *s, CGLContextObj context_obj)
{
   if (__builtin_available(macOS 26.0, *)) {
      xp_client_id cid;
      CGRect bounds, window_bounds;

      if (!apple_os_workarounds_enabled())
         return;

      cid = apple_xp_client_id();
      if (cid == 0)
         return;

      /* The client does not know the bounds.  The server sets them. */
      if (CGSGetSurfaceBounds(cid, s->key[0], s->key[1], &bounds) != kCGErrorSuccess ||
          bounds.size.width <= 0 || bounds.size.height <= 0)
         return;

      /* SkyLight puts the layer at the window bottom.  That is correct when the surface touches the window bottom. */
      if (CGSGetWindowBounds(cid, s->key[0], &window_bounds) == kCGErrorSuccess &&
          bounds.origin.y + bounds.size.height == window_bounds.size.height)
         return;

      CGSMoveSurface(cid, s->key[0], s->key[1], CGPointMake(bounds.origin.x, bounds.origin.y + 1));
      CGSMoveSurface(cid, s->key[0], s->key[1], bounds.origin);
      apple_cgl.flush_drawable(context_obj);
   }
}

void
apple_glx_surface_update_context(const struct apple_glx_surface *s, CGLContextObj context_obj)
{
   void *token = apple_glx_surface_mask_begin();

   apple_xp_update_gl_context(context_obj);
   apple_glx_surface_mask_end(s->uid, token);

   /* Mask the layer before the flush in apple_glx_surface_fix_position() shows the frame. */
   apple_glx_surface_fix_position(s, context_obj);
}

void
apple_glx_surface_increment_context_use(struct apple_glx_drawable *d)
{
   if (APPLE_GLX_DRAWABLE_SURFACE != d->type)
      return;

   d->lock(d);
   d->types.surface.context_use_count++;
   d->unlock(d);
}

static void
decrement_context_use(struct apple_glx_drawable *d)
{
   assert(d->types.surface.context_use_count > 0);
   if (d->types.surface.context_use_count > 0)
      d->types.surface.context_use_count--;
}

void
apple_glx_surface_decrement_context_use(struct apple_glx_drawable *d)
{
   if (APPLE_GLX_DRAWABLE_SURFACE != d->type)
      return;

   d->lock(d);
   decrement_context_use(d);
   d->unlock(d);
}

static bool
order_surface(const struct apple_glx_surface *s, CGSOrderOp op)
{
   xp_client_id cid = apple_xp_client_id();
   CGError err;

   if (cid == 0)
      return false;

   err = CGSOrderSurface(cid, s->key[0], s->key[1], op, 0);
   if (err != kCGErrorSuccess) {
      apple_glx_log_error("%s: CGSOrderSurface op %d failed: %d", __func__, (int) op, (int) err);
      return false;
   }

   return true;
}

/* Hide the surface.  On macOS 26 and later, the surface's CALayer lives in this process and ordering the surface
 * out removes it permanently (no order-in, bind, or update restores it), so hide the layer instead.  If the layer
 * is not tracked, leave the surface visible.  Earlier macOS releases order the surface out.
 */
static void
hide_surface(struct apple_glx_surface *s)
{
   if (apple_glx_surface_mask_set_hidden(atomic_load_explicit(&s->uid, memory_order_acquire), true)) {
      s->hide = APPLE_GLX_SURFACE_HIDDEN_LAYER;
      return;
   }

   /* Check the OS version rather than the workaround flag: disabling workarounds also disables layer tracking,
    * and ordering the surface out is never safe on macOS 26 and later.
    */
   if (__builtin_available(macOS 26.0, *))
      return;

   if (order_surface(s, kCGSOrderOut))
      s->hide = APPLE_GLX_SURFACE_HIDDEN_ORDERED_OUT;
}

/* Show the surface again.  If the tracked layer is already gone, there is nothing to unhide. */
static void
show_surface(struct apple_glx_surface *s)
{
   if (s->hide == APPLE_GLX_SURFACE_HIDDEN_LAYER) {
      (void) apple_glx_surface_mask_set_hidden(atomic_load_explicit(&s->uid, memory_order_acquire), false);
      s->hide = APPLE_GLX_SURFACE_SHOWN;
   }
   else if (s->hide == APPLE_GLX_SURFACE_HIDDEN_ORDERED_OUT && order_surface(s, kCGSOrderAbove)) {
      s->hide = APPLE_GLX_SURFACE_SHOWN;
   }
}

/* Hide the surface when no context is bound to it.  Caller must hold the drawable lock.  A surface already
 * destroyed by the server has nothing to hide.
 */
static void
hide_if_unused_locked(struct apple_glx_surface *s)
{
   if (!atomic_load_explicit(&s->pending_destroy, memory_order_acquire) && s->context_use_count == 0 &&
       s->hide == APPLE_GLX_SURFACE_SHOWN)
      hide_surface(s);
}

void
apple_glx_surface_decrement_context_use_and_hide(struct apple_glx_drawable *d)
{
   struct apple_glx_surface *s;

   if (APPLE_GLX_DRAWABLE_SURFACE != d->type)
      return;

   s = &d->types.surface;

   d->lock(d);
   decrement_context_use(d);
   hide_if_unused_locked(s);
   d->unlock(d);
}

static bool
surface_make_current(struct apple_glx_context *ac,
                     struct apple_glx_drawable *d)
{
   struct apple_glx_surface *s = &d->types.surface;
   xp_error error;
   void *token;

   assert(APPLE_GLX_DRAWABLE_SURFACE == d->type);

   apple_glx_log_debug("%s: ac->context_obj %p s->surface_id %u",
                       __func__, (void *) ac->context_obj, s->surface_id);

   /* Show the surface again before attaching the context. */
   d->lock(d);
   if (s->hide != APPLE_GLX_SURFACE_SHOWN)
      show_surface(s);
   d->unlock(d);

   token = apple_glx_surface_mask_begin();
   error = apple_xp_attach_gl_context(ac->context_obj, s->surface_id);
   apple_glx_surface_mask_end(s->uid, token);

   if (error) {
      fprintf(stderr, "error: xp_attach_gl_context returned: %d\n", error);
      return true;
   }

   /* Each bind places the layer at the window bottom, and a child window can get no change notification after it. */
   apple_glx_surface_fix_position(s, ac->context_obj);

   /* CGLSetSurface() no longer sizes the backing store to the surface bounds.
    * Because the server's AppleDRISurfaceNotifyChanged event arrives before
    * this context is bound to the surface, nothing else schedules an update.
    */
   atomic_store_explicit(&ac->need_update, true, memory_order_relaxed);

   if (!ac->made_current) {
      /* 
       * The first time a new context is made current the glViewport
       * and glScissor should be updated.
       */
      update_viewport_and_scissor(ac->drawable->display,
                                  ac->drawable->drawable);
      ac->made_current = true;
   }

   apple_glx_log_debug("%s: drawable 0x%lx", __func__, d->drawable);

   return false;
}

static void
surface_destroy(Display * dpy, struct apple_glx_drawable *d)
{
   struct apple_glx_surface *s = &d->types.surface;

   apple_glx_log_debug("%s: s->surface_id %u", __func__, s->surface_id);

   if (s->uid != 0)
      apple_glx_surface_mask_forget(s->uid);

   if (s->surface_id != 0) {
      xp_error error = xp_destroy_surface(s->surface_id);

      if (error) {
         fprintf(stderr, "xp_destroy_surface error: %d\n", (int) error);
      }
   }

   /*
    * If s->pending_destroy is set, the server destroyed the surface, or the creation failed and the server has no
    * surface.  Do not destroy the surface on the server again.
    */
   if (s->uid != 0 && !atomic_load_explicit(&s->pending_destroy, memory_order_acquire)) {
      /*
       * Warning: this causes other routines to be called (potentially)
       * from surface_notify_handler.  It's probably best to not have
       * any locks at this point locked.
       */
      XAppleDRIDestroySurface(d->display, DefaultScreen(d->display),
                              d->drawable);

      apple_glx_log_debug("%s: destroyed a surface for drawable 0x%lx uid %u",
                          __func__, d->drawable, s->uid);
   }
}

/* Return true if an error occurred. */
static bool
create_surface(Display * dpy, int screen, struct apple_glx_drawable *d)
{
   struct apple_glx_surface *s = &d->types.surface;
   unsigned int key[2];
   unsigned int uid;
   xp_client_id id;

   id = apple_xp_client_id();
   if (0 == id)
      return true;

   assert(None != d->drawable);

   if (XAppleDRICreateSurface(dpy, screen, d->drawable, id, key, &uid)) {
      xp_error error;

      atomic_store_explicit(&s->uid, uid, memory_order_release);
      apple_glx_surface_mask_register(uid);

      error = xp_import_surface(key, &s->surface_id);

      if (error) {
         fprintf(stderr, "error: xp_import_surface returned: %d\n", error);
         XAppleDRIDestroySurface(dpy, screen, d->drawable);
         return true;
      }

      s->key[0] = key[0];
      s->key[1] = key[1];

      apple_glx_log_debug("%s: created a surface for drawable 0x%lx with uid %u",
                          __func__, d->drawable, uid);
      return false;             /*success */
   }

   return true;                 /* unable to create a surface. */
}

/* Return true if an error occurred. */
/* This returns a referenced object via resultptr. */
bool
apple_glx_surface_create(Display * dpy, int screen,
                         GLXDrawable drawable,
                         struct apple_glx_drawable ** resultptr)
{
   struct apple_glx_drawable *d;

   if (apple_glx_drawable_create(dpy, screen, drawable, &d, &callbacks))
      return true;

   /* apple_glx_drawable_create creates a locked and referenced object. */

   /* The surface holds a second reference on itself, so that it outlives the contexts bound to it.  Take this
    * reference before apple_glx_drawable_surface_ready(), because a deferred destroy can drop it as soon as the
    * surface is ready.
    */
   d->reference(d);

   if (create_surface(dpy, screen, d)) {
      /* Mark destroyed before unlocking so any concurrent lookup rejects this failed surface. */
      atomic_store_explicit(&d->types.surface.pending_destroy, true, memory_order_release);
      d->unlock(d);
      d->destroy(d);
      d->destroy(d);
      return true;
   }

   *resultptr = d;

   /* Drop the drawable lock first: apple_glx_drawable_surface_ready() takes the drawables list lock. */
   d->unlock(d);

   apple_glx_drawable_surface_ready(d);

   return false;
}

/*
 * Called by the notify handler with the display lock held, so this only marks the surface.  A GL thread later drops
 * the surface's self-reference in apple_glx_surface_reap_destroyed(), and any context still bound to the surface
 * drops its own reference in apple_glx_context_update() upon seeing pending_destroy.
 */
void
apple_glx_surface_destroy(unsigned int uid)
{
   apple_glx_drawable_surface_destroyed(uid);
}

void
apple_glx_surface_reap_destroyed(void)
{
   struct apple_glx_drawable *d;

   if (!apple_glx_drawable_has_deferred_surface())
      return;

   while ((d = apple_glx_drawable_take_deferred_surface())) {
      /* Drop the surface's self-reference.  Any context still bound to the surface keeps it alive via its own
       * reference.
       */
      d->destroy(d);
   }
}
