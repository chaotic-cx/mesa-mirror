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

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <pthread.h>
#include <string.h>
#include <X11/Xproto.h>
#include "apple_glx.h"
#include "apple_glx_context.h"
#include "apple_glx_drawable.h"
#include "appledri.h"

/*
 * Locking rules:
 * The notify handler runs with the display lock held and acquires only three locks: the drawables list lock, the
 * context list lock, and the surface mask lock.  Therefore, no thread may acquire the display lock or a drawable lock
 * while holding any of these three locks.
 *
 * - The drawables list lock protects list links and reference_count transitions to or from zero.
 * - A drawable lock protects the drawable's fields, except the ones that the header names.  The creating thread holds
 *   it until initialization completes and may acquire the display lock while doing so.
 * - reference_count is atomic.  Lookup functions take a reference under the list lock, release the list lock, and only
 *   then acquire the drawable lock.
 */
static pthread_mutex_t drawables_lock = PTHREAD_MUTEX_INITIALIZER;
static struct apple_glx_drawable *drawables_list = NULL;

static void
lock_drawables_list(void)
{
   int err;

   err = pthread_mutex_lock(&drawables_lock);

   if (err) {
      fprintf(stderr, "pthread_mutex_lock failure in %s: %s\n",
              __func__, strerror(err));
      abort();
   }
}

static void
unlock_drawables_list(void)
{
   int err;

   err = pthread_mutex_unlock(&drawables_lock);

   if (err) {
      fprintf(stderr, "pthread_mutex_unlock failure in %s: %s\n",
              __func__, strerror(err));
      abort();
   }
}

struct apple_glx_drawable *
apple_glx_find_drawable(Display * dpy, GLXDrawable drawable)
{
   struct apple_glx_drawable *i, *agd = NULL;

   lock_drawables_list();

   for (i = drawables_list; i; i = i->next) {
      if (i->drawable == drawable) {
         agd = i;
         break;
      }
   }

   unlock_drawables_list();

   return agd;
}

static void
drawable_lock(struct apple_glx_drawable *agd)
{
   int err;

   err = pthread_mutex_lock(&agd->mutex);

   if (err) {
      fprintf(stderr, "pthread_mutex_lock error: %s\n", strerror(err));
      abort();
   }
}

static void
drawable_unlock(struct apple_glx_drawable *d)
{
   int err;

   err = pthread_mutex_unlock(&d->mutex);

   if (err) {
      fprintf(stderr, "pthread_mutex_unlock error: %s\n", strerror(err));
      abort();
   }
}


/* reference_count is atomic so callers holding the drawables list lock never need the drawable lock (a creating thread
 * can wait for the display lock while holding the drawable lock, whereas the notify handler takes the list lock under
 * the display lock).
 */
static void
reference_drawable(struct apple_glx_drawable *d)
{
   atomic_fetch_add_explicit(&d->reference_count, 1, memory_order_acq_rel);
}

static void
release_drawable(struct apple_glx_drawable *d)
{
   atomic_fetch_sub_explicit(&d->reference_count, 1, memory_order_acq_rel);
}

/* Wait for any in-progress drawable creation to finish.  Call this without the drawables list lock, while holding a
 * reference that was acquired under that lock.  With APPLE_GLX_DRAWABLE_LOCK, return with the drawable lock held.
 *
 * The creating thread holds the drawable lock until initialization completes, so taking the lock waits for that
 * thread.  The lock and unlock below do not pair on every path.  This code takes the lock once and drops it only if
 * the caller did not ask for it.  This is equivalent to the simpler form
 *
 *    d->lock(d);
 *    d->unlock(d);
 *    if (flags & APPLE_GLX_DRAWABLE_LOCK)
 *       d->lock(d);
 *
 * but it avoids the second lock round-trip for the callers that want the lock.
 */
static void
wait_for_drawable(struct apple_glx_drawable *d, int flags)
{
   d->lock(d);

   if (!(flags & APPLE_GLX_DRAWABLE_LOCK))
      d->unlock(d);
}

/* The drawables list must be locked prior to calling this.  The list lock is released while running the destroy
 * callback, so other threads may modify the list during destruction.  Returns true if the drawable was destroyed.
 */
static bool
destroy_drawable(struct apple_glx_drawable *d)
{
   int err;

   if (atomic_load_explicit(&d->reference_count, memory_order_acquire) > 0)
      return false;

   if (d->previous) {
      d->previous->next = d->next;
   }
   else {
      /*
       * The item must be at the head of the list, if it
       * has no previous pointer. 
       */
      drawables_list = d->next;
   }

   if (d->next)
      d->next->previous = d->previous;

   unlock_drawables_list();

   /* d is now unlinked and unreachable.  Wait for any thread still holding d->mutex (for example, an in-progress
    * creation), and do not hold d->mutex across the destroy callback.
    */
   wait_for_drawable(d, 0);

   if (d->callbacks.destroy) {
      /*
       * Warning: this causes other routines to be called (potentially)
       * from surface_notify_handler.  The drawables list lock and d->mutex are not held here.
       */
      d->callbacks.destroy(d->display, d);
   }

   apple_glx_log_debug("%s: freeing %p", __func__, (void *) d);

   err = pthread_mutex_destroy(&d->mutex);
   if (err) {
      fprintf(stderr, "pthread_mutex_destroy error: %s\n", strerror(err));
      abort();
   }
   
   free(d);

   /* So that the locks are balanced and the caller correctly unlocks. */
   lock_drawables_list();

   return true;
}

/*
 * This is typically called when a context is destroyed or the current
 * drawable is made None.
 */
static bool
destroy_drawable_callback(struct apple_glx_drawable *d)
{
   bool result;

   /* Decrement the reference count under the drawables list lock; otherwise a concurrent lookup could take and drop a
    * reference before the unlink, causing both threads to destroy the drawable.
    */
   lock_drawables_list();

   if (atomic_fetch_sub_explicit(&d->reference_count, 1, memory_order_acq_rel) > 1) {
      unlock_drawables_list();
      return false;
   }

   result = destroy_drawable(d);

   unlock_drawables_list();

   return result;
}

static bool
is_pbuffer(struct apple_glx_drawable *d)
{
   return APPLE_GLX_DRAWABLE_PBUFFER == d->type;
}

static bool
is_pixmap(struct apple_glx_drawable *d)
{
   return APPLE_GLX_DRAWABLE_PIXMAP == d->type;
}

static void
common_init(Display * dpy, GLXDrawable drawable, struct apple_glx_drawable *d)
{
   int err;
   pthread_mutexattr_t attr;

   d->display = dpy;
   d->reference_count = 0;
   d->drawable = drawable;
   d->type = -1;

   err = pthread_mutexattr_init(&attr);

   if (err) {
      fprintf(stderr, "pthread_mutexattr_init error: %s\n", strerror(err));
      abort();
   }

   /* Use a recursive mutex to protect drawable fields across nested helpers. */
   err = pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);

   if (err) {
      fprintf(stderr, "error: setting pthread mutex type: %s\n", strerror(err));
      abort();
   }

   err = pthread_mutex_init(&d->mutex, &attr);

   if (err) {
      fprintf(stderr, "pthread_mutex_init error: %s\n", strerror(err));
      abort();
   }

   (void) pthread_mutexattr_destroy(&attr);

   d->lock = drawable_lock;
   d->unlock = drawable_unlock;

   d->reference = reference_drawable;
   d->release = release_drawable;

   d->destroy = destroy_drawable_callback;

   d->is_pbuffer = is_pbuffer;
   d->is_pixmap = is_pixmap;

   d->width = -1;
   d->height = -1;
   d->row_bytes = 0;
   d->path[0] = '\0';
   d->fd = -1;
   d->buffer = NULL;
   d->buffer_length = 0;

   d->previous = NULL;
   d->next = NULL;
}

static void
link_tail(struct apple_glx_drawable *agd)
{
   lock_drawables_list();

   /* Link the new drawable into the global list. */
   agd->next = drawables_list;

   if (drawables_list)
      drawables_list->previous = agd;

   drawables_list = agd;

   unlock_drawables_list();
}

/*WARNING: this returns a locked and referenced object. */
bool
apple_glx_drawable_create(Display * dpy,
                          int screen,
                          GLXDrawable drawable,
                          struct apple_glx_drawable **agdResult,
                          struct apple_glx_drawable_callbacks *callbacks)
{
   struct apple_glx_drawable *d;

   d = calloc(1, sizeof *d);

   if (NULL == d) {
      perror("malloc");
      return true;
   }

   common_init(dpy, drawable, d);
   d->type = callbacks->type;
   d->callbacks = *callbacks;

   d->reference(d);
   d->lock(d);

   if (APPLE_GLX_DRAWABLE_SURFACE == d->type)
      d->types.surface.creating = true;

   link_tail(d);

   apple_glx_log_debug("%s: new drawable %p", __func__, (void *) d);

   *agdResult = d;

   return false;
}

/* Serializes garbage-collection passes, which share the state below and the Xlib error handler.  Callers use trylock
 * rather than blocking to avoid stalling concurrent context destruction and prevent lock-order inversions across
 * multiple displays.  A caller that loses the trylock leaves a request for the running pass.
 *
 * The error handler can run on any thread that reads from a display, so it only counts the BadWindow or BadDrawable
 * error of the collector's own XGetGeometry request and passes every other error to the application's handler.
 */
static pthread_mutex_t collector_lock = PTHREAD_MUTEX_INITIALIZER;
static atomic_int error_count = 0;
static atomic_bool collect_requested = false;
static _Atomic(Display *) probe_display;
static atomic_ulong probe_drawable;
static _Atomic(XErrorHandler) previous_handler;

static int
error_handler(Display * dpy, XErrorEvent * err)
{
   XErrorHandler previous;

   if (dpy == atomic_load_explicit(&probe_display, memory_order_acquire) && err->request_code == X_GetGeometry
       && err->resourceid == atomic_load_explicit(&probe_drawable, memory_order_acquire)
       && (err->error_code == BadWindow || err->error_code == BadDrawable)) {
      atomic_fetch_add_explicit(&error_count, 1, memory_order_relaxed);
      return 0;
   }

   previous = atomic_load_explicit(&previous_handler, memory_order_acquire);

   /* An application that restores this handler as its own previous handler must not make it call itself. */
   return previous && previous != error_handler ? previous(dpy, err) : 0;
}

/* Collect the unreferenced drawables of dpy.  The caller holds collector_lock. */
static void
collect_drawables(Display * dpy)
{
   struct gc_candidate
   {
      struct apple_glx_drawable *d;
      bool dead;
   } *candidates;
   struct apple_glx_drawable *d;
   unsigned int count = 0, n = 0, i;
   Window root;
   int x, y;
   unsigned int width, height, bd, depth;

   /*
    * XGetGeometry acquires the display lock, whereas the notify handler acquires the drawables list lock while holding
    * the display lock.  Snapshot unreferenced candidates for dpy under the list lock with a temporary reference on
    * each, then issue the X requests after releasing the list lock.
    */
   lock_drawables_list();

   for (d = drawables_list; d; d = d->next) {
      if (d->display == dpy && atomic_load_explicit(&d->reference_count, memory_order_acquire) == 0)
         ++count;
   }

   if (count == 0) {
      unlock_drawables_list();
      return;
   }

   candidates = malloc(count * sizeof(*candidates));

   if (candidates) {
      for (d = drawables_list; d && n < count; d = d->next) {
         int expected = 0;

         if (d->display != dpy)
            continue;

         /* Claim only unreferenced drawables (0 -> 1); skip any still referenced elsewhere. */
         if (atomic_compare_exchange_strong_explicit(&d->reference_count, &expected, 1, memory_order_acq_rel,
                                                     memory_order_acquire)) {
            candidates[n].d = d;
            candidates[n].dead = false;
            ++n;
         }
      }
   }

   unlock_drawables_list();

   if (n == 0) {
      free(candidates);
      return;
   }

   XSync(dpy, False);

   atomic_store_explicit(&probe_display, dpy, memory_order_release);
   atomic_store_explicit(&previous_handler, XSetErrorHandler(error_handler), memory_order_release);

   for (i = 0; i < n; i++) {
      d = candidates[i].d;
      atomic_store_explicit(&error_count, 0, memory_order_relaxed);
      atomic_store_explicit(&probe_drawable, d->drawable, memory_order_release);

      /*
       * Mesa uses XGetWindowAttributes, but some of these things are
       * most definitely not Windows, and that's against the rules.
       * XGetGeometry on the other hand is legal with a Pixmap and Window.
       */
      XGetGeometry(dpy, d->drawable, &root, &x, &y, &width, &height, &bd,
                   &depth);

      if (atomic_exchange_explicit(&error_count, 0, memory_order_relaxed) > 0)
         candidates[i].dead = true;
   }

   XSetErrorHandler(atomic_load_explicit(&previous_handler, memory_order_acquire));
   atomic_store_explicit(&probe_display, NULL, memory_order_release);

   for (i = 0; i < n; i++) {
      d = candidates[i].d;

      if (candidates[i].dead) {
         /* Drop our temporary reference, destroying the drawable unless another thread referenced it since. */
         (void) d->destroy(d);
      }
      else {
         /* Release our temporary reference under the list lock to preserve the 1 -> 0 locking rule. */
         lock_drawables_list();
         d->release(d);
         unlock_drawables_list();
      }
   }

   free(candidates);
}

/*
 * A caller that finds collector_lock taken sets collect_requested instead of waiting.  The thread that holds the lock
 * repeats its pass for its own display until the flag stays clear, so a drawable that became unreferenced after that
 * pass took its snapshot is still collected.  The thread checks the flag again after it drops the lock.  A request
 * that arrives after that check finds the lock free on the requester's second trylock.
 *
 * A request does not name a display, because a display that the application closes must not be used later.  A
 * request from another display repeats the pass for the display of the thread that holds the lock.
 */
void
apple_glx_garbage_collect_drawables(Display * dpy)
{
   if (pthread_mutex_trylock(&collector_lock) != 0) {
      atomic_store_explicit(&collect_requested, true, memory_order_seq_cst);

      if (pthread_mutex_trylock(&collector_lock) != 0)
         return;
   }

   do {
      do {
         atomic_store_explicit(&collect_requested, false, memory_order_seq_cst);
         collect_drawables(dpy);
      } while (atomic_load_explicit(&collect_requested, memory_order_seq_cst));

      pthread_mutex_unlock(&collector_lock);
   } while (atomic_load_explicit(&collect_requested, memory_order_seq_cst)
            && pthread_mutex_trylock(&collector_lock) == 0);
}

unsigned int
apple_glx_get_drawable_count(void)
{
   unsigned int result = 0;
   struct apple_glx_drawable *d;

   lock_drawables_list();

   for (d = drawables_list; d; d = d->next)
      ++result;

   unlock_drawables_list();

   return result;
}

struct apple_glx_drawable *
apple_glx_drawable_find_by_type(GLXDrawable drawable, int type, int flags)
{
   struct apple_glx_drawable *d;

   lock_drawables_list();

   for (d = drawables_list; d; d = d->next) {
      if (d->type == type && d->drawable == drawable) {
         if (flags & (APPLE_GLX_DRAWABLE_REFERENCE | APPLE_GLX_DRAWABLE_LOCK))
            d->reference(d);

         unlock_drawables_list();

         if (flags & (APPLE_GLX_DRAWABLE_REFERENCE | APPLE_GLX_DRAWABLE_LOCK))
            wait_for_drawable(d, flags);

         return d;
      }
   }

   unlock_drawables_list();

   return NULL;
}

struct apple_glx_drawable *
apple_glx_drawable_find(GLXDrawable drawable, int flags)
{
   struct apple_glx_drawable *d;

   lock_drawables_list();

   for (d = drawables_list; d; d = d->next) {
      if (d->drawable == drawable) {
         if (flags & (APPLE_GLX_DRAWABLE_REFERENCE | APPLE_GLX_DRAWABLE_LOCK))
            d->reference(d);

         unlock_drawables_list();

         if (flags & (APPLE_GLX_DRAWABLE_REFERENCE | APPLE_GLX_DRAWABLE_LOCK))
            wait_for_drawable(d, flags);

         return d;
      }
   }

   unlock_drawables_list();

   return NULL;
}

/* Return true if the type is valid for the drawable. */
bool
apple_glx_drawable_destroy_by_type(Display * dpy,
                                   GLXDrawable drawable, int type)
{
   struct apple_glx_drawable *d;

   lock_drawables_list();

   for (d = drawables_list; d; d = d->next) {
      if (drawable == d->drawable && type == d->type) {
         /*
          * The user has requested that we destroy this resource.
          * However, there may be references in the contexts to it, so
          * release it, and call destroy_drawable which doesn't destroy
          * if the reference_count is > 0.
          */
         d->release(d);

         apple_glx_log_debug("%s d->reference_count %d",
                             __func__, atomic_load_explicit(&d->reference_count, memory_order_relaxed));

         destroy_drawable(d);
         unlock_drawables_list();
         return true;
      }
   }

   unlock_drawables_list();

   return false;
}

/* Number of surfaces with destroy_deferred set, allowing reaping to skip scanning the list when none are pending. */
static atomic_uint deferred_count;

bool
apple_glx_drawable_has_deferred_surface(void)
{
   return atomic_load_explicit(&deferred_count, memory_order_relaxed) != 0;
}

static void
defer_surface_destroy(struct apple_glx_drawable *d)
{
   atomic_fetch_add_explicit(&deferred_count, 1, memory_order_relaxed);
   d->types.surface.destroy_deferred = true;
}

/* The drawables list lock keeps the drawable alive, so this takes neither a reference nor the drawable lock. */
void
apple_glx_drawable_surface_destroyed(unsigned int uid)
{
   struct apple_glx_drawable *d;

   lock_drawables_list();

   for (d = drawables_list; d; d = d->next) {
      if (APPLE_GLX_DRAWABLE_SURFACE == d->type) {
         unsigned int d_uid = atomic_load_explicit(&d->types.surface.uid, memory_order_acquire);

         if (d_uid != 0 && d_uid == uid) {
            /* Ignore duplicate destroy events so the surface's self-reference is only dropped once.  While the surface
             * is still being created, the creating thread owns its references and will defer destruction once ready.
             */
            if (!atomic_exchange_explicit(&d->types.surface.pending_destroy, true, memory_order_acq_rel)
                && !d->types.surface.creating)
               defer_surface_destroy(d);
            break;
         }
      }
   }

   unlock_drawables_list();
}

void
apple_glx_drawable_surface_ready(struct apple_glx_drawable *d)
{
   lock_drawables_list();

   d->types.surface.creating = false;

   if (atomic_load_explicit(&d->types.surface.pending_destroy, memory_order_acquire))
      defer_surface_destroy(d);

   unlock_drawables_list();
}

struct apple_glx_drawable *
apple_glx_drawable_take_deferred_surface(void)
{
   struct apple_glx_drawable *d;

   lock_drawables_list();

   for (d = drawables_list; d; d = d->next) {
      if (APPLE_GLX_DRAWABLE_SURFACE == d->type && d->types.surface.destroy_deferred) {
         d->types.surface.destroy_deferred = false;
         atomic_fetch_sub_explicit(&deferred_count, 1, memory_order_relaxed);

         unlock_drawables_list();

         return d;
      }
   }

   unlock_drawables_list();

   return NULL;
}
