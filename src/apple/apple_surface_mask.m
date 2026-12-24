/*
 * Copyright (c) 2026 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#include <dispatch/dispatch.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#import <Foundation/Foundation.h>
#import <QuartzCore/QuartzCore.h>

#include "apple_log.h"
#include "apple_cgl_workarounds.h"
#include "apple_surface_mask.h"

/* Regions for surfaces that have no entry yet.  The handler can get the region before the thread that creates the
 * surface registers it.
 */
#define RING_SIZE 4

struct mask_region
{
   bool valid;                  /* false: no region yet */
   bool known;                  /* false: unknown region, no mask */
   unsigned int width, height;
   int nboxes;
   short *boxes;                /* nboxes groups of x1, y1, x2, y2, y down */
};

struct mask_entry
{
   struct mask_entry *next;
   unsigned int uid;
   struct mask_region region;
   uint64_t generation;         /* goes up with each new region */
   CFTypeRef layer;             /* retained CALayer */
   CFTypeRef masked_layer;      /* retained CALayer, the layer of the last mask */
   uint64_t mask_generation;    /* the region of the last mask */
   apple_surface_mask_resend_fn request_resend; /* asks the owner of the surface for the region again */
};

struct mask_pending
{
   bool used;
   unsigned int uid;
   uint64_t age;
   struct mask_region region;
};

/* Lock order:
 *   GLX lock -> layer_lock -> { CGL drawable lock, mask_lock, CATransaction lock }
 *   GLX drawable lock -> mask_lock
 *   GLX drawable lock -> CATransaction lock
 *   (apple_surface_mask_set_hidden acquires these sequentially, dropping mask_lock before committing)
 *   display lock -> mask_lock
 *   apply_queue -> mask_lock
 *
 * layer_lock keeps a bind on another thread out of the layer diff in end, and encloses the CGL drawable lock taken by
 * the bind between begin and end.  The CATransaction lock in apple_cgl_workarounds_copy_surface_layers() is a leaf
 * lock.  mask_lock guards the entries and the ring.  No other lock is taken and no object is freed while it is held.
 * apply_queue runs every apply_mask, so its order is the order of the commits.  The queue takes mask_lock and no
 * Xlib lock.  The notify handler holds the display lock and must not wait for a commit, so it only queues the block.
 */
static pthread_mutex_t layer_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t mask_lock = PTHREAD_MUTEX_INITIALIZER;
static dispatch_queue_t apply_queue;

static bool in_use;
static struct mask_entry *entries;
static struct mask_pending ring[RING_SIZE];
static uint64_t ring_age;
static bool ring_evicted;       /* a region of an unregistered surface was evicted */
static bool missing_logged;

static bool
mask_in_use(void)
{
   return __atomic_load_n(&in_use, __ATOMIC_ACQUIRE);
}

bool
apple_surface_mask_enable(void)
{
   if (@available(macOS 26.0, *)) {
      /* One queue for all displays: enable runs once for each display. */
      static dispatch_once_t queue_once;
      dispatch_once(&queue_once, ^{
         apply_queue = dispatch_queue_create("org.xquartz.surface-mask", DISPATCH_QUEUE_SERIAL);
      });
      if (apply_queue == NULL)
         return false;
      __atomic_store_n(&in_use, true, __ATOMIC_RELEASE);
      return true;
   }

   return false;
}

static struct mask_entry *
find_entry(unsigned int uid)
{
   struct mask_entry *e;

   for (e = entries; e != NULL; e = e->next) {
      if (e->uid == uid)
         return e;
   }

   return NULL;
}

/* Return true if an entry other than self tracks layer. */
static bool
is_tracked(CALayer *layer, const struct mask_entry *self)
{
   struct mask_entry *e;

   for (e = entries; e != NULL; e = e->next) {
      if (e != self && (__bridge CALayer *) e->layer == layer)
         return true;
   }

   return false;
}

static void
region_free(struct mask_region *r)
{
   free(r->boxes);
   memset(r, 0, sizeof(*r));
}

/* Return false if the copy fails.  The region is then unknown. */
static bool
region_copy(struct mask_region *r, unsigned int width, unsigned int height, int nboxes, const short *boxes)
{
   memset(r, 0, sizeof(*r));
   r->valid = true;
   r->width = width;
   r->height = height;

   if (nboxes < 0)
      return true;

   if (nboxes > 0) {
      r->boxes = malloc((size_t) nboxes * 4 * sizeof(short));
      if (r->boxes == NULL)
         return false;
      memcpy(r->boxes, boxes, (size_t) nboxes * 4 * sizeof(short));
   }

   r->known = true;
   r->nboxes = nboxes;
   return true;
}

/* Return a mask for the region, or nil for no mask. */
static CALayer *
make_mask(const struct mask_region *r)
{
   CAShapeLayer *mask;
   CGMutablePathRef path;
   int i;

   if (!r->known)
      return nil;

   if (r->nboxes == 1 && r->boxes[0] == 0 && r->boxes[1] == 0 &&
       r->boxes[2] == (int) r->width && r->boxes[3] == (int) r->height)
      return nil;

   mask = [CAShapeLayer layer];
   mask.frame = CGRectMake(0, 0, r->width, r->height);

   /* The boxes do not overlap, so the non-zero fill rule gives their union.  Layer coordinates are y up. */
   path = CGPathCreateMutable();
   for (i = 0; i < r->nboxes; i++) {
      const short *b = &r->boxes[i * 4];

      CGPathAddRect(path, NULL, CGRectMake(b[0], (CGFloat) r->height - b[3], b[2] - b[0], b[3] - b[1]));
   }
   mask.path = path;
   CGPathRelease(path);

   return mask;
}

/* Set the mask of the tracked layer from the last region, unless the layer already has it.  The mask uses the size
 * from the server, because layer.bounds can lag after a resize.  The thread can have no run loop, so flush the
 * transaction.
 */
static void
apply_mask(unsigned int uid)
{
   struct mask_entry *e;
   struct mask_region r;
   CALayer *layer = nil;
   CFTypeRef old = NULL;
   uint64_t generation = 0;
   bool copy_failed = false;
   apple_surface_mask_resend_fn request_resend = NULL;

   memset(&r, 0, sizeof(r));

   pthread_mutex_lock(&mask_lock);
   e = find_entry(uid);
   if (e != NULL && e->region.valid && e->layer != NULL &&
       (e->layer != e->masked_layer || e->generation != e->mask_generation)) {
      generation = e->generation;
      r = e->region;
      r.boxes = NULL;
      if (r.known && r.nboxes > 0)
         r.boxes = malloc((size_t) r.nboxes * 4 * sizeof(short));
      if (r.boxes != NULL)
         memcpy(r.boxes, e->region.boxes, (size_t) r.nboxes * 4 * sizeof(short));
      if (r.boxes != NULL || !r.known || r.nboxes == 0)
         layer = (__bridge CALayer *) e->layer;
      else {
         copy_failed = true;
         request_resend = e->request_resend;
      }
   }
   pthread_mutex_unlock(&mask_lock);

   /* The server does not send the region again unless the client asks. */
   if (copy_failed) {
      apple_log_error("%s: out of memory, uid %u", __func__, uid);
      if (request_resend != NULL)
         request_resend();
   }

   if (layer != nil) {
      @autoreleasepool {
         [CATransaction begin];
         [CATransaction setDisableActions:YES];
         layer.mask = make_mask(&r);
         [CATransaction commit];
         [CATransaction flush];
      }

      pthread_mutex_lock(&mask_lock);
      e = find_entry(uid);
      if (e != NULL) {
         old = e->masked_layer;
         e->masked_layer = CFBridgingRetain(layer);
         e->mask_generation = generation;
      }
      pthread_mutex_unlock(&mask_lock);

      if (old != NULL)
         CFRelease(old);

      apple_log_debug("%s: uid %u generation %llu boxes %d", __func__, uid,
                      (unsigned long long) generation, r.known ? r.nboxes : -1);
   }

   free(r.boxes);
}

/* Run apply_mask on apply_queue, so that the serial queue orders the commits.  The notify handler holds the display
 * lock and does not wait.  The generations keep a late block from undoing a newer mask.
 */
static void
apply_mask_on_queue(unsigned int uid, bool wait)
{
   void (^block)(void) = ^{
      @autoreleasepool {
         apply_mask(uid);
      }
   };

   if (wait)
      dispatch_sync(apply_queue, block);
   else
      dispatch_async(apply_queue, block);
}

void
apple_surface_mask_register(unsigned int uid, apple_surface_mask_resend_fn request_resend)
{
   struct mask_entry *e;
   bool lost;
   int i;

   if (!mask_in_use())
      return;

   e = calloc(1, sizeof(*e));
   if (e == NULL)
      return;
   e->uid = uid;
   e->request_resend = request_resend;

   pthread_mutex_lock(&mask_lock);
   if (find_entry(uid) != NULL) {
      pthread_mutex_unlock(&mask_lock);
      free(e);
      return;
   }

   for (i = 0; i < RING_SIZE; i++) {
      if (ring[i].used && ring[i].uid == uid) {
         e->region = ring[i].region;
         e->generation = 1;
         memset(&ring[i], 0, sizeof(ring[i]));
      }
   }

   /* An eviction can have dropped the region of this surface.  Ask again only now that a surface needs it. */
   lost = !e->region.valid && ring_evicted;
   if (lost)
      ring_evicted = false;

   e->next = entries;
   entries = e;
   pthread_mutex_unlock(&mask_lock);

   if (lost && request_resend != NULL)
      request_resend();
}

bool
apple_surface_mask_set_shape(unsigned int uid, unsigned int width, unsigned int height, int nboxes,
                             const short *boxes)
{
   struct mask_entry *e;
   struct mask_region r, old;
   bool kept, found = false;
   int i, slot = -1;

   if (!mask_in_use())
      return true;

   /* The server does not send this region again, so a failed copy asks for a resend. */
   kept = region_copy(&r, width, height, nboxes, boxes);

   pthread_mutex_lock(&mask_lock);
   e = find_entry(uid);
   if (e != NULL) {
      old = e->region;
      e->region = r;
      e->generation++;
      found = true;
   }
   else {
      for (i = 0; i < RING_SIZE && slot < 0; i++) {
         if (ring[i].used && ring[i].uid == uid)
            slot = i;
      }
      for (i = 0; i < RING_SIZE && slot < 0; i++) {
         if (!ring[i].used)
            slot = i;
      }
      if (slot < 0) {
         slot = 0;
         for (i = 1; i < RING_SIZE; i++) {
            if (ring[i].age < ring[slot].age)
               slot = i;
         }
         if (ring[slot].region.valid)
            ring_evicted = true;
      }
      old = ring[slot].region;
      ring[slot].used = true;
      ring[slot].uid = uid;
      ring[slot].age = ++ring_age;
      ring[slot].region = r;
   }
   pthread_mutex_unlock(&mask_lock);

   region_free(&old);

   if (!kept)
      apple_log_debug("%s: lost a region, uid %u", __func__, uid);

   /* The region can come after the bind, so mask the tracked layer.  This runs in the notify handler. */
   if (found)
      apply_mask_on_queue(uid, false);

   return kept;
}

void
apple_surface_mask_forget(unsigned int uid)
{
   struct mask_entry *e = NULL, **p;
   struct mask_region pending[RING_SIZE];
   int i, npending = 0;

   if (!mask_in_use())
      return;

   pthread_mutex_lock(&mask_lock);
   for (p = &entries; *p != NULL; p = &(*p)->next) {
      if ((*p)->uid == uid) {
         e = *p;
         *p = e->next;
         break;
      }
   }
   for (i = 0; i < RING_SIZE; i++) {
      if (ring[i].used && ring[i].uid == uid) {
         pending[npending++] = ring[i].region;
         memset(&ring[i], 0, sizeof(ring[i]));
      }
   }
   pthread_mutex_unlock(&mask_lock);

   for (i = 0; i < npending; i++)
      region_free(&pending[i]);

   if (e != NULL) {
      CFTypeRef layer = e->layer;
      CFTypeRef masked_layer = e->masked_layer;

      region_free(&e->region);
      free(e);

      /* Release layers on apply_queue, so the notify handler runs no Core Animation teardown under the display lock. */
      if (layer != NULL || masked_layer != NULL) {
         dispatch_async(apply_queue, ^{
            @autoreleasepool {
               if (layer != NULL)
                  CFRelease(layer);
               if (masked_layer != NULL)
                  CFRelease(masked_layer);
            }
         });
      }
   }
}

bool
apple_surface_mask_set_hidden(unsigned int uid, bool hidden)
{
   if (!mask_in_use())
      return false;

   @autoreleasepool {
      struct mask_entry *e;
      CALayer *layer = nil;

      pthread_mutex_lock(&mask_lock);
      e = find_entry(uid);
      if (e != NULL && e->layer != NULL)
         layer = (CALayer *) CFBridgingRelease(CFRetain(e->layer));
      pthread_mutex_unlock(&mask_lock);

      /* A layer without a superlayer is stale (SkyLight replaced it and no bind has discovered the new one yet),
       * so skip hiding it.  Still allow unhiding so a layer that reattaches is not left hidden.
       */
      if (layer == nil || (hidden && layer.superlayer == nil))
         return false;

      [CATransaction begin];
      [CATransaction setDisableActions:YES];
      layer.hidden = hidden;
      [CATransaction commit];
      [CATransaction flush];

      return true;
   }
}

void *
apple_surface_mask_begin(void)
{
   NSSet<CALayer *> *layers;

   if (!mask_in_use())
      return NULL;

   pthread_mutex_lock(&layer_lock);

   layers = apple_cgl_workarounds_copy_surface_layers();
   if (layers == nil)
      pthread_mutex_unlock(&layer_lock);

   return (__bridge_retained void *) layers;
}

/* Find the layer of uid from the layers before and after the bind:
 * 1. The one new layer that no other surface tracks.
 * 2. Else, if the tracked layer is gone, the one untracked layer with the size of the region.
 * 3. Else the tracked layer.  A rebind and an order-in keep the layer object.
 */
void
apple_surface_mask_end(unsigned int uid, void *token)
{
   CALayer *__unsafe_unretained *layers = NULL;
   CALayer *__unsafe_unretained chosen = nil;
   CGSize *sizes = NULL;
   bool *is_new = NULL, found = false, missing = false;
   NSUInteger count, i, n = 0, matches;
   struct mask_entry *e;

   if (token == NULL)
      return;

   @autoreleasepool {
      NSSet<CALayer *> *before = (__bridge_transfer NSSet<CALayer *> *) token;
      NSSet<CALayer *> *after;
      CFTypeRef old = NULL;

      /* Read the layers here, so that no Core Animation call runs under mask_lock. */
      after = apple_cgl_workarounds_copy_surface_layers();
      count = [after count];
      if (count > 0) {
         layers = (CALayer *__unsafe_unretained *) calloc(count, sizeof(*layers));
         sizes = calloc(count, sizeof(*sizes));
         is_new = calloc(count, sizeof(*is_new));
         if (layers != NULL && sizes != NULL && is_new != NULL) {
            for (CALayer *layer in after) {
               layers[n] = layer;
               sizes[n] = layer.bounds.size;
               is_new[n] = ![before containsObject:layer];
               n++;
            }
         }
      }

      pthread_mutex_lock(&mask_lock);
      e = find_entry(uid);
      if (e != NULL) {
         bool tracked_present = false;

         found = true;

         matches = 0;
         for (i = 0; i < n; i++) {
            if (layers[i] == (__bridge CALayer *) e->layer)
               tracked_present = true;
            if (is_new[i] && !is_tracked(layers[i], e)) {
               chosen = layers[i];
               matches++;
            }
         }

         if (matches != 1) {
            chosen = nil;
            matches = 0;
            if (!tracked_present && e->region.valid) {
               for (i = 0; i < n; i++) {
                  if (!is_tracked(layers[i], NULL) && sizes[i].width == e->region.width &&
                      sizes[i].height == e->region.height) {
                     chosen = layers[i];
                     matches++;
                  }
               }
               if (matches != 1)
                  chosen = nil;
            }
         }

         if (chosen != nil && chosen != (__bridge CALayer *) e->layer) {
            old = e->layer;
            e->layer = CFBridgingRetain(chosen);
         }

         missing = e->region.valid && e->layer == NULL;
      }
      pthread_mutex_unlock(&mask_lock);
      pthread_mutex_unlock(&layer_lock);

      if (old != NULL)
         CFRelease(old);
      free(layers);
      free(sizes);
      free(is_new);
   }

   if (missing && !__atomic_exchange_n(&missing_logged, true, __ATOMIC_RELAXED))
      apple_log_info("%s: no layer found for uid %u", __func__, uid);

   /* Callers bind on a GL thread, so apply the mask synchronously before the next frame is shown. */
   if (found)
      apply_mask_on_queue(uid, true);
}
