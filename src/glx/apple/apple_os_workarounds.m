/*
 * Copyright (c) 2026 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>

#import <Foundation/Foundation.h>
#import <QuartzCore/QuartzCore.h>

#include "apple_os_workarounds.h"

/* SkyLight places each bound surface's layer (SURFACE_LAYER_NAME) under a root layer (SURFACE_ROOT_NAME) in one of
 * this process's CAContexts.  CAContext is private SPI, so look it up at runtime.
 */
#define SURFACE_ROOT_NAME  @"Client-side CGSSurface-Above Root"
#define SURFACE_LAYER_NAME @"kCGSAcceleratedSurfaceType_metalLayer"

@protocol AppleCAContextClass
+ (NSArray *)allContexts;
@end

@protocol AppleCAContext
- (CALayer *)layer;
@end

static bool os_workarounds_enabled;
static pthread_mutex_t cgl_drawable_lock = PTHREAD_MUTEX_INITIALIZER;

static void
os_workarounds_init(void)
{
   os_workarounds_enabled = getenv("APPLEGL_DISABLE_OS_WORKAROUNDS") == NULL;
}

bool
apple_os_workarounds_enabled(void)
{
   static pthread_once_t once = PTHREAD_ONCE_INIT;

   pthread_once(&once, os_workarounds_init);

   return os_workarounds_enabled;
}

void
apple_os_workarounds_cgl_drawable_lock(void)
{
   if (apple_os_workarounds_enabled())
      pthread_mutex_lock(&cgl_drawable_lock);
}

void
apple_os_workarounds_cgl_drawable_unlock(void)
{
   if (apple_os_workarounds_enabled())
      pthread_mutex_unlock(&cgl_drawable_lock);
}

NSSet<CALayer *> *
apple_os_workarounds_copy_surface_layers(void)
{
   NSMutableSet<CALayer *> *layers = [[NSMutableSet alloc] init];
   Class cls;

   if (layers == nil || !apple_os_workarounds_enabled())
      return layers;

   cls = NSClassFromString(@"CAContext");
   if (cls == Nil || ![cls respondsToSelector:@selector(allContexts)])
      return layers;

   /* CALayer returns its internal sublayers array without retaining it, so another thread mutating the layer tree can
    * free it.  Copy sublayers under the transaction lock, and drain the autorelease pool after unlocking.
    */
   @autoreleasepool {
      for (id context in [(Class<AppleCAContextClass>) cls allContexts]) {
         NSArray<CALayer *> *sublayers = nil;

         if (![context respondsToSelector:@selector(layer)])
            continue;

         [CATransaction lock];
         @try {
            CALayer *root = [(id<AppleCAContext>) context layer];

            if ([root.name isEqualToString:SURFACE_ROOT_NAME])
               sublayers = [root.sublayers copy];
         } @finally {
            [CATransaction unlock];
         }

         for (CALayer *layer in sublayers) {
            if ([layer.name isEqualToString:SURFACE_LAYER_NAME])
               [layers addObject:layer];
         }
      }
   }

   return layers;
}
