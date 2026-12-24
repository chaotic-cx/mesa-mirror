/*
 * Copyright (c) 2008 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "apple_cgl.h"
#include "apple_log.h"
#include "apple_cgl_workarounds.h"
#include "apple_os_workarounds.h"
#include "util/os_misc.h"

#ifndef OPENGL_FRAMEWORK_PATH
#define OPENGL_FRAMEWORK_PATH "/System/Library/Frameworks/OpenGL.framework/Versions/A/OpenGL"
#endif

static void *dl_handle = NULL;

struct apple_cgl_api apple_cgl;

/* Unwrapped OpenGL.framework entry points called by the workaround wrappers below. */
static struct apple_cgl_api real_cgl;

static CGLError
workaround_clear_drawable(CGLContextObj ctx)
{
   CGLError error;

   apple_cgl_workarounds_drawable_lock();
   error = real_cgl.clear_drawable(ctx);
   apple_cgl_workarounds_drawable_unlock();

   return error;
}

static CGLError
workaround_destroy_context(CGLContextObj ctx)
{
   CGLError error;

   apple_cgl_workarounds_drawable_lock();
   error = real_cgl.destroy_context(ctx);
   apple_cgl_workarounds_drawable_unlock();

   return error;
}

static CGLError
workaround_set_off_screen(CGLContextObj ctx, GLsizei width, GLsizei height,
                          GLint rowbytes, void *baseaddr)
{
   CGLError error;

   apple_cgl_workarounds_drawable_lock();
   error = real_cgl.set_off_screen(ctx, width, height, rowbytes, baseaddr);
   apple_cgl_workarounds_drawable_unlock();

   return error;
}

static CGLError
workaround_set_pbuffer(CGLContextObj ctx, CGLPBufferObj pbuffer, GLenum face,
                       GLint level, GLint screen)
{
   CGLError error;

   apple_cgl_workarounds_drawable_lock();
   error = real_cgl.set_pbuffer(ctx, pbuffer, face, level, screen);
   apple_cgl_workarounds_drawable_unlock();

   return error;
}

static void *
sym(void *h, const char *name)
{
   void *s;

   s = dlsym(h, name);

   if (NULL == s) {
      fprintf(stderr, "error: %s\n", dlerror());
      abort();
   }

   return s;
}

static void
cgl_init_once(void)
{
   void *h;
   const char *opengl_framework_path;

   opengl_framework_path = os_get_option("OPENGL_FRAMEWORK_PATH");
   if (!opengl_framework_path) {
      opengl_framework_path = OPENGL_FRAMEWORK_PATH;
   }

   (void) dlerror();            /*drain dlerror */
   h = dlopen(opengl_framework_path, RTLD_NOW);

   if (NULL == h) {
      fprintf(stderr, "error: unable to dlopen %s : %s\n",
              opengl_framework_path, dlerror());
      abort();
   }

   dl_handle = h;

   apple_cgl.get_version = sym(h, "CGLGetVersion");

   apple_cgl.get_version(&apple_cgl.version_major, &apple_cgl.version_minor);

   apple_log_info("CGL major %d minor %d", apple_cgl.version_major, apple_cgl.version_minor);

   if (1 != apple_cgl.version_major) {
      fprintf(stderr, "WARNING: the CGL major version has changed!\n"
              "libGL may be incompatible!\n");
   }

   apple_cgl.choose_pixel_format = sym(h, "CGLChoosePixelFormat");
   apple_cgl.destroy_pixel_format = sym(h, "CGLDestroyPixelFormat");

   apple_cgl.clear_drawable = sym(h, "CGLClearDrawable");
   apple_cgl.flush_drawable = sym(h, "CGLFlushDrawable");

   apple_cgl.create_context = sym(h, "CGLCreateContext");
   apple_cgl.destroy_context = sym(h, "CGLDestroyContext");

   apple_cgl.set_current_context = sym(h, "CGLSetCurrentContext");
   apple_cgl.get_current_context = sym(h, "CGLGetCurrentContext");
   apple_cgl.error_string = sym(h, "CGLErrorString");

   apple_cgl.set_parameter = sym(h, "CGLSetParameter");
   apple_cgl.get_parameter = sym(h, "CGLGetParameter");

   apple_cgl.set_off_screen = sym(h, "CGLSetOffScreen");

   apple_cgl.copy_context = sym(h, "CGLCopyContext");

   apple_cgl.create_pbuffer = sym(h, "CGLCreatePBuffer");
   apple_cgl.destroy_pbuffer = sym(h, "CGLDestroyPBuffer");
   apple_cgl.set_pbuffer = sym(h, "CGLSetPBuffer");

   if (apple_os_workarounds_enabled()) {
      real_cgl = apple_cgl;
      apple_cgl.clear_drawable = workaround_clear_drawable;
      apple_cgl.destroy_context = workaround_destroy_context;
      apple_cgl.set_off_screen = workaround_set_off_screen;
      apple_cgl.set_pbuffer = workaround_set_pbuffer;
   }
}

void
apple_cgl_init(void)
{
   static pthread_once_t once = PTHREAD_ONCE_INIT;

   pthread_once(&once, cgl_init_once);
}

void *
apple_cgl_get_dl_handle(void)
{
   apple_cgl_init();
   return dl_handle;
}
