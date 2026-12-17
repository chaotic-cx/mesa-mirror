/*
 * Copyright (c) 2008, 2009 Apple Inc.
 * SPDX-License-Identifier: MIT
 */
#ifndef APPLE_GLX_CONTEXT_H
#define APPLE_GLX_CONTEXT_H

/* <rdar://problem/6953344> */
#define glTexImage1D glTexImage1D_OSX
#define glTexImage2D glTexImage2D_OSX
#define glTexImage3D glTexImage3D_OSX
#include <OpenGL/CGLTypes.h>
#include <OpenGL/CGLContext.h>
#undef glTexImage1D
#undef glTexImage2D
#undef glTexImage3D

#include <stdatomic.h>
#include <stdbool.h>
#include <X11/Xlib.h>
#include <GL/glx.h>
#define XP_NO_X_HEADERS
#include <Xplugin.h>
#undef XP_NO_X_HEADERS

#include "apple_glx_drawable.h"

struct apple_glx_context
{
   CGLContextObj context_obj;
   CGLPixelFormatObj pixel_format_obj;
   struct apple_glx_drawable *drawable;
   int screen;
   bool double_buffered;
   bool uses_stereo;
   atomic_bool need_update;
   /* Cached surface uid for drawable, so the notify handler never dereferences drawable.  Set up when the
    * context is created.  After that, set_drawable() writes it and the notify handler reads it, both under the context
    * list lock.
    */
   bool has_surface_uid;
   unsigned int surface_uid;
   bool is_current;             /* True if the context is current in some thread. */
   bool made_current;           /* True if the context has ever been made current. */

   /* Requested GLX_CONTEXT_PROFILE_MASK_ARB, for glXQueryContext introspection. */
   int profile_mask;

   /*
    * last_surface is set by the pending_destroy code handler for a drawable.
    * Due to a CG difference, we have to recreate a surface if the window
    * is unmapped and mapped again.
    */
   Window last_surface_window;
   struct apple_glx_context *previous, *next;
};

bool apple_glx_create_context(void **ptr, Display * dpy, int screen,
                              const void *mode, void *sharedContext,
                              int major_version, int minor_version,
                              int profile_mask, int flags,
                              int *errorptr, bool * x11errorptr);
void apple_glx_destroy_context(void **ptr, Display * dpy);

bool apple_glx_make_current_context(Display * dpy, void *oldptr, void *ptr,
                                    GLXDrawable drawable);
bool apple_glx_is_current_drawable(Display * dpy, void *ptr,
                                   GLXDrawable drawable);

bool apple_glx_copy_context(void *currentptr, void *srcptr, void *destptr,
                            unsigned long mask, int *errorptr,
                            bool * x11errorptr);

int apple_glx_context_surface_changed(unsigned int uid);

void apple_glx_context_update(Display * dpy, void *ptr);
void apple_glx_context_apply_update(void *ptr);

bool apple_glx_context_uses_stereo(void *ptr);

/* CGL truncates kCGLCPSwapInterval to 8 bits: 256 reads back as 0 and
 * disables vsync, and -1 reads back as 255.  This is the largest
 * interval it actually honors.
 */
#define APPLE_GLX_MAX_SWAP_INTERVAL 255

bool apple_glx_context_set_swap_interval(void *ptr, int interval);
bool apple_glx_context_get_swap_interval(void *ptr, int *interval);

/* Defined in apple_glx_swap_interval.c. */
struct glx_context *apple_glx_get_current_context(void);
int apple_glx_set_swap_interval(struct glx_context *gc, int interval);
int apple_glx_get_swap_interval(struct glx_context *gc);
void apple_glx_swap_interval_ext(Display *dpy, GLXDrawable drawable, int interval);

#endif /*APPLE_GLX_CONTEXT_H */
