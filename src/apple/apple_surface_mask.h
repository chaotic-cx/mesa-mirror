/*
 * Copyright (c) 2026 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef APPLE_SURFACE_MASK_H
#define APPLE_SURFACE_MASK_H

#include <stdbool.h>

/* Workaround for a macOS 26 bug.  See https://github.com/XQuartz/XQuartz/issues/505
 *
 * SkyLight on macOS 26 and later does not apply the shape of an OpenGL surface to its layer, so the surface covers the
 * X11 children of its window.  The layer is in this process, so libGL masks it with the visible region that the X
 * server sends.
 */

/* Called when the surface shape of a surface must be requested again from its server.  It runs on an internal queue or
 * a GL thread, without Xlib locks held.  It must not take locks or call apple_surface_mask_*.
 */
typedef void (*apple_surface_mask_resend_fn)(void);

/* Enable surface masking on macOS releases that need it and return true; otherwise the other functions are no-ops. */
bool apple_surface_mask_enable(void);

/* Create the entry of a new surface.  request_resend is the callback of its owner and can be NULL.  Each surface keeps
 * its own callback, so clients that use different servers need not share one.
 */
void apple_surface_mask_register(unsigned int uid, apple_surface_mask_resend_fn request_resend);

/* Keep the visible region of a surface and mask its layer.  nboxes is -1 for an unknown region.  Return false when
 * the region was not kept.
 */
bool apple_surface_mask_set_shape(unsigned int uid, unsigned int width, unsigned int height, int nboxes,
                                  const short *boxes);

/* Remove the entry and the pending region of a surface. */
void apple_surface_mask_forget(unsigned int uid);

/* Hide or show a surface's layer.  Commits on the calling thread, which may hold the drawable lock.
 * Returns false if no layer is tracked for the surface, or if hidden is true and the tracked layer is stale.
 */
bool apple_surface_mask_set_hidden(unsigned int uid, bool hidden);

/* Put begin before and end after each call that binds a surface, on the same thread.  end finds the layer of the
 * surface and masks it.  No Xlib call can come between them.
 */
void *apple_surface_mask_begin(void);
void apple_surface_mask_end(unsigned int uid, void *token);

#endif
