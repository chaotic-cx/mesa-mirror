/*
 * Copyright (c) 2026 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

/*
 * Workarounds for OS bugs in CGL and in the layers of CGL surfaces.  They do nothing when OS workarounds are disabled,
 * see apple_os_workarounds.h.
 */

#ifndef APPLE_CGL_WORKAROUNDS_H
#define APPLE_CGL_WORKAROUNDS_H

/* rdar://195827011: GLRendererFloat maintains a process-wide drawable list without its own lock.  CGL serializes
 * CGLSetSurface(), CGLSetOffScreen(), and CGLSetPBuffer(), but not CGLUpdateContext(), CGLClearDrawable(), or
 * CGLDestroyContext(), so concurrent calls can corrupt the list even across different contexts.
 *
 * Serialize all CGL and Xplugin calls that attach or release a drawable; these are no-ops when OS workarounds are
 * disabled.  This is a non-recursive leaf lock ordered after the GLX lock, collector_lock, drawable locks, and
 * layer_lock.  While holding it, do not call wrapped apple_cgl/apple_xp_* functions, acquire other AppleGL/GLX locks,
 * or call Xlib.
 *
 * FIXME: Remove the lock on macOS releases that fix rdar://195827011.
 */
void apple_cgl_workarounds_drawable_lock(void);
void apple_cgl_workarounds_drawable_unlock(void);

#ifdef __OBJC__
#import <Foundation/Foundation.h>

@class CALayer;

/* https://github.com/XQuartz/XQuartz/issues/505: SkyLight has no public map from a surface to its layer.  Return a
 * set of all bound surface layers in this process.  Returns an empty set when OS workarounds are disabled or the layer
 * SPI is unavailable, and nil on allocation failure.
 *
 * Holds the CATransaction lock while inspecting each context's root layer and copying its sublayers.  This is a leaf
 * lock ordered after all AppleGL/GLX locks.
 */
NSSet<CALayer *> *apple_cgl_workarounds_copy_surface_layers(void);
#endif

#endif /* APPLE_CGL_WORKAROUNDS_H */
