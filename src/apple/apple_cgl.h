/*
 * Copyright (c) 2008, 2009 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef APPLE_CGL_H
#define APPLE_CGL_H

#include <stdio.h>
#include <OpenGL/CGLCurrent.h>
#include <OpenGL/CGLTypes.h>
#include <OpenGL/OpenGL.h>

/* For GLint and GLsizei on Tiger */
#include <OpenGL/gl.h>

struct apple_cgl_api
{
     GLint version_major, version_minor;
     void (*get_version) (GLint * version_major, GLint * version_minor);

     CGLError(*choose_pixel_format) (const CGLPixelFormatAttribute * attribs,
                                     CGLPixelFormatObj * pix, GLint * npix);
     CGLError(*destroy_pixel_format) (CGLPixelFormatObj pix);

     CGLError(*clear_drawable) (CGLContextObj ctx);
     CGLError(*flush_drawable) (CGLContextObj ctx);

     CGLError(*create_context) (CGLPixelFormatObj pix, CGLContextObj share,
                                CGLContextObj * ctx);
     CGLError(*destroy_context) (CGLContextObj pix);

     CGLError(*set_current_context) (CGLContextObj ctx);
     CGLContextObj(*get_current_context) (void);
     const char *(*error_string) (CGLError error);

     CGLError(*set_parameter) (CGLContextObj ctx, CGLContextParameter pname,
                               const GLint * params);
     CGLError(*get_parameter) (CGLContextObj ctx, CGLContextParameter pname,
                               GLint * params);

     CGLError(*set_off_screen) (CGLContextObj ctx,
                                GLsizei width, GLsizei height, GLint rowbytes,
                                void *baseaddr);

     CGLError(*copy_context) (CGLContextObj src, CGLContextObj dst,
                              GLbitfield mask);

     CGLError(*create_pbuffer) (GLsizei width,
                                GLsizei height,
                                GLenum target,
                                GLenum internalFormat,
                                GLint max_level, CGLPBufferObj * pbuffer);

     CGLError(*destroy_pbuffer) (CGLPBufferObj pbuffer);

     CGLError(*set_pbuffer) (CGLContextObj ctx,
                             CGLPBufferObj pbuffer,
                             GLenum face, GLint level, GLint screen);
};

extern struct apple_cgl_api apple_cgl;

extern void apple_cgl_init(void);

extern void *apple_cgl_get_dl_handle(void);

#endif
