/*
 * Copyright (c) 2011 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef APPLE_XGL_API_H

void __applegl_glReadPixels(GLint x, GLint y, GLsizei width, GLsizei height,
                            GLenum format, GLenum type, void *pixels);
void __applegl_glCopyPixels(GLint x, GLint y, GLsizei width, GLsizei height, GLenum type);
void __applegl_glDrawBuffer(GLenum mode);
void __applegl_glDrawBuffers(GLsizei n, const GLenum * bufs);

void __applegl_glViewport(GLint x, GLint y, GLsizei width, GLsizei height);

#endif
