/*
 * Apple OpenGL.framework dispatch table
 *
 * Copyright (c) 2007-2011 Apple Inc.
 * Copyright (c) 2004 Torrey T. Lyons. All Rights Reserved.
 * Copyright (c) 2002 Greg Parker. All Rights Reserved.
 *
 * Portions of this file are copied from Mesa's xf86glx.c,
 * which contains the following copyright:
 *
 * Copyright 1998-1999 Precision Insight, Inc., Cedar Park, Texas.
 * All Rights Reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <pthread.h>

#include "glapi.h"

#include "apple_glapi.h"
#include "apple_cgl.h"

static struct _glapi_table *ogl_framework_api;

static void
create_table_once(void)
{
   ogl_framework_api = _glapi_create_table_from_handle(apple_cgl_get_dl_handle(), "gl");
   assert(ogl_framework_api);
}

struct _glapi_table *
apple_glapi_get_table(void)
{
   static pthread_once_t table_once = PTHREAD_ONCE_INIT;

   pthread_once(&table_once, create_table_once);
   return ogl_framework_api;
}
