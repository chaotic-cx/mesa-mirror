# Copyright © 2026 Apple Inc.
# SPDX-License-Identifier: MIT

# Shared Apple platform support code, independent of GLX.
# libapple holds process-global locks and singletons; link it into at most one shared library per process
# (promote it to a shared library before linking from multiple co-resident DSOs).
files_libapple = files(
  'apple_log.c',
  'apple_log.h',
  'apple_os_workarounds.c',
  'apple_os_workarounds.h',
)

inc_apple = include_directories('.')
inc_libapple = [inc_apple, inc_include, inc_src]

dep_apple_frameworks = dependency('appleframeworks', modules : ['CoreGraphics', 'Foundation', 'QuartzCore'])
deps_libapple = [idep_mesautil, dep_apple_frameworks]

# apple_glapi.c needs _glapi_create_table_from_handle() from the generated glapi table code.  The CGL loader and the
# workarounds that wrap CGL go with it.
if with_glapi_gentable
  files_libapple += files(
    'apple_cgl.c',
    'apple_cgl.h',
    'apple_cgl_workarounds.h',
    'apple_cgl_workarounds.m',
    'apple_glapi.c',
    'apple_glapi.h',
  )
  inc_libapple += [inc_mesa, inc_glapi]

  # apple_surface_mask and xpcommon are not specific to GLX or X11, and libXplugin also serves Wayland.  They build only
  # for X11 targets for now, because X11 is the only consumer.  They use the CGL workarounds.
  if with_platform_x11
    dep_apple_xplugin = meson.get_compiler('c').find_library('Xplugin', required : with_glx != 'disabled')
    if dep_apple_xplugin.found()
      files_libapple += files(
        'apple_surface_mask.h',
        'apple_surface_mask.m',
        'xp_workarounds.c',
        'xp_workarounds.h',
        'xpcommon.c',
        'xpcommon.h',
      )
      deps_libapple += dep_apple_xplugin
    endif
  endif
endif

libapple = static_library(
  'apple',
  files_libapple,
  include_directories : inc_libapple,
  c_args : ['-DGL_SILENCE_DEPRECATION'],
  objc_args : ['-DGL_SILENCE_DEPRECATION', '-fobjc-arc'],
  dependencies : deps_libapple,
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

idep_apple = declare_dependency(
  include_directories : inc_apple,
  link_with : libapple,
  dependencies : deps_libapple,
)
