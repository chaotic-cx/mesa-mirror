# Copyright © 2017 Jon Turney
# SPDX-License-Identifier: MIT

# library for native GL on macos
files_libappleglx = files(
  'appledri.c',
  'appledri.h',
  'appledristr.h',
  'applegl/apple_glx.c',
  'applegl/apple_glx.h',
  'applegl/apple_glx_context.c',
  'applegl/apple_glx_context.h',
  'applegl/apple_glx_drawable.c',
  'applegl/apple_glx_drawable.h',
  'applegl/apple_glx_glapi.c',
  'applegl/apple_glx_glapi.h',
  'applegl/apple_glx_pbuffer.c',
  'applegl/apple_glx_pixmap.c',
  'applegl/apple_glx_surface.c',
  'applegl/apple_glx_swap_interval.c',
  'applegl/apple_visual.c',
  'applegl/apple_visual.h',
)

dep_appleglx_xplugin = meson.get_compiler('c').find_library('Xplugin')
dep_appleglx_coregraphics = dependency('appleframeworks', modules : ['CoreGraphics'])

libappleglx = static_library(
  'glxapple',
  [files_libappleglx, main_dispatch_h],
  include_directories: [
    inc_mesa, inc_glx, inc_src, inc_include, inc_glapi, inc_gallium, inc_loader,
    include_directories('.', 'applegl'),
  ],
  c_args: ['-DGL_SILENCE_DEPRECATION'],
  dependencies: [idep_apple, dep_xext, dep_appleglx_xplugin, dep_appleglx_coregraphics],
  gnu_symbol_visibility : 'hidden',
  build_by_default: false,
)
