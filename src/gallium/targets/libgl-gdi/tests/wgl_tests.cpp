/*
 * Copyright © Microsoft Corporation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice (including the next
 * paragraph) shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#include <cstdlib>
#include <cstring>

#include <gtest/gtest.h>

#include <windows.h>
#include <unknwn.h>
#include <GL/gl.h>

#include "util/os_misc.h"

#undef GetMessage

class window
{
public:
   window(UINT width = 64, UINT height = 64, int pixel_format = 0);
   ~window();

   HWND get_hwnd() const { return _window; };
   HDC get_hdc() const { return _hdc; };
   bool valid() const { return _window && _hdc && _hglrc; }
   void show() {
      ShowWindow(_window, SW_SHOW);
   }

   void recreate_attribs(const int *attribList);

private:
   HWND _window = nullptr;
   HDC _hdc = nullptr;
   HGLRC _hglrc = nullptr;
};

window::window(uint32_t width, uint32_t height, int pixel_format)
{
   _window = CreateWindowW(
      L"STATIC",
      L"OpenGLTestWindow",
      WS_OVERLAPPEDWINDOW,
      0,
      0,
      width,
      height,
      NULL,
      NULL,
      NULL,
      NULL
   );

   if (_window == nullptr)
      return;

   _hdc = ::GetDC(_window);

   os_set_option("D3D12_DEBUG", "singleton,debuglayer", true);

   PIXELFORMATDESCRIPTOR pfd = {
       sizeof(PIXELFORMATDESCRIPTOR),  /* size */
       1,                              /* version */
       PFD_SUPPORT_OPENGL |
       PFD_DRAW_TO_WINDOW |
       PFD_DOUBLEBUFFER,               /* support double-buffering */
       PFD_TYPE_RGBA,                  /* color type */
       32,                             /* preferred color depth */
       0, 0, 0, 0, 0, 0,               /* color bits (ignored) */
       0,                              /* no alpha buffer */
       0,                              /* alpha bits (ignored) */
       0,                              /* no accumulation buffer */
       0, 0, 0, 0,                     /* accum bits (ignored) */
       32,                             /* depth buffer */
       0,                              /* no stencil buffer */
       0,                              /* no auxiliary buffers */
       PFD_MAIN_PLANE,                 /* main layer */
       0,                              /* reserved */
       0, 0, 0,                        /* no layer, visible, damage masks */
   };
   if (pixel_format == 0) {
      pixel_format = ChoosePixelFormat(_hdc, &pfd);
      if (pixel_format == 0)
         return;
   } else if (!DescribePixelFormat(_hdc, pixel_format, sizeof(pfd), &pfd)) {
      return;
   }
   if (!SetPixelFormat(_hdc, pixel_format, &pfd))
      return;

   _hglrc = wglCreateContext(_hdc);
   if (!_hglrc)
      return;

   wglMakeCurrent(_hdc, _hglrc);
}

void window::recreate_attribs(const int *attribs)
{
   using pwglCreateContextAttribsARB = HGLRC(WINAPI*)(HDC, HGLRC, const int *);
   auto wglCreateContextAttribsARB = (pwglCreateContextAttribsARB)wglGetProcAddress("wglCreateContextAttribsARB");
   if (!wglCreateContextAttribsARB)
      GTEST_FAIL() << "failed to get wglCreateContextAttribsARB";

   wglMakeCurrent(nullptr, nullptr);
   wglDeleteContext(_hglrc);
   _hglrc = wglCreateContextAttribsARB(_hdc, nullptr, attribs);
   if (!_hglrc)
      return;

   wglMakeCurrent(_hdc, _hglrc);
}

window::~window()
{
   if (_hglrc) {
      wglMakeCurrent(NULL, NULL);
      wglDeleteContext(_hglrc);
   }
   if (_hdc)
      ReleaseDC(_window, _hdc);
   if (_window)
      DestroyWindow(_window);
}

TEST(wgl, basic_create)
{
   window wnd;
   ASSERT_TRUE(wnd.valid());

   const char *version = (const char *)glGetString(GL_VERSION);
   ASSERT_NE(strstr(version, "Mesa"), nullptr);
}

#ifndef WGL_CONTEXT_MAJOR_VERSION_ARB
#define WGL_CONTEXT_MAJOR_VERSION_ARB               0x2091
#endif
#ifndef WGL_CONTEXT_MINOR_VERSION_ARB
#define WGL_CONTEXT_MINOR_VERSION_ARB               0x2092
#endif
#ifndef WGL_CONTEXT_FLAGS_ARB
#define WGL_CONTEXT_FLAGS_ARB                       0x2094
#endif
#ifndef WGL_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB
#define WGL_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB      0x00000002
#endif
#ifndef WGL_CONTEXT_PROFILE_MASK_ARB
#define WGL_CONTEXT_PROFILE_MASK_ARB                0x9126
#endif
#ifndef WGL_CONTEXT_CORE_PROFILE_BIT_ARB
#define WGL_CONTEXT_CORE_PROFILE_BIT_ARB            0x00000001
#endif
#ifndef WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB
#define WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB   0x00000002
#endif
#ifndef GL_MAJOR_VERSION
#define GL_MAJOR_VERSION                            0x821B
#endif
#ifndef GL_MINOR_VERSION
#define GL_MINOR_VERSION                            0x821C
#endif
#ifndef GL_NUM_EXTENSIONS
#define GL_NUM_EXTENSIONS                           0x821D
#endif
#ifndef GL_CONTEXT_FLAGS
#define GL_CONTEXT_FLAGS                            0x821E
#endif
#ifndef GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT
#define GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT      0x00000001
#endif
#ifndef GL_CONTEXT_PROFILE_MASK
#define GL_CONTEXT_PROFILE_MASK                     0x9126
#endif
#ifndef GL_CONTEXT_CORE_PROFILE_BIT
#define GL_CONTEXT_CORE_PROFILE_BIT                 0x00000001
#endif
#ifndef GL_CONTEXT_COMPATIBILITY_PROFILE_BIT
#define GL_CONTEXT_COMPATIBILITY_PROFILE_BIT        0x00000002
#endif

static bool
has_gl_extension(const char *ext)
{
   using pglGetStringi = const GLubyte *(APIENTRY *)(GLenum, GLuint);
   auto glGetStringi = (pglGetStringi)wglGetProcAddress("glGetStringi");
   if (!glGetStringi)
      return false;

   GLint num_exts = 0;
   glGetIntegerv(GL_NUM_EXTENSIONS, &num_exts);
   for (GLint i = 0; i < num_exts; ++i) {
      const char *name = (const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i);
      if (name && strcmp(name, ext) == 0)
         return true;
   }
   return false;
}

TEST(wgl, forward_compatible_profile)
{
   struct {
      int attribs[10];
      bool expect_fc;
      bool expect_core;
   } cases[] = {
      {
         {
            WGL_CONTEXT_MAJOR_VERSION_ARB, 3,
            WGL_CONTEXT_MINOR_VERSION_ARB, 1,
            WGL_CONTEXT_FLAGS_ARB, WGL_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB,
            0,
         },
         true,
         true,
      },
      {
         {
            WGL_CONTEXT_MAJOR_VERSION_ARB, 3,
            WGL_CONTEXT_MINOR_VERSION_ARB, 1,
            WGL_CONTEXT_FLAGS_ARB, WGL_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB,
            WGL_CONTEXT_PROFILE_MASK_ARB, WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB,
            0,
         },
         true,
         true,
      },
      {
         {
            WGL_CONTEXT_MAJOR_VERSION_ARB, 3,
            WGL_CONTEXT_MINOR_VERSION_ARB, 0,
            WGL_CONTEXT_FLAGS_ARB, WGL_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB,
            0,
         },
         true,
         true,
      },
      {
         {
            WGL_CONTEXT_MAJOR_VERSION_ARB, 3,
            WGL_CONTEXT_MINOR_VERSION_ARB, 1,
            0,
         },
         false,
         false,
      },
      {
         {
            WGL_CONTEXT_MAJOR_VERSION_ARB, 3,
            WGL_CONTEXT_MINOR_VERSION_ARB, 2,
            WGL_CONTEXT_FLAGS_ARB, WGL_CONTEXT_FORWARD_COMPATIBLE_BIT_ARB,
            WGL_CONTEXT_PROFILE_MASK_ARB, WGL_CONTEXT_COMPATIBILITY_PROFILE_BIT_ARB,
            0,
         },
         true,
         false,
      },
   };

   window wnd;
   ASSERT_TRUE(wnd.valid());

   for (const auto &c : cases) {
      wnd.recreate_attribs(c.attribs);
      ASSERT_TRUE(wnd.valid());

      GLint major = 0, minor = 0, flags = 0;
      glGetIntegerv(GL_MAJOR_VERSION, &major);
      glGetIntegerv(GL_MINOR_VERSION, &minor);
      glGetIntegerv(GL_CONTEXT_FLAGS, &flags);
      EXPECT_EQ(glGetError(), (GLenum)GL_NO_ERROR);

      EXPECT_EQ((flags & GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT) != 0, c.expect_fc);
      EXPECT_EQ(has_gl_extension("GL_ARB_compatibility"), !c.expect_core);
      if (major * 10 + minor >= 32) {
         GLint profile = 0;
         glGetIntegerv(GL_CONTEXT_PROFILE_MASK, &profile);
         EXPECT_EQ(glGetError(), (GLenum)GL_NO_ERROR);
         EXPECT_EQ(profile, c.expect_core ? GL_CONTEXT_CORE_PROFILE_BIT
                                          : GL_CONTEXT_COMPATIBILITY_PROFILE_BIT);
      }
   }
}

static bool
has_wgl_extension(const char *exts, const char *name)
{
   if (!exts)
      return false;
   const size_t len = strlen(name);
   const char *p = exts;
   while ((p = strstr(p, name)) != nullptr) {
      if ((p == exts || p[-1] == ' ') && (p[len] == '\0' || p[len] == ' '))
         return true;
      p += len;
   }
   return false;
}

#define WGL_NUMBER_PIXEL_FORMATS_ARB      0x2000
#define WGL_DRAW_TO_WINDOW_ARB            0x2001
#define WGL_DOUBLE_BUFFER_ARB             0x2011
#define WGL_PIXEL_TYPE_ARB                0x2013
#define WGL_RED_BITS_ARB                  0x2015
#define WGL_GREEN_BITS_ARB                0x2017
#define WGL_BLUE_BITS_ARB                 0x2019
#define WGL_ALPHA_BITS_ARB                0x201B
#define WGL_TYPE_RGBA_ARB                 0x202B
#define WGL_SAMPLES_ARB                   0x2042
#define WGL_TYPE_RGBA_FLOAT_ARB           0x21A0
#define WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB  0x20A9
#define GL_FRAMEBUFFER                    0x8D40
#define GL_FRAMEBUFFER_SRGB               0x8DB9
#define GL_FRAMEBUFFER_SRGB_CAPABLE_EXT   0x8DBA
#define GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING 0x8210
#define GL_SRGB                           0x8C40

TEST(wgl, framebuffer_srgb)
{
   int srgb_pf = 0;
   int non_srgb_pf = 0;

   {
      window wnd;
      ASSERT_TRUE(wnd.valid());
      HDC hdc = wnd.get_hdc();

      using pwglGetExtensionsStringARB = const char *(WINAPI *)(HDC);
      using pwglGetExtensionsStringEXT = const char *(WINAPI *)(void);
      using pwglGetPixelFormatAttribivARB = BOOL(WINAPI *)(HDC, int, int, UINT, const int *, int *);
      using pwglGetPixelFormatAttribfvARB = BOOL(WINAPI *)(HDC, int, int, UINT, const int *, FLOAT *);
      using pwglChoosePixelFormatARB = BOOL(WINAPI *)(HDC, const int *, const FLOAT *, UINT, int *, UINT *);

      auto wglGetExtensionsStringARB =
         (pwglGetExtensionsStringARB)wglGetProcAddress("wglGetExtensionsStringARB");
      auto wglGetExtensionsStringEXT =
         (pwglGetExtensionsStringEXT)wglGetProcAddress("wglGetExtensionsStringEXT");
      auto wglGetPixelFormatAttribivARB =
         (pwglGetPixelFormatAttribivARB)wglGetProcAddress("wglGetPixelFormatAttribivARB");
      auto wglGetPixelFormatAttribfvARB =
         (pwglGetPixelFormatAttribfvARB)wglGetProcAddress("wglGetPixelFormatAttribfvARB");
      auto wglChoosePixelFormatARB =
         (pwglChoosePixelFormatARB)wglGetProcAddress("wglChoosePixelFormatARB");

      ASSERT_NE(wglGetExtensionsStringARB, nullptr);
      ASSERT_NE(wglGetExtensionsStringEXT, nullptr);
      ASSERT_NE(wglGetPixelFormatAttribivARB, nullptr);
      ASSERT_NE(wglGetPixelFormatAttribfvARB, nullptr);
      ASSERT_NE(wglChoosePixelFormatARB, nullptr);

      EXPECT_EQ(wglGetExtensionsStringARB(nullptr), nullptr);
      const char *ext_arb = wglGetExtensionsStringARB(hdc);
      const char *ext_ext = wglGetExtensionsStringEXT();
      const char *gl_exts = (const char *)glGetString(GL_EXTENSIONS);
      if (!has_wgl_extension(gl_exts, "GL_EXT_framebuffer_sRGB")) {
         EXPECT_FALSE(has_wgl_extension(ext_arb, "WGL_ARB_framebuffer_sRGB"));
         EXPECT_FALSE(has_wgl_extension(ext_arb, "WGL_EXT_framebuffer_sRGB"));
         EXPECT_FALSE(has_wgl_extension(ext_ext, "WGL_ARB_framebuffer_sRGB"));
         EXPECT_FALSE(has_wgl_extension(ext_ext, "WGL_EXT_framebuffer_sRGB"));
         GTEST_SKIP() << "Driver does not support GL_EXT_framebuffer_sRGB";
      }

      EXPECT_TRUE(has_wgl_extension(ext_arb, "WGL_ARB_framebuffer_sRGB"));
      EXPECT_TRUE(has_wgl_extension(ext_arb, "WGL_EXT_framebuffer_sRGB"));
      EXPECT_TRUE(has_wgl_extension(ext_ext, "WGL_ARB_framebuffer_sRGB"));
      EXPECT_TRUE(has_wgl_extension(ext_ext, "WGL_EXT_framebuffer_sRGB"));

      const int num_attr = WGL_NUMBER_PIXEL_FORMATS_ARB;
      int num_formats = 0;
      ASSERT_TRUE(wglGetPixelFormatAttribivARB(hdc, 0, 0, 1, &num_attr, &num_formats));
      ASSERT_GT(num_formats, 0);

      const int srgb_attr = WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB;
      int srgb_val = -1;
      EXPECT_FALSE(wglGetPixelFormatAttribivARB(hdc, 0, 0, 1, &srgb_attr, &srgb_val));
      EXPECT_FALSE(wglGetPixelFormatAttribivARB(hdc, num_formats + 1, 0, 1, &srgb_attr, &srgb_val));
      EXPECT_FALSE(wglGetPixelFormatAttribivARB(hdc, 1, 1, 1, &srgb_attr, &srgb_val));

      int srgb_count = 0;
      for (int i = 1; i <= num_formats; ++i) {
         const int attrs[] = {
            WGL_PIXEL_TYPE_ARB,
            WGL_RED_BITS_ARB,
            WGL_GREEN_BITS_ARB,
            WGL_BLUE_BITS_ARB,
            WGL_DRAW_TO_WINDOW_ARB,
            WGL_DOUBLE_BUFFER_ARB,
            WGL_SAMPLES_ARB,
            WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB,
         };
         int vals[8] = {};
         FLOAT fval = -1.0f;
         ASSERT_TRUE(wglGetPixelFormatAttribivARB(hdc, i, 0, 8, attrs, vals));
         ASSERT_TRUE(wglGetPixelFormatAttribfvARB(hdc, i, 0, 1, &srgb_attr, &fval));
         EXPECT_TRUE(vals[7] == 0 || vals[7] == 1);
         EXPECT_FLOAT_EQ(fval, (FLOAT)vals[7]);
         if (vals[0] == WGL_TYPE_RGBA_ARB && vals[1] == 8 && vals[2] == 8 && vals[3] == 8) {
            if (vals[4] == 1 && vals[6] == 0)
               EXPECT_EQ(vals[7], 1);
            if (vals[7] == 1)
               ++srgb_count;
         } else {
            EXPECT_EQ(vals[7], 0);
            if (non_srgb_pf == 0 && vals[0] == WGL_TYPE_RGBA_ARB &&
                vals[4] == 1 && vals[5] == 1 && vals[6] == 0)
               non_srgb_pf = i;
         }
      }
      ASSERT_GT(srgb_count, 0);

      int formats[32] = {};
      UINT count = 0;
      const int req_srgb[] = {
         WGL_DRAW_TO_WINDOW_ARB, GL_TRUE,
         WGL_DOUBLE_BUFFER_ARB, GL_TRUE,
         WGL_ALPHA_BITS_ARB, 8,
         WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB, GL_TRUE,
         0,
      };
      ASSERT_TRUE(wglChoosePixelFormatARB(hdc, req_srgb, nullptr, 32, formats, &count));
      ASSERT_GT(count, 0u);
      for (UINT i = 0; i < count; ++i) {
         ASSERT_TRUE(wglGetPixelFormatAttribivARB(hdc, formats[i], 0, 1, &srgb_attr, &srgb_val));
         EXPECT_EQ(srgb_val, 1);
      }
      srgb_pf = formats[0];

      const FLOAT freq_srgb[] = {
         (FLOAT)WGL_DRAW_TO_WINDOW_ARB, 1.0f,
         (FLOAT)WGL_DOUBLE_BUFFER_ARB, 1.0f,
         (FLOAT)WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB, 1.0f,
         0.0f,
      };
      count = 0;
      ASSERT_TRUE(wglChoosePixelFormatARB(hdc, nullptr, freq_srgb, 32, formats, &count));
      ASSERT_GT(count, 0u);
      ASSERT_TRUE(wglGetPixelFormatAttribivARB(hdc, formats[0], 0, 1, &srgb_attr, &srgb_val));
      EXPECT_EQ(srgb_val, 1);

      const int req_false[] = {
         WGL_DRAW_TO_WINDOW_ARB, GL_TRUE,
         WGL_PIXEL_TYPE_ARB, WGL_TYPE_RGBA_ARB,
         WGL_RED_BITS_ARB, 8,
         WGL_ALPHA_BITS_ARB, 8,
         WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB, GL_FALSE,
         0,
      };
      count = 0;
      ASSERT_TRUE(wglChoosePixelFormatARB(hdc, req_false, nullptr, 32, formats, &count));
      ASSERT_GT(count, 0u);
      const int bits_attrs[] = { WGL_RED_BITS_ARB, WGL_ALPHA_BITS_ARB };
      int bits_vals[2] = {};
      ASSERT_TRUE(wglGetPixelFormatAttribivARB(hdc, formats[0], 0, 2, bits_attrs, bits_vals));
      EXPECT_EQ(bits_vals[0], 8);
      EXPECT_EQ(bits_vals[1], 8);

      const int req_float_srgb[] = {
         WGL_PIXEL_TYPE_ARB, WGL_TYPE_RGBA_FLOAT_ARB,
         WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB, GL_TRUE,
         0,
      };
      count = 0;
      ASSERT_TRUE(wglChoosePixelFormatARB(hdc, req_float_srgb, nullptr, 32, formats, &count));
      EXPECT_EQ(count, 0u);

      const int req_invalid[] = {
         WGL_FRAMEBUFFER_SRGB_CAPABLE_ARB, 2,
         0,
      };
      count = 0;
      ASSERT_TRUE(wglChoosePixelFormatARB(hdc, req_invalid, nullptr, 32, formats, &count));
      EXPECT_EQ(count, 0u);
   }

   ASSERT_GT(srgb_pf, 0);
   {
      window srgb_wnd(64, 64, srgb_pf);
      ASSERT_TRUE(srgb_wnd.valid());

      GLint capable = 0;
      glGetIntegerv(GL_FRAMEBUFFER_SRGB_CAPABLE_EXT, &capable);
      EXPECT_EQ(capable, GL_TRUE);

      using pglGetFramebufferAttachmentParameteriv = void(APIENTRY *)(GLenum, GLenum, GLenum, GLint *);
      auto glGetFramebufferAttachmentParameteriv =
         (pglGetFramebufferAttachmentParameteriv)wglGetProcAddress("glGetFramebufferAttachmentParameteriv");
      if (glGetFramebufferAttachmentParameteriv) {
         GLint encoding = 0;
         glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_BACK_LEFT,
                                               GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING, &encoding);
         EXPECT_EQ(encoding, GL_SRGB);
      }

      EXPECT_FALSE(glIsEnabled(GL_FRAMEBUFFER_SRGB));

      unsigned char px[4] = {};
      glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
      glClear(GL_COLOR_BUFFER_BIT);
      glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
      EXPECT_LE(std::abs((int)px[0] - 26), 2);

      glEnable(GL_FRAMEBUFFER_SRGB);
      glClear(GL_COLOR_BUFFER_BIT);
      glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
      EXPECT_LE(std::abs((int)px[0] - 89), 2);
   }

   if (non_srgb_pf > 0) {
      window linear_wnd(64, 64, non_srgb_pf);
      ASSERT_TRUE(linear_wnd.valid());

      GLint capable = -1;
      glGetIntegerv(GL_FRAMEBUFFER_SRGB_CAPABLE_EXT, &capable);
      EXPECT_EQ(capable, GL_FALSE);

      using pglGetFramebufferAttachmentParameteriv = void(APIENTRY *)(GLenum, GLenum, GLenum, GLint *);
      auto glGetFramebufferAttachmentParameteriv =
         (pglGetFramebufferAttachmentParameteriv)wglGetProcAddress("glGetFramebufferAttachmentParameteriv");
      if (glGetFramebufferAttachmentParameteriv) {
         GLint encoding = 0;
         glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_BACK_LEFT,
                                               GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING, &encoding);
         EXPECT_EQ(encoding, GL_LINEAR);
      }

      unsigned char px[4] = {};
      glEnable(GL_FRAMEBUFFER_SRGB);
      glClearColor(0.1f, 0.1f, 0.1f, 1.0f);
      glClear(GL_COLOR_BUFFER_BIT);
      glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
      EXPECT_LE(std::abs((int)px[0] - 26), 2);
   }
}

#ifdef GALLIUM_D3D12
/* Fixture for tests for the d3d12 backend. Will be skipped if
 * the environment isn't set up to run them.
 */
#include <directx/d3d12.h>
#include <dxguids/dxguids.h>
#include <wrl/client.h>
#include <memory>
using Microsoft::WRL::ComPtr;

class d3d12 : public ::testing::Test
{
   void SetUp() override;
};

void d3d12::SetUp()
{
   window wnd;
   ASSERT_TRUE(wnd.valid());

   const char *renderer = (const char *)glGetString(GL_RENDERER);
   if (!strstr(renderer, "D3D12"))
      GTEST_SKIP();
}

static bool
info_queue_has_swapchain(ID3D12DebugDevice *debug_device, ID3D12InfoQueue *info_queue)
{
   info_queue->PushEmptyStorageFilter();

   debug_device->ReportLiveDeviceObjects(D3D12_RLDO_DETAIL);

   uint32_t num_messages = info_queue->GetNumStoredMessages();
   for (uint32_t i = 0; i < num_messages; ++i) {
      SIZE_T message_size = 0;
      info_queue->GetMessage(i, nullptr, &message_size);
      EXPECT_GT(message_size, 0);

      std::unique_ptr<byte[]> message_bytes(new byte[message_size]);
      D3D12_MESSAGE *message = (D3D12_MESSAGE *)message_bytes.get();
      info_queue->GetMessage(i, message, &message_size);

      if (strstr(message->pDescription, "SwapChain")) {
         info_queue->ClearStoredMessages();
         info_queue->PopStorageFilter();
         return true;
      }
   }
   info_queue->ClearStoredMessages();
   info_queue->PopStorageFilter();
   return false;
}

TEST_F(d3d12, swapchain_cleanup)
{
   ComPtr<ID3D12InfoQueue> info_queue;
   ComPtr<ID3D12DebugDevice> debug_device;
   if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&info_queue))) ||
       FAILED(info_queue.As(&debug_device)))
      GTEST_SKIP();

   ASSERT_FALSE(info_queue_has_swapchain(debug_device.Get(), info_queue.Get()));

   {
      window wnd;
      wnd.show();
      glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
      glClear(GL_COLOR_BUFFER_BIT);
      SwapBuffers(wnd.get_hdc());

      ASSERT_TRUE(info_queue_has_swapchain(debug_device.Get(), info_queue.Get()));
   }

   ASSERT_FALSE(info_queue_has_swapchain(debug_device.Get(), info_queue.Get()));
}

#define WGL_CONTEXT_RESET_NOTIFICATION_STRATEGY_ARB 0x8256
#define WGL_LOSE_CONTEXT_ON_RESET_ARB               0x8252
using pglGetGraphicsResetStatusARB = GLenum(APIENTRY*)();
TEST_F(d3d12, context_reset)
{
   ComPtr<ID3D12Device5> device;
   if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
      GTEST_SKIP();

   const int attribs[] = { WGL_CONTEXT_RESET_NOTIFICATION_STRATEGY_ARB, WGL_LOSE_CONTEXT_ON_RESET_ARB, 0 };

   {
      window wnd;
      wnd.recreate_attribs(attribs);
      EXPECT_TRUE(wnd.valid());

      wnd.show();
      glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
      glClear(GL_COLOR_BUFFER_BIT);
      SwapBuffers(wnd.get_hdc());

      auto glGetGraphicsResetStatusARB = (pglGetGraphicsResetStatusARB)wglGetProcAddress("glGetGraphicsResetStatusARB");
      if (!glGetGraphicsResetStatusARB)
         GTEST_FAIL() << "Couldn't get reset function";

      EXPECT_EQ(glGetGraphicsResetStatusARB(), NO_ERROR);

      device->RemoveDevice();
      device.Reset();

      EXPECT_NE(glGetGraphicsResetStatusARB(), NO_ERROR);
   }

   {
      window wnd;
      EXPECT_TRUE(wnd.valid());

      wnd.recreate_attribs(attribs);
      EXPECT_TRUE(wnd.valid());

      wnd.show();
      auto glGetGraphicsResetStatusARB = (pglGetGraphicsResetStatusARB)wglGetProcAddress("glGetGraphicsResetStatusARB");
      EXPECT_EQ(glGetGraphicsResetStatusARB(), NO_ERROR);

      glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
      glClear(GL_COLOR_BUFFER_BIT);
      SwapBuffers(wnd.get_hdc());
   }
}
#endif
