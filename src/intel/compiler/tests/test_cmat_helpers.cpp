/*
 * Copyright © 2026 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/intel_nir.h"
#include "intel/dev/intel_device_info.h"

#include <cassert>

#include <gtest/gtest.h>

static struct glsl_cmat_description
make_desc(uint16_t rows, uint16_t cols,
          enum glsl_base_type element_type,
          enum glsl_cmat_use use)
{
   struct glsl_cmat_description d = {};
   d.rows = rows;
   d.cols = cols;
   d.element_type = (uint16_t)element_type;
   d.scope = SCOPE_SUBGROUP;
   d.use = (uint8_t)use;
   return d;
}

static intel_device_info
get_devinfo(const char *platform)
{
   const int pci_id = intel_device_name_to_pci_device_id(platform);
   assert(pci_id > 0);

   intel_device_info devinfo = {};
   ASSERTED const bool ok = intel_get_device_info_from_pci_id(pci_id, &devinfo);
   assert(ok);

   return devinfo;
}

static void
expect_desc_eq(const struct glsl_cmat_description &actual,
               const struct glsl_cmat_description &expected)
{
   EXPECT_EQ(actual.rows, expected.rows);
   EXPECT_EQ(actual.cols, expected.cols);
   EXPECT_EQ(actual.element_type, expected.element_type);
   EXPECT_EQ(actual.scope, expected.scope);
   EXPECT_EQ(actual.use, expected.use);
}

TEST(CmatTileTest, Cases)
{
   struct tile_case {
      const char *name;
      const char *platform;
      unsigned subgroup_size;
      struct glsl_cmat_description in;
      struct glsl_cmat_description expected;
   };

   const tile_case tests[] = {
      {
         "Xe2 A bf16 native",
         "lnl", 16,
         make_desc(8, 16, GLSL_TYPE_BFLOAT16, GLSL_CMAT_USE_A),
         make_desc(8, 16, GLSL_TYPE_BFLOAT16, GLSL_CMAT_USE_A),
      },
      {
         "Xe2 A int8 native",
         "lnl", 16,
         make_desc(8, 32, GLSL_TYPE_INT8, GLSL_CMAT_USE_A),
         make_desc(8, 32, GLSL_TYPE_INT8, GLSL_CMAT_USE_A),
      },
      {
         "Xe2 B bf16 native",
         "lnl", 16,
         make_desc(16, 16, GLSL_TYPE_BFLOAT16, GLSL_CMAT_USE_B),
         make_desc(16, 16, GLSL_TYPE_BFLOAT16, GLSL_CMAT_USE_B),
      },
      {
         "Xe2 B int8 native",
         "lnl", 16,
         make_desc(32, 16, GLSL_TYPE_INT8, GLSL_CMAT_USE_B),
         make_desc(32, 16, GLSL_TYPE_INT8, GLSL_CMAT_USE_B),
      },
      {
         "Xe2 Acc f32 native",
         "lnl", 16,
         make_desc(8, 16, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR),
         make_desc(8, 16, GLSL_TYPE_FLOAT, GLSL_CMAT_USE_ACCUMULATOR),
      },
      {
         "Xe2 Acc fp16 sg32 flexible 16x32",
         "lnl", 32,
         make_desc(16, 32, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_ACCUMULATOR),
         make_desc(8, 16, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_ACCUMULATOR),
      },
      {
         "Xe2 B uint8 sg32 flexible 64x32",
         "lnl", 32,
         make_desc(64, 32, GLSL_TYPE_UINT8, GLSL_CMAT_USE_B),
         make_desc(32, 16, GLSL_TYPE_UINT8, GLSL_CMAT_USE_B),
      },
      {
         "Xe2 A bf16 flexible 32x32",
         "lnl", 16,
         make_desc(32, 32, GLSL_TYPE_BFLOAT16, GLSL_CMAT_USE_A),
         make_desc(8, 16, GLSL_TYPE_BFLOAT16, GLSL_CMAT_USE_A),
      },
      {
         "Pre-Xe2 A fp16 sg16",
         "dg2", 16,
         make_desc(16, 16, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A),
         make_desc(8, 16, GLSL_TYPE_FLOAT16, GLSL_CMAT_USE_A),
      },
      {
         "Pre-Xe2 B bf16 native",
         "dg2", 8,
         make_desc(16, 8, GLSL_TYPE_BFLOAT16, GLSL_CMAT_USE_B),
         make_desc(16, 8, GLSL_TYPE_BFLOAT16, GLSL_CMAT_USE_B),
      },
      {
         "Pre-Xe2 B int8 native",
         "dg2", 8,
         make_desc(32, 8, GLSL_TYPE_INT8, GLSL_CMAT_USE_B),
         make_desc(32, 8, GLSL_TYPE_INT8, GLSL_CMAT_USE_B),
      },
      {
         "Pre-Xe2 Acc uint32 sg32 flexible 16x16",
         "dg2", 32,
         make_desc(16, 16, GLSL_TYPE_UINT, GLSL_CMAT_USE_ACCUMULATOR),
         make_desc(8, 8, GLSL_TYPE_UINT, GLSL_CMAT_USE_ACCUMULATOR),
      },
   };

   for (const auto &t : tests) {
      SCOPED_TRACE(t.name);

      intel_device_info devinfo = get_devinfo(t.platform);
      struct glsl_cmat_description out = intel_nir_cmat_tile(
         &devinfo, t.in, t.subgroup_size);
      expect_desc_eq(out, t.expected);
   }
}
