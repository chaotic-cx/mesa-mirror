/**************************************************************************
 *
 * Copyright 2021-2022 VMware, Inc.
 * All Rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sub license, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
 * IN NO EVENT SHALL VMWARE, INC AND/OR ITS SUPPLIERS BE LIABLE FOR
 * ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 **************************************************************************/

#ifndef SVGA_UREG_H
#define SVGA_UREG_H

#include "VGPU10ShaderTokens.h"

struct svga_ureg_dst {
   unsigned Type            : 8;  /* VGPU10_OPERAND_TYPE */
   unsigned WriteMask       : 4;  /* VGPU10_OPERAND_4_COMPONENT_MASK_ */
   unsigned Indirect        : 1;  /* BOOL */
   unsigned DimIndirect     : 1;  /* BOOL */
   unsigned Dimension       : 1;  /* BOOL */
   unsigned Saturate        : 1;  /* BOOL */
   unsigned Invariant       : 1;  /* BOOL */
   unsigned Precise         : 1;  /* BOOL */
   int      Index           : 16; /* SINT */
   int      IndirectIndex   : 16; /* SINT */
   unsigned IndirectType    : 8;  /* VGPU10_OPERAND_TYPE */
   int      IndirectSwizzle : 2;  /* VGPU10_COMPONENT_NAME */
   unsigned DimIndType      : 8;  /* VGPU10_OPERAND_TYPE */
   unsigned DimIndSwizzle   : 2;  /* VGPU10_COMPONENT_NAME */
   int      DimensionIndex  : 16; /* SINT */
   int      DimIndIndex     : 16; /* SINT */
   unsigned ArrayID         : 10; /* UINT */
};


struct svga_ureg_src {
   unsigned Type             : 8;  /* VGPU10_OPERAND_TYPE */
   unsigned SwizzleX         : 2;  /* VGPU10_COMPONENT_NAME */
   unsigned SwizzleY         : 2;  /* VGPU10_COMPONENT_NAME */
   unsigned SwizzleZ         : 2;  /* VGPU10_COMPONENT_NAME */
   unsigned SwizzleW         : 2;  /* VGPU10_COMPONENT_NAME */
   unsigned Indirect         : 1;  /* BOOL */
   unsigned DimIndirect      : 1;  /* BOOL */
   unsigned Dimension        : 1;  /* BOOL */
   unsigned Absolute         : 1;  /* BOOL */
   unsigned Negate           : 1;  /* BOOL */
   unsigned IndirectType     : 8;  /* VGPU10_OPERAND_TYPE */
   unsigned IndirectSwizzle  : 2;  /* VGPU10_COMPONENT_NAME */
   unsigned DimIndType       : 8;  /* VGPU10_OPERAND_TYPE */
   unsigned DimIndSwizzle    : 2;  /* VGPU10_COMPONENT_NAME */
   int      Index            : 16; /* SINT */
   int      IndirectIndex    : 16; /* SINT */
   int      DimensionIndex   : 16; /* SINT */
   int      DimIndIndex      : 16; /* SINT */
   unsigned ArrayID          : 10; /* UINT */
};


union svga_ureg_immediate_data
{
   float Float;
   unsigned Uint;
   int Int;
};


static inline struct svga_ureg_dst
svga_ureg_null_dst()
{
   struct svga_ureg_dst reg = {0};
   reg.Type = VGPU10_OPERAND_TYPE_NULL;
   return reg;
}

static inline struct svga_ureg_dst
svga_ureg_dst_dimension_indirect(struct svga_ureg_dst reg, struct svga_ureg_src addr,
                                 int index)
{
   reg.Dimension = 1;
   reg.DimIndirect = 1;
   reg.DimensionIndex = index;
   reg.DimIndType = addr.Type;
   reg.DimIndIndex = addr.Index;
   reg.DimIndSwizzle = addr.SwizzleX;
   return reg;
}

static inline struct svga_ureg_dst
svga_ureg_dst_indirect(struct svga_ureg_dst reg, struct svga_ureg_src addr)
{
   reg.Indirect = 1;
   reg.IndirectType = addr.Type;
   reg.IndirectIndex = addr.Index;
   reg.IndirectSwizzle = addr.SwizzleX;
   return reg;
}

static inline struct svga_ureg_dst
svga_ureg_dst_saturate( struct svga_ureg_dst reg )
{
   reg.Saturate = 1;
   return reg;
}

static inline struct svga_ureg_dst
svga_ureg_dst_writemask(struct svga_ureg_dst reg, unsigned writemask)
{
   reg.WriteMask = writemask;
   return reg;
}

static inline struct svga_ureg_src
svga_ureg_src_negate( struct svga_ureg_src reg )
{
   reg.Negate ^= 1;
   return reg;
}

static inline struct svga_ureg_src
svga_ureg_src_abs( struct svga_ureg_src reg )
{
   reg.Absolute = 1;
   reg.Negate = 0;
   return reg;
}

static inline struct svga_ureg_src
svga_ureg_src_swizzle(struct svga_ureg_src reg,
                      int x, int y, int z, int w)
{
   unsigned swz = ( (reg.SwizzleX << 0) |
                    (reg.SwizzleY << 2) |
                    (reg.SwizzleZ << 4) |
                    (reg.SwizzleW << 6));

   assert(x < 4);
   assert(y < 4);
   assert(z < 4);
   assert(w < 4);

   reg.SwizzleX = (swz >> (x*2)) & 0x3;
   reg.SwizzleY = (swz >> (y*2)) & 0x3;
   reg.SwizzleZ = (swz >> (z*2)) & 0x3;
   reg.SwizzleW = (swz >> (w*2)) & 0x3;
   return reg;
}

static inline struct svga_ureg_src
svga_ureg_src_scalar(struct svga_ureg_src reg, int x)
{
   return svga_ureg_src_swizzle(reg, x, x, x, x);
}

static inline struct svga_ureg_src
svga_ureg_src_dimension_index(struct svga_ureg_src reg,
                              unsigned dimIndirect,
                              unsigned dimIndex)
{
   reg.Dimension = 1;
   reg.DimIndirect = dimIndirect;
   reg.DimensionIndex = dimIndex;
   return reg;
}

static inline struct svga_ureg_src
svga_ureg_src_dimension_indirect(struct svga_ureg_src reg, struct svga_ureg_src addr,
                                 int index)
{
   reg.Dimension = 1;
   reg.DimIndirect = 1;
   reg.DimensionIndex = index;
   reg.DimIndIndex = addr.Index;
   reg.DimIndSwizzle = addr.SwizzleX;
   return reg;
}

static inline struct svga_ureg_src
svga_ureg_src_indirect( struct svga_ureg_src reg, struct svga_ureg_src addr )
{
   reg.Indirect = 1;
   reg.IndirectIndex = addr.Index;
   reg.IndirectSwizzle = addr.SwizzleX;
   return reg;
}

struct svga_ureg_src
svga_new_ureg_src(VGPU10_OPERAND_TYPE type, unsigned index);

struct svga_ureg_dst
svga_new_ureg_dst(VGPU10_OPERAND_TYPE type, unsigned index);

struct svga_ureg_dst
svga_new_ureg_dst_array(VGPU10_OPERAND_TYPE type, unsigned index,
                        unsigned arrayID);

struct svga_ureg_src
svga_ureg_src(struct svga_ureg_dst);

struct svga_ureg_dst
svga_ureg_dst(struct svga_ureg_src);

#endif
