/**********************************************************
 * Copyright 2021 VMware, Inc.  All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person
 * obtaining a copy of this software and associated documentation
 * files (the "Software"), to deal in the Software without
 * restriction, including without limitation the rights to use, copy,
 * modify, merge, publish, distribute, sublicense, and/or sell copies
 * of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS
 * BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
 * ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 * CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 **********************************************************/

#include "pipe/p_defines.h"
#include "svga_context.h"
#include "svga_ureg.h"
#include "VGPU10ShaderTokens.h"

struct svga_ureg_dst
svga_new_ureg_dst(VGPU10_OPERAND_TYPE operandType,
                  unsigned index)
{
   struct svga_ureg_dst dst = {0};

   dst.Type      = operandType;
   dst.WriteMask = VGPU10_OPERAND_4_COMPONENT_MASK_XYZW;
   dst.IndirectType = 0;
   dst.Indirect  = 0;
   dst.IndirectIndex = 0;
   dst.IndirectSwizzle = 0;
   dst.Saturate  = 0;
   dst.Index     = index;
   dst.Dimension = 0;
   dst.DimensionIndex = 0;
   dst.DimIndirect = 0;
   dst.DimIndType = 0;
   dst.DimIndIndex = 0;
   dst.DimIndSwizzle = 0;
   dst.ArrayID = 0;
   dst.Invariant = 0;

   return dst;
}


struct svga_ureg_src
svga_new_ureg_src(VGPU10_OPERAND_TYPE operandType,
                  unsigned index)
{
   struct svga_ureg_src src = {0};

   src.Type      = operandType;
   src.SwizzleX  = VGPU10_COMPONENT_X;
   src.SwizzleY  = VGPU10_COMPONENT_Y;
   src.SwizzleZ  = VGPU10_COMPONENT_Z;
   src.SwizzleW  = VGPU10_COMPONENT_W;
   src.Indirect  = 0;
   src.IndirectType = 0;
   src.IndirectIndex = 0;
   src.IndirectSwizzle = 0;
   src.Absolute  = 0;
   src.Index     = index;
   src.Negate    = 0;
   src.Dimension = 0;
   src.DimensionIndex = 0;
   src.DimIndirect = 0;
   src.DimIndType = 0;
   src.DimIndIndex = 0;
   src.DimIndSwizzle = 0;
   src.ArrayID = 0;

   return src;
}


struct svga_ureg_dst
svga_ureg_dst(struct svga_ureg_src src)
{
   struct svga_ureg_dst dst;

   dst.Type      = src.Type;
   dst.WriteMask = VGPU10_OPERAND_4_COMPONENT_MASK_XYZW;
   dst.IndirectType = src.IndirectType;
   dst.Indirect  = src.Indirect;
   dst.IndirectIndex = src.IndirectIndex;
   dst.IndirectSwizzle = src.IndirectSwizzle;
   dst.Saturate  = 0;
   dst.Index     = src.Index;
   dst.Dimension = src.Dimension;
   dst.DimensionIndex = src.DimensionIndex;
   dst.DimIndirect = src.DimIndirect;
   dst.DimIndType = src.DimIndType;
   dst.DimIndIndex = src.DimIndIndex;
   dst.DimIndSwizzle = src.DimIndSwizzle;
   dst.ArrayID = src.ArrayID;
   dst.Invariant = 0;

   return dst;
}


struct svga_ureg_src
svga_ureg_src(struct svga_ureg_dst dst)
{
   struct svga_ureg_src src;

   src.Type      = dst.Type;
   src.SwizzleX  = VGPU10_COMPONENT_X;
   src.SwizzleY  = VGPU10_COMPONENT_Y;
   src.SwizzleZ  = VGPU10_COMPONENT_Z;
   src.SwizzleW  = VGPU10_COMPONENT_W;
   src.Indirect  = dst.Indirect;
   src.IndirectType = dst.IndirectType;
   src.IndirectIndex = dst.IndirectIndex;
   src.IndirectSwizzle = dst.IndirectSwizzle;
   src.Absolute  = 0;
   src.Index     = dst.Index;
   src.Negate    = 0;
   src.Dimension = dst.Dimension;
   src.DimensionIndex = dst.DimensionIndex;
   src.DimIndirect = dst.DimIndirect;
   src.DimIndType = dst.DimIndType;
   src.DimIndIndex = dst.DimIndIndex;
   src.DimIndSwizzle = dst.DimIndSwizzle;
   src.ArrayID = dst.ArrayID;

   return src;
}


struct svga_ureg_dst
svga_new_ureg_dst_array(VGPU10_OPERAND_TYPE operandType,
                        unsigned index,
                        unsigned arrayID)
{
   struct svga_ureg_dst dst = {0};

   dst.Type      = operandType;
   dst.WriteMask = VGPU10_OPERAND_4_COMPONENT_MASK_XYZW;
   dst.IndirectType = 0;
   dst.Indirect  = 0;
   dst.IndirectIndex = 0;
   dst.IndirectSwizzle = 0;
   dst.Saturate  = 0;
   dst.Index     = 0;
   dst.Dimension = 1;
   dst.DimensionIndex = index;
   dst.DimIndirect = 0;
   dst.DimIndType = 0;
   dst.DimIndIndex = 0;
   dst.DimIndSwizzle = 0;
   dst.ArrayID = arrayID;
   dst.Invariant = 0;

   return dst;
}
