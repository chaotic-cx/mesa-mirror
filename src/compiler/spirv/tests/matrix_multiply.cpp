/*
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include <cctype>
#include <sstream>
#include <string>

#include <gtest/gtest.h>

#include "util/memstream.h"

#include "helpers.h"

namespace {

// Normalizes a nir program string:
// - skip empty lines
// - collapse whitespace to a single space
// - treat '#' as an end-of-line comment
std::string
normalize_nir(const char *text)
{
   std::istringstream in(text);
   std::string out;
   std::string line;

   while (std::getline(in, line)) {
      std::string collapsed;
      bool in_space = true; /* trim leading whitespace */
      for (unsigned char c : line) {
         if (c == '#') {
            break;
         }
         if (std::isspace(c)) {
            if (!in_space) {
               collapsed.push_back(' ');
               in_space = true;
            }
         } else {
            collapsed.push_back(static_cast<char>(c));
            in_space = false;
         }
      }
      if (!collapsed.empty() && collapsed.back() == ' ') {
         // Remove trailing space.
         collapsed.pop_back();
      }
      if (!collapsed.empty()) {
         if (!out.empty())
            out.push_back('\n');
         out += collapsed;
      }
   }

   return out;
}

class MatrixMultiply : public spirv_test {
protected:
   void TearDown() override
   {
      free(shader_text);
   }

   // Generates the nir string, saving it in `shader_text`.
   char *to_string(nir_shader *s)
   {
      free(shader_text);
      shader_text = nullptr;
      size_t result_size = 0;
      struct u_memstream mem;
      if (u_memstream_open(&mem, &shader_text, &result_size)) {
         FILE *memf = u_memstream_get(&mem);
         nir_print_shader(s, memf);
         u_memstream_close(&mem);
      }
      return shader_text;
   }

   // Checks the nir shader (stored in the data member of spirv_test)
   // matches the given implementation.
   void check_nir_impl(const char *expected_impl)
   {
      ASSERT_NE(shader, nullptr);
      nir_validate_shader(shader, "after spirv_to_nir");

      char *text = to_string(shader);
      ASSERT_NE(text, nullptr);

      const char *impl = strstr(text, "impl main {");
      ASSERT_NE(impl, nullptr) << text;

      EXPECT_EQ(normalize_nir(expected_impl), normalize_nir(impl))
         << "Full NIR:\n" << text;
   }

   char *shader_text = nullptr;
};

/* (3 rows x 2 cols) * (2 rows x 2 cols), in GLSL: mat2x3 * mat2x2 */
TEST_F(MatrixMultiply, Mul2x3By2x2)
{
   /*  A = (1 4)   B = (10 30)
           (2 5)       (20 40)
           (3 6)

       A * B = ( 1*10+4*20  1*30+4*40 )
               ( 2*10+5*20  2*30+5*40 )
               ( 3*10+6*20  3*30+6*40 )
   */
   /*
       ; Extra arguments for spirv-as --target-env spv1.0

                     OpCapability Shader
                     OpMemoryModel Logical GLSL450
                     OpEntryPoint GLCompute %main "main"
                     OpExecutionMode %main LocalSize 1 1 1
                     OpName %main "main"
                     OpName %out "out"
             %void = OpTypeVoid
               %fn = OpTypeFunction %void
            %float = OpTypeFloat 32
          %v2float = OpTypeVector %float 2
          %v3float = OpTypeVector %float 3
           %mat2x2 = OpTypeMatrix %v2float 2
           %mat2x3 = OpTypeMatrix %v3float 2
      %_ptr_fn_m32 = OpTypePointer Function %mat2x3
               %f1 = OpConstant %float 1
               %f2 = OpConstant %float 2
               %f3 = OpConstant %float 3
               %f4 = OpConstant %float 4
               %f5 = OpConstant %float 5
               %f6 = OpConstant %float 6
              %f10 = OpConstant %float 10
              %f20 = OpConstant %float 20
              %f30 = OpConstant %float 30
              %f40 = OpConstant %float 40
             %a_c0 = OpConstantComposite %v3float %f1 %f2 %f3
             %a_c1 = OpConstantComposite %v3float %f4 %f5 %f6
                %a = OpConstantComposite %mat2x3 %a_c0 %a_c1
             %b_c0 = OpConstantComposite %v2float %f10 %f20
             %b_c1 = OpConstantComposite %v2float %f30 %f40
                %b = OpConstantComposite %mat2x2 %b_c0 %b_c1
             %main = OpFunction %void None %fn
            %entry = OpLabel
              %out = OpVariable %_ptr_fn_m32 Function
             %prod = OpMatrixTimesMatrix %mat2x3 %a %b
                     OpStore %out %prod
                     OpReturn
                     OpFunctionEnd
    */
   static const uint32_t words[] = {
      0x07230203, 0x00010600, 0x00070000, 0x0000001d, 0x00000000, 0x00020011,
      0x00000001, 0x0003000e, 0x00000000, 0x00000001, 0x0005000f, 0x00000005,
      0x00000001, 0x6e69616d, 0x00000000, 0x00060010, 0x00000001, 0x00000011,
      0x00000001, 0x00000001, 0x00000001, 0x00040005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00030005, 0x00000002, 0x0074756f, 0x00020013, 0x00000003,
      0x00030021, 0x00000004, 0x00000003, 0x00030016, 0x00000005, 0x00000020,
      0x00040017, 0x00000006, 0x00000005, 0x00000002, 0x00040017, 0x00000007,
      0x00000005, 0x00000003, 0x00040018, 0x00000008, 0x00000006, 0x00000002,
      0x00040018, 0x00000009, 0x00000007, 0x00000002, 0x00040020, 0x0000000a,
      0x00000007, 0x00000009, 0x0004002b, 0x00000005, 0x0000000b, 0x3f800000,
      0x0004002b, 0x00000005, 0x0000000c, 0x40000000, 0x0004002b, 0x00000005,
      0x0000000d, 0x40400000, 0x0004002b, 0x00000005, 0x0000000e, 0x40800000,
      0x0004002b, 0x00000005, 0x0000000f, 0x40a00000, 0x0004002b, 0x00000005,
      0x00000010, 0x40c00000, 0x0004002b, 0x00000005, 0x00000011, 0x41200000,
      0x0004002b, 0x00000005, 0x00000012, 0x41a00000, 0x0004002b, 0x00000005,
      0x00000013, 0x41f00000, 0x0004002b, 0x00000005, 0x00000014, 0x42200000,
      0x0006002c, 0x00000007, 0x00000015, 0x0000000b, 0x0000000c, 0x0000000d,
      0x0006002c, 0x00000007, 0x00000016, 0x0000000e, 0x0000000f, 0x00000010,
      0x0005002c, 0x00000009, 0x00000017, 0x00000015, 0x00000016, 0x0005002c,
      0x00000006, 0x00000018, 0x00000011, 0x00000012, 0x0005002c, 0x00000006,
      0x00000019, 0x00000013, 0x00000014, 0x0005002c, 0x00000008, 0x0000001a,
      0x00000018, 0x00000019, 0x00050036, 0x00000003, 0x00000001, 0x00000000,
      0x00000004, 0x000200f8, 0x0000001b, 0x0004003b, 0x0000000a, 0x00000002,
      0x00000007, 0x00050092, 0x00000009, 0x0000001c, 0x00000017, 0x0000001a,
      0x0003003e, 0x00000002, 0x0000001c, 0x000100fd, 0x00010038,
   };

   get_nir(ARRAY_SIZE(words), words, MESA_SHADER_COMPUTE);

   check_nir_impl(R"(
      impl main {
          decl_var  INTERP_MODE_NONE none mat2x3 out
          block b0:   // preds:
          32x3   %0 = load_const (0x3f800000, 0x40000000, 0x40400000) = (1.000000, 2.000000, 3.000000)
          32x3   %1 = load_const (0x40800000, 0x40a00000, 0x40c00000) = (4.000000, 5.000000, 6.000000)
          32x2   %2 = load_const (0x41200000, 0x41a00000) = (10.000000, 20.000000)
          32x2   %3 = load_const (0x41f00000, 0x42200000) = (30.000000, 40.000000)
          #  %5 is column 0 of the result:
          #    %4 = vec3(4*20, 5*20, 6*20)
          #    %5 = %4 + vec3(1*10, 2*10, 3*10)
          32x3   %4 = fmul %1 (4.000000, 5.000000, 6.000000), %2 (10.000000, 20.000000).yyy
          32x3   %5 = ffma_weak %0 (1.000000, 2.000000, 3.000000), %2 (10.000000, 20.000000).xxx, %4
          #  %7 is column 1 of the result:
          #    %6 = vec3(4*40, 5*40, 6*40)
          #    %7 = %6 + vec3(1*30, 2*30, 3*30)
          32x3   %6 = fmul %1 (4.000000, 5.000000, 6.000000), %3 (30.000000, 40.000000).yyy
          32x3   %7 = ffma_weak %0 (1.000000, 2.000000, 3.000000), %3 (30.000000, 40.000000).xxx, %6
          32     %8 = deref_var &out (function_temp mat2x3)
          32     %9 = load_const (0x00000000 = 0.000000)
          32    %10 = deref_array &(*%8)[0] (function_temp vec3)  // &out[0]
                      @store_deref (%10, %5) (wrmask=xyz, access=none)
          32    %11 = deref_var &out (function_temp mat2x3)
          32    %12 = load_const (0x00000001 = 0.000000)
          32    %13 = deref_array &(*%11)[1] (function_temp vec3)  // &out[1]
                      @store_deref (%13, %7) (wrmask=xyz, access=none)
                      return
                      // succs: b1
          block b1:
      }
   )");
}

TEST_F(MatrixMultiply, Transpose2x2TimesTranspose2x3)
{
   // Same as above, but compute tranpose(b) * transpose(a).
   // It should generate the same sequence of mulitiplies and adds.

   /*
       ; Extra arguments for spirv-as --target-env spv1.0

                     OpCapability Shader
                     OpMemoryModel Logical GLSL450
                     OpEntryPoint GLCompute %main "main"
                     OpExecutionMode %main LocalSize 1 1 1
                     OpName %main "main"
                     OpName %out "out"
             %void = OpTypeVoid
               %fn = OpTypeFunction %void
            %float = OpTypeFloat 32
          %v2float = OpTypeVector %float 2
          %v3float = OpTypeVector %float 3
           %mat2x2 = OpTypeMatrix %v2float 2
           %mat2x3 = OpTypeMatrix %v3float 2
           %mat3x2 = OpTypeMatrix %v2float 3
      %_ptr_fn_m32 = OpTypePointer Function %mat3x2
               %f1 = OpConstant %float 1
               %f2 = OpConstant %float 2
               %f3 = OpConstant %float 3
               %f4 = OpConstant %float 4
               %f5 = OpConstant %float 5
               %f6 = OpConstant %float 6
              %f10 = OpConstant %float 10
              %f20 = OpConstant %float 20
              %f30 = OpConstant %float 30
              %f40 = OpConstant %float 40
             %a_c0 = OpConstantComposite %v3float %f1 %f2 %f3
             %a_c1 = OpConstantComposite %v3float %f4 %f5 %f6
                %a = OpConstantComposite %mat2x3 %a_c0 %a_c1
             %b_c0 = OpConstantComposite %v2float %f10 %f20
             %b_c1 = OpConstantComposite %v2float %f30 %f40
                %b = OpConstantComposite %mat2x2 %b_c0 %b_c1
             %main = OpFunction %void None %fn
            %entry = OpLabel
              %out = OpVariable %_ptr_fn_m32 Function
               %ta = OpTranspose %mat3x2 %a
               %tb = OpTranspose %mat2x2 %b
             %prod = OpMatrixTimesMatrix %mat3x2 %tb %ta
                     OpStore %out %prod
                     OpReturn
                     OpFunctionEnd
    */
   static const uint32_t words[] = {
      0x07230203, 0x00010600, 0x00070000, 0x00000020, 0x00000000, 0x00020011,
      0x00000001, 0x0003000e, 0x00000000, 0x00000001, 0x0005000f, 0x00000005,
      0x00000001, 0x6e69616d, 0x00000000, 0x00060010, 0x00000001, 0x00000011,
      0x00000001, 0x00000001, 0x00000001, 0x00040005, 0x00000001, 0x6e69616d,
      0x00000000, 0x00030005, 0x00000002, 0x0074756f, 0x00020013, 0x00000003,
      0x00030021, 0x00000004, 0x00000003, 0x00030016, 0x00000005, 0x00000020,
      0x00040017, 0x00000006, 0x00000005, 0x00000002, 0x00040017, 0x00000007,
      0x00000005, 0x00000003, 0x00040018, 0x00000008, 0x00000006, 0x00000002,
      0x00040018, 0x00000009, 0x00000007, 0x00000002, 0x00040018, 0x0000000a,
      0x00000006, 0x00000003, 0x00040020, 0x0000000b, 0x00000007, 0x0000000a,
      0x0004002b, 0x00000005, 0x0000000c, 0x3f800000, 0x0004002b, 0x00000005,
      0x0000000d, 0x40000000, 0x0004002b, 0x00000005, 0x0000000e, 0x40400000,
      0x0004002b, 0x00000005, 0x0000000f, 0x40800000, 0x0004002b, 0x00000005,
      0x00000010, 0x40a00000, 0x0004002b, 0x00000005, 0x00000011, 0x40c00000,
      0x0004002b, 0x00000005, 0x00000012, 0x41200000, 0x0004002b, 0x00000005,
      0x00000013, 0x41a00000, 0x0004002b, 0x00000005, 0x00000014, 0x41f00000,
      0x0004002b, 0x00000005, 0x00000015, 0x42200000, 0x0006002c, 0x00000007,
      0x00000016, 0x0000000c, 0x0000000d, 0x0000000e, 0x0006002c, 0x00000007,
      0x00000017, 0x0000000f, 0x00000010, 0x00000011, 0x0005002c, 0x00000009,
      0x00000018, 0x00000016, 0x00000017, 0x0005002c, 0x00000006, 0x00000019,
      0x00000012, 0x00000013, 0x0005002c, 0x00000006, 0x0000001a, 0x00000014,
      0x00000015, 0x0005002c, 0x00000008, 0x0000001b, 0x00000019, 0x0000001a,
      0x00050036, 0x00000003, 0x00000001, 0x00000000, 0x00000004, 0x000200f8,
      0x0000001c, 0x0004003b, 0x0000000b, 0x00000002, 0x00000007, 0x00040054,
      0x0000000a, 0x0000001d, 0x00000018, 0x00040054, 0x00000008, 0x0000001e,
      0x0000001b, 0x00050092, 0x0000000a, 0x0000001f, 0x0000001e, 0x0000001d,
      0x0003003e, 0x00000002, 0x0000001f, 0x000100fd, 0x00010038,
   };

   get_nir(ARRAY_SIZE(words), words, MESA_SHADER_COMPUTE);

   /*  A = (1 4)   B = (10 30)
           (2 5)       (20 40)
           (3 6)

       Transpose(B) = (10 20)   Transpose(A) = (1 2 3)
                      (30 40)                  (4 5 6)


       Transpose(B)*Transpose(A) = ( 10*1+20*4  10*2+20*5 10*3+20*6 )
                                   ( 30*1+40*4  30*2+40*5 30*3+40*6 )
       Transpose( Transpose(B)*Transpose(A) )
                                 = ( 10*1+20*4 30*1+40*4 )
                                   ( 10*2+20*5 30*2+40*5 )
                                   ( 10*3+20*6 30*3+40*6 )
   */

   check_nir_impl(R"(
      impl main {
          decl_var  INTERP_MODE_NONE none mat3x2 out
          block b0:   // preds:
          32x3   %0 = load_const (0x3f800000, 0x40000000, 0x40400000) = (1.000000, 2.000000, 3.000000)
          32x3   %1 = load_const (0x40800000, 0x40a00000, 0x40c00000) = (4.000000, 5.000000, 6.000000)
          32x2   %2 = load_const (0x41200000, 0x41a00000) = (10.000000, 20.000000)
          32x2   %3 = load_const (0x41f00000, 0x42200000) = (30.000000, 40.000000)
          # First compute Transpose(Transpose(B)*Transpose(A))
          #  %5 is its column 0:
          #     %4 =      vec3(4*20,5*20,6*20)
          #     %5 = %4 + vec3(1*10,2*10,3*10)
          32x3   %4 = fmul %1 (4.000000, 5.000000, 6.000000), %2 (10.000000, 20.000000).yyy
          32x3   %5 = ffma_weak %0 (1.000000, 2.000000, 3.000000), %2 (10.000000, 20.000000).xxx, %4
          #  %7 is its column 1:
          #     %6 =      vec3(4*40,5*40,6*40)
          #     %7 = %4 + vec3(1*30,2*30,3*30)
          32x3   %6 = fmul %1 (4.000000, 5.000000, 6.000000), %3 (30.000000, 40.000000).yyy
          32x3   %7 = ffma_weak %0 (1.000000, 2.000000, 3.000000), %3 (30.000000, 40.000000).xxx, %6
          # Perform the transpose
          32x2   %8 = vec2 %5.x, %7.x
          32x2   %9 = vec2 %5.y, %7.y
          32x2  %10 = vec2 %5.z, %7.z
          32    %11 = deref_var &out (function_temp mat3x2)
          32    %12 = load_const (0x00000000 = 0.000000)
          32    %13 = deref_array &(*%11)[0] (function_temp vec2)  // &out[0]
                      @store_deref (%13, %8) (wrmask=xy, access=none)
          32    %14 = deref_var &out (function_temp mat3x2)
          32    %15 = load_const (0x00000001 = 0.000000)
          32    %16 = deref_array &(*%14)[1] (function_temp vec2)  // &out[1]
                      @store_deref (%16, %9) (wrmask=xy, access=none)
          32    %17 = deref_var &out (function_temp mat3x2)
          32    %18 = load_const (0x00000002 = 0.000000)
          32    %19 = deref_array &(*%17)[2] (function_temp vec2)  // &out[2]
                      @store_deref (%19, %10) (wrmask=xy, access=none)
                      return
                      // succs: b1
          block b1:
      }
   )");
}

} // namespace
