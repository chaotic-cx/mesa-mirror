/*
 * Copyright © 2019 Red Hat, Inc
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

#include <gtest/gtest.h>

#include "nir.h"
#include "nir_builder.h"
#include "nir_serialize.h"

namespace {

class nir_serialize_test : public ::testing::Test {
protected:
   nir_serialize_test();
   ~nir_serialize_test();

   void serialize();
   nir_alu_instr *get_last_alu(nir_shader *);
   void ASSERT_SWIZZLE_EQ(nir_alu_instr *, nir_alu_instr *, unsigned count, unsigned src);

   nir_builder *b, _b;
   nir_shader *dup;
   const nir_shader_compiler_options options;
   bool print_on_failure;
};

nir_serialize_test::nir_serialize_test()
:  dup(NULL), options(), print_on_failure(true)
{
   glsl_type_singleton_init_or_ref();

   _b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &options, "serialize test");
   b = &_b;
}

nir_serialize_test::~nir_serialize_test()
{
   if (HasFailure() && print_on_failure) {
      printf("\nShader from the failed test\n\n");
      printf("original Shader:\n");
      nir_print_shader(b->shader, stdout);
      printf("serialized Shader:\n");
      nir_print_shader(dup, stdout);
   }

   ralloc_free(b->shader);

   glsl_type_singleton_decref();
}

void
nir_serialize_test::serialize() {
   struct blob blob;
   struct blob_reader reader;

   blob_init(&blob);

   nir_serialize(&blob, b->shader, false);
   blob_reader_init(&reader, blob.data, blob.size);
   nir_shader *cloned = nir_deserialize(b->shader, &options, &reader);
   blob_finish(&blob);

   dup = cloned;

   nir_validate_shader(b->shader, "original");
   nir_validate_shader(b->shader, "cloned");
}

nir_alu_instr *
nir_serialize_test::get_last_alu(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   return nir_instr_as_alu(nir_block_last_instr(nir_impl_last_block(impl)));
}

void
nir_serialize_test::ASSERT_SWIZZLE_EQ(nir_alu_instr *a, nir_alu_instr *b, unsigned c, unsigned s)
{
   ASSERT_EQ(memcmp(a->src[s].swizzle, b->src[s].swizzle, c), 0);
}

class nir_serialize_all_test : public nir_serialize_test,
                               public ::testing::WithParamInterface<int> {};
class nir_serialize_all_but_one_test : public nir_serialize_test,
                                       public ::testing::WithParamInterface<int> {};

} // namespace

#if NIR_MAX_VEC_COMPONENTS == 16
#define COMPONENTS 2, 3, 4, 8, 16
#else
#define COMPONENTS 2, 3, 4
#endif


INSTANTIATE_TEST_SUITE_P(
   nir_serialize_all_test,
   nir_serialize_all_test,
   ::testing::Values(1, COMPONENTS)
);

INSTANTIATE_TEST_SUITE_P(
   nir_serialize_all_but_one_test,
   nir_serialize_all_but_one_test,
   ::testing::Values(COMPONENTS)
);

TEST_P(nir_serialize_all_test, alu_single_value_src_swizzle)
{
   nir_def *zero = nir_imm_zero(b, GetParam(), 32);
   nir_def *fmax = nir_fmax(b, zero, zero);

   nir_alu_instr *fmax_alu = nir_def_as_alu(fmax);

   memset(fmax_alu->src[0].swizzle, GetParam() - 1, NIR_MAX_VEC_COMPONENTS);
   memset(fmax_alu->src[1].swizzle, GetParam() - 1, NIR_MAX_VEC_COMPONENTS);

   serialize();

   nir_alu_instr *fmax_alu_dup = get_last_alu(dup);

   ASSERT_SWIZZLE_EQ(fmax_alu, fmax_alu_dup, GetParam(), 0);
   ASSERT_SWIZZLE_EQ(fmax_alu, fmax_alu_dup, GetParam(), 1);
}

TEST_P(nir_serialize_all_test, alu_vec)
{
   nir_def *undef = nir_undef(b, GetParam(), 32);
   nir_def *undefs[] = {
      undef, undef, undef, undef,
      undef, undef, undef, undef,
      undef, undef, undef, undef,
      undef, undef, undef, undef,
   };

   nir_def *vec = nir_vec(b, undefs, GetParam());
   nir_alu_instr *vec_alu = nir_def_as_alu(vec);
   for (int i = 0; i < GetParam(); i++)
      vec_alu->src[i].swizzle[0] = (GetParam() - 1) - i;

   serialize();

   nir_alu_instr *vec_alu_dup = get_last_alu(dup);

   ASSERT_SWIZZLE_EQ(vec_alu, vec_alu_dup, 1, 0);
}

TEST_P(nir_serialize_all_test, alu_two_components_full_swizzle)
{
   nir_def *undef = nir_undef(b, 2, 32);
   nir_def *fma = nir_ffma_weak(b, undef, undef, undef);
   nir_alu_instr *fma_alu = nir_def_as_alu(fma);

   fma->num_components = GetParam();

   memset(fma_alu->src[0].swizzle, 1, GetParam());
   memset(fma_alu->src[1].swizzle, 1, GetParam());
   memset(fma_alu->src[2].swizzle, 1, GetParam());

   serialize();

   nir_alu_instr *fma_alu_dup = get_last_alu(dup);

   ASSERT_SWIZZLE_EQ(fma_alu, fma_alu_dup, GetParam(), 0);
   ASSERT_SWIZZLE_EQ(fma_alu, fma_alu_dup, GetParam(), 1);
   ASSERT_SWIZZLE_EQ(fma_alu, fma_alu_dup, GetParam(), 2);
}

TEST_P(nir_serialize_all_but_one_test, single_channel)
{
   nir_def *zero = nir_undef(b, GetParam(), 32);
   nir_def *vec = nir_channel(b, zero, GetParam() - 1);
   nir_alu_instr *vec_alu = nir_def_as_alu(vec);

   serialize();

   nir_alu_instr *vec_alu_dup = get_last_alu(dup);

   ASSERT_SWIZZLE_EQ(vec_alu, vec_alu_dup, 1, 0);
}

TEST_F(nir_serialize_test, large_object_idx)
{
   print_on_failure = false;

   /* Function (0) + start block (1) + ((1 << 20) - 3) undefs puts the next
    * object at index (1 << 20) - 1, right at the 20-bit inline boundary.
    */
   const unsigned inline_limit = 1u << 20;
   for (unsigned i = 0; i < inline_limit - 3; i++)
      nir_undef(b, 1, 32);

   nir_def *c_inline_max = nir_imm_ivec4(b, 10, 11, 12, 13); /* idx = (1 << 20) - 1 */
   nir_def *c_sep_0 = nir_imm_ivec4(b, 20, 21, 22, 23);      /* idx = (1 << 20) */
   nir_def *c_sep_1 = nir_imm_ivec2(b, 30, 31);              /* idx = (1 << 20) + 1 */
   nir_def *c_sep_2 = nir_imm_int(b, 42);                    /* idx = (1 << 20) + 2 */

   /* ALU using both the max inline index and a separate 32-bit index, with
    * non-trivial swizzles to verify the packed_src footer is preserved.
    */
   nir_def *add = nir_iadd(b, c_inline_max, c_sep_0);
   nir_alu_instr *add_alu = nir_def_as_alu(add);
   for (unsigned c = 0; c < 4; c++) {
      add_alu->src[0].swizzle[c] = 3 - c;
      add_alu->src[1].swizzle[c] = (c + 2) % 4;
   }

   /* TEX using separate 32-bit indices and a non-zero src_type footer. */
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   tex->src[0].src_type = nir_tex_src_coord;
   tex->src[0].src = nir_src_for_ssa(c_sep_1);
   tex->src[1].src_type = nir_tex_src_lod;
   tex->src[1].src = nir_src_for_ssa(c_sep_2);
   nir_builder_instr_insert(b, &tex->instr);

   /* Intrinsic using write_src / read_src with a separate 32-bit index. */
   nir_read_first_invocation(b, c_sep_2);

   serialize();

   nir_block *last_block = nir_impl_last_block(nir_shader_get_entrypoint(dup));
   nir_instr *intrin_instr = nir_block_last_instr(last_block);
   nir_instr *tex_instr = nir_instr_prev(intrin_instr);
   nir_instr *alu_instr = nir_instr_prev(tex_instr);

   ASSERT_EQ(intrin_instr->type, nir_instr_type_intrinsic);
   nir_intrinsic_instr *intrin_dup = nir_instr_as_intrinsic(intrin_instr);
   ASSERT_EQ(intrin_dup->intrinsic, nir_intrinsic_read_first_invocation);
   ASSERT_TRUE(nir_src_is_const(intrin_dup->src[0]));
   ASSERT_EQ(nir_src_as_int(intrin_dup->src[0]), 42);

   ASSERT_EQ(tex_instr->type, nir_instr_type_tex);
   nir_tex_instr *tex_dup = nir_instr_as_tex(tex_instr);
   ASSERT_EQ(tex_dup->op, nir_texop_txl);
   ASSERT_EQ(tex_dup->num_srcs, 2u);
   ASSERT_EQ(tex_dup->src[0].src_type, nir_tex_src_coord);
   ASSERT_TRUE(nir_src_is_const(tex_dup->src[0].src));
   ASSERT_EQ(nir_src_comp_as_int(tex_dup->src[0].src, 0), 30);
   ASSERT_EQ(nir_src_comp_as_int(tex_dup->src[0].src, 1), 31);
   ASSERT_EQ(tex_dup->src[1].src_type, nir_tex_src_lod);
   ASSERT_TRUE(nir_src_is_const(tex_dup->src[1].src));
   ASSERT_EQ(nir_src_as_int(tex_dup->src[1].src), 42);

   ASSERT_EQ(alu_instr->type, nir_instr_type_alu);
   nir_alu_instr *add_dup = nir_instr_as_alu(alu_instr);
   ASSERT_EQ(add_dup->op, nir_op_iadd);
   ASSERT_TRUE(nir_src_is_const(add_dup->src[0].src));
   ASSERT_TRUE(nir_src_is_const(add_dup->src[1].src));
   for (unsigned c = 0; c < 4; c++) {
      ASSERT_EQ(nir_src_comp_as_int(add_dup->src[0].src, c), 10 + (int)c);
      ASSERT_EQ(nir_src_comp_as_int(add_dup->src[1].src, c), 20 + (int)c);
   }
   ASSERT_SWIZZLE_EQ(add_alu, add_dup, 4, 0);
   ASSERT_SWIZZLE_EQ(add_alu, add_dup, 4, 1);
}
