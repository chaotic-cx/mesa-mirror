/*
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>
#include "elk_fs.h"
#include "elk_fs_builder.h"
#include "elk_cfg.h"

using namespace elk;

static void
log_nothing(void *, unsigned *, const char *, ...)
{
}

class JumpRangeTest : public ::testing::Test {
   virtual void SetUp();
   virtual void TearDown();

public:
   void *mem_ctx;
   elk_compiler compiler;
   elk_compile_params params;
   intel_device_info devinfo;
   struct elk_fs_prog_data prog_data;
   nir_shader *nir;

   int generate_loop(elk_fs_generator &g, unsigned body_size);
};

void
JumpRangeTest::SetUp()
{
   mem_ctx = ralloc_context(NULL);

   devinfo = {};
   devinfo.ver = 7;
   devinfo.verx10 = 75;

   compiler = {};
   compiler.devinfo = &devinfo;
   compiler.shader_debug_log = log_nothing;
   compiler.shader_perf_log = log_nothing;
   elk_init_isa_info(&compiler.isa, &devinfo);

   params = {};
   params.mem_ctx = mem_ctx;

   prog_data = {};
   nir = nir_shader_create(mem_ctx, MESA_SHADER_FRAGMENT, NULL);
}

void
JumpRangeTest::TearDown()
{
   ralloc_free(mem_ctx);
   mem_ctx = NULL;
}

/* Generates a loop around body_size MOVs with g and returns the result of
 * elk_fs_generator::generate_code().  Each program needs its own visitor,
 * since a visitor keeps the cfg it calculated.
 */
int
JumpRangeTest::generate_loop(elk_fs_generator &g, unsigned body_size)
{
   elk_fs_visitor v(&compiler, &params, NULL, &prog_data.base, nir, 8,
                    false, false);
   const fs_builder bld = fs_builder(&v, v.dispatch_width).at_end();
   const elk_fs_reg dst = elk_vec8_grf(2, 0);
   const elk_fs_reg src = elk_vec8_grf(4, 0);

   bld.emit(ELK_OPCODE_DO);
   for (unsigned i = 0; i < body_size; i++)
      bld.MOV(dst, src);
   bld.emit(ELK_OPCODE_WHILE);

   v.calculate_cfg();

   return g.generate_code(v.cfg, 8, v.shader_stats,
                          v.performance_analysis.require(), NULL);
}

TEST_F(JumpRangeTest, LoopThatFits)
{
   elk_fs_generator g(&compiler, &params, &prog_data.base, false,
                      MESA_SHADER_FRAGMENT);

   EXPECT_GE(generate_loop(g, 16000), 0);
}

TEST_F(JumpRangeTest, LoopTooLargeForJumps)
{
   elk_fs_generator g(&compiler, &params, &prog_data.base, false,
                      MESA_SHADER_FRAGMENT);

   /* Gfx7 stores jumps in 16 bits, in units of half an instruction, so the
    * WHILE cannot jump back over more than 16383 instructions.
    */
   EXPECT_EQ(generate_loop(g, 17000), -1);
}

TEST_F(JumpRangeTest, RollbackKeepsTheFirstProgram)
{
   elk_fs_generator g(&compiler, &params, &prog_data.base, false,
                      MESA_SHADER_FRAGMENT);

   ASSERT_GE(generate_loop(g, 16), 0);

   /* get_assembly() hands out the instruction store itself, and generating
    * another program may move it, so keep a copy of the first program.
    */
   const unsigned *assembly = g.get_assembly();
   const unsigned size = prog_data.base.program_size;
   const void *first = ralloc_memdup(mem_ctx, assembly, size);

   EXPECT_EQ(generate_loop(g, 17000), -1);

   /* program_size is p->next_insn_offset, see elk_get_program(), so this is
    * the rolled back offset.  generate_code() aligns to 64 bytes before it
    * takes the offset it rolls back to, so the padding of the second program
    * stays and the offset is the end of the first program rounded up.
    */
   assembly = g.get_assembly();
   EXPECT_EQ(prog_data.base.program_size, align(size, 64));
   EXPECT_EQ(memcmp(assembly, first, size), 0);

   /* The callers generate a narrower program after a failure, so emit once more
    * with the same generator.  This is the path the rollback has to leave the
    * generator fit for.
    */
   ASSERT_GE(generate_loop(g, 16), 0);
   assembly = g.get_assembly();
   EXPECT_EQ(memcmp(assembly, first, size), 0);
}
