/*
 * Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */

#include "ir3/ir3_compiler.h"

#include "util/u_math.h"

#include "common/fd3_hw.h"

#include "ir3_asm.h"
#include "main.h"

struct a3xx_backend {
   struct backend base;

   struct ir3_compiler *compiler;
   struct fd_device *dev;
};
define_cast(backend, a3xx_backend);

/*
 * Backend implementation:
 */

static struct kernel *
a3xx_assemble(struct backend *b, FILE *in)
{
   struct a3xx_backend *a3xx_backend = to_a3xx_backend(b);
   struct ir3_kernel *ir3_kernel = ir3_asm_assemble(a3xx_backend->compiler, in);
   ir3_kernel->backend = b;
   return &ir3_kernel->base;
}

static void
a3xx_disassemble(struct kernel *kernel, struct ir3_disasm_options *options)
{
   ir3_asm_disassemble(to_ir3_kernel(kernel), options);
}

static void
a3xx_emit_preamble(struct fd_ringbuffer *ring)
{
   OUT_WFI(ring);
   OUT_PKT3(ring, CP_INVALIDATE_STATE, 1);
   OUT_RING(ring, 0x00007fff);

   OUT_PKT0(ring, REG_A3XX_SP_VS_PVT_MEM_PARAM, 3);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);

   OUT_PKT0(ring, REG_A3XX_SP_FS_PVT_MEM_PARAM, 3);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);

   OUT_PKT0(ring, REG_A3XX_GRAS_SC_CONTROL, 1);
   OUT_RING(ring, A3XX_GRAS_SC_CONTROL_RENDER_MODE(RB_RENDERING_PASS) |
                     A3XX_GRAS_SC_CONTROL_MSAA_SAMPLES(MSAA_ONE));

   OUT_PKT0(ring, REG_A3XX_RB_MODE_CONTROL, 1);
   OUT_RING(ring, A3XX_RB_MODE_CONTROL_MARB_CACHE_SPLIT_MODE);

   OUT_PKT0(ring, REG_A3XX_HLSQ_CONST_VSPRESV_RANGE_REG, 2);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);

   OUT_PKT0(ring, REG_A3XX_SP_FS_OUTPUT_REG, 1);
   OUT_RING(ring, 0);
   OUT_PKT0(ring, REG_A3XX_SP_FS_MRT_REG(0), 4);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);
   OUT_RING(ring, 0);
}

static void
cs_program_emit(struct fd_ringbuffer *ring, struct kernel *kernel)
{
   struct ir3_kernel *ir3_kernel = to_ir3_kernel(kernel);
   struct ir3_shader_variant *v = ir3_kernel->v;
   const struct ir3_info *i = &v->info;
   enum a3xx_threadsize thrsz = i->double_threadsize ? FOUR_QUADS : TWO_QUADS;
   const uint32_t invalid = regid(63, 0);
   /* A zero full footprint does not retire. Half may be zero. */
   unsigned full_footprint = i->max_reg + 1;
   if (!full_footprint)
      full_footprint = 1;
   unsigned half_footprint = i->max_half_reg + 1;
   uint32_t constlen = MAX2(v->constlen, 1);

   /* Same as fd3_compute: long programs are fetched through the instruction
    * cache with the window graphics uses, instead of loaded into the buffer.
    */
   bool cache = v->instrlen >= 128;
   unsigned instrsz = cache ? 192 : v->instrlen;
   unsigned shoff = cache ? 256 - instrsz : 0;

   /* INVALIDATE, not a writeback: nothing we care about is dirty yet. */
   OUT_WFI(ring);
   OUT_PKT0(ring, REG_A3XX_UCHE_CACHE_INVALIDATE0_REG, 2);
   OUT_RING(ring, A3XX_UCHE_CACHE_INVALIDATE0_REG_ADDR(0));
   OUT_RING(ring, A3XX_UCHE_CACHE_INVALIDATE1_REG_ADDR(0) |
                     A3XX_UCHE_CACHE_INVALIDATE1_REG_OPCODE(INVALIDATE) |
                     A3XX_UCHE_CACHE_INVALIDATE1_REG_ENTIRE_CACHE);

   OUT_PKT0(ring, REG_A3XX_HLSQ_CONTROL_0_REG, 6);
   OUT_RING(ring, A3XX_HLSQ_CONTROL_0_REG_FSTHREADSIZE(thrsz) |
                     COND(i->double_threadsize,
                          A3XX_HLSQ_CONTROL_0_REG_FSSUPERTHREADENABLE) |
                     A3XX_HLSQ_CONTROL_0_REG_COMPUTEMODE |
                     COND(cache, A3XX_HLSQ_CONTROL_0_REG_SPSHADERRESTART) |
                     A3XX_HLSQ_CONTROL_0_REG_FSONLYTEX |
                     A3XX_HLSQ_CONTROL_0_REG_CHUNKDISABLE |
                     A3XX_HLSQ_CONTROL_0_REG_CONSTMODE(1) |
                     A3XX_HLSQ_CONTROL_0_REG_LAZYUPDATEDISABLE);
   OUT_RING(ring, A3XX_HLSQ_CONTROL_1_REG_VSTHREADSIZE(TWO_QUADS) |
                     A3XX_HLSQ_CONTROL_1_REG_FRAGCOORDXYREGID(invalid) |
                     A3XX_HLSQ_CONTROL_1_REG_FRAGCOORDZWREGID(invalid));
   OUT_RING(ring, A3XX_HLSQ_CONTROL_2_REG_FACENESSREGID(invalid) |
                     A3XX_HLSQ_CONTROL_2_REG_COVVALUEREGID(invalid) |
                     A3XX_HLSQ_CONTROL_2_REG_PRIMALLOCTHRESHOLD(31));
   OUT_RING(ring, A3XX_HLSQ_CONTROL_3_REG_IJPERSPCENTERREGID(invalid) |
                     A3XX_HLSQ_CONTROL_3_REG_IJNONPERSPCENTERREGID(invalid) |
                     A3XX_HLSQ_CONTROL_3_REG_IJPERSPCENTROIDREGID(invalid) |
                     A3XX_HLSQ_CONTROL_3_REG_IJNONPERSPCENTROIDREGID(invalid));
   OUT_RING(ring, A3XX_HLSQ_VS_CONTROL_REG_CONSTLENGTH(0) |
                     A3XX_HLSQ_VS_CONTROL_REG_CONSTSTARTOFFSET(0) |
                     A3XX_HLSQ_VS_CONTROL_REG_INSTRLENGTH(0));
   OUT_RING(ring, A3XX_HLSQ_FS_CONTROL_REG_CONSTLENGTH(constlen) |
                     A3XX_HLSQ_FS_CONTROL_REG_CONSTSTARTOFFSET(0) |
                     A3XX_HLSQ_FS_CONTROL_REG_INSTRLENGTH(instrsz));

   OUT_PKT0(ring, REG_A3XX_SP_SP_CTRL_REG, 1);
   OUT_RING(ring,
            A3XX_SP_SP_CTRL_REG_CONSTMODE(1) | A3XX_SP_SP_CTRL_REG_L0MODE(0));

   /* ir3 assumes half consts are demoted from the full 32-bit value. */
   OUT_PKT0(ring, REG_A3XX_SP_MODE_CONTROL, 1);
   OUT_RING(ring, A3XX_SP_MODE_CONTROL_UNK0 |
                     A3XX_SP_MODE_CONTROL_CONSTANT_DEMOTION_ENABLE);

   OUT_PKT0(ring, REG_A3XX_SP_VS_LENGTH_REG, 5);
   OUT_RING(ring, A3XX_SP_VS_LENGTH_REG_SHADERLENGTH(0));
   OUT_RING(
      ring,
      A3XX_SP_FS_CTRL_REG0_THREADMODE(MULTI) |
         A3XX_SP_FS_CTRL_REG0_INSTRBUFFERMODE(cache ? CACHE : BUFFER) |
         COND(cache, A3XX_SP_FS_CTRL_REG0_CACHEINVALID) |
         A3XX_SP_FS_CTRL_REG0_HALFREGFOOTPRINT(half_footprint) |
         A3XX_SP_FS_CTRL_REG0_FULLREGFOOTPRINT(full_footprint) |
         A3XX_SP_FS_CTRL_REG0_THREADSIZE(thrsz) |
         COND(i->double_threadsize, A3XX_SP_FS_CTRL_REG0_SUPERTHREADMODE) |
         A3XX_SP_FS_CTRL_REG0_COMPUTEMODE |
         A3XX_SP_FS_CTRL_REG0_LENGTH(instrsz));
   OUT_RING(ring, A3XX_SP_FS_CTRL_REG1_CONSTLENGTH(constlen) |
                     A3XX_SP_FS_CTRL_REG1_CONSTMAXID(constlen - 1) |
                     A3XX_SP_FS_CTRL_REG1_HALFPRECVAROFFSET(63));
   OUT_RING(ring, A3XX_SP_FS_OBJ_OFFSET_REG_CONSTOBJECTOFFSET(0) |
                     A3XX_SP_FS_OBJ_OFFSET_REG_SHADEROBJOFFSET(shoff));
   OUT_RELOC(ring, v->bo, 0, 0, 0); /* SP_FS_OBJ_START */

   OUT_PKT0(ring, REG_A3XX_SP_FS_LENGTH_REG, 1);
   OUT_RING(ring, A3XX_SP_FS_LENGTH_REG_SHADERLENGTH(v->instrlen));

   /* Private memory for spills, laid out like the blob: each SP's region is
    * MEMSIZEPERITEM times 512 fibers, with the HW stack after it.
    */
   if (v->pvtmem_size > 0) {
      struct a3xx_backend *a3xx_backend = to_a3xx_backend(ir3_kernel->backend);
      const struct fd_dev_info *info = a3xx_backend->compiler->info;
      uint32_t per_fiber_size = v->pvtmem_size;
      uint32_t per_sp_size =
         align(per_fiber_size * info->fibers_per_sp, 1 << 12);
      struct fd_bo *pvtmem = fd_bo_new(
         a3xx_backend->dev, per_sp_size * info->num_sp_cores, 0, "pvtmem");

      OUT_PKT0(ring, REG_A3XX_SP_FS_PVT_MEM_PARAM, 3);
      OUT_RING(ring, A3XX_SP_FS_PVT_MEM_PARAM_MEMSIZEPERITEM(per_fiber_size) |
                        A3XX_SP_FS_PVT_MEM_PARAM_HWSTACKOFFSET(per_sp_size));
      OUT_RELOC(ring, pvtmem, 0, 0, 0); /* SP_FS_PVT_MEM_ADDR */
      OUT_RING(ring, A3XX_SP_FS_PVT_MEM_SIZE_TOTALPVTMEMSIZE(per_sp_size));

      /* The reloc holds the reference. */
      fd_bo_del(pvtmem);
   }

   if (!cache) {
      OUT_PKT3(ring, CP_LOAD_STATE, 2);
      OUT_RING(ring, CP_LOAD_STATE_0_DST_OFF(0) |
                        CP_LOAD_STATE_0_STATE_SRC(SS_INDIRECT) |
                        CP_LOAD_STATE_0_STATE_BLOCK(SB_FRAG_SHADER) |
                        CP_LOAD_STATE_0_NUM_UNIT(v->instrlen));
      OUT_RELOC(ring, v->bo, 0, CP_LOAD_STATE_1_STATE_TYPE(ST_SHADER), 0);
   }
}

static void
emit_const(struct fd_ringbuffer *ring, struct kernel *kernel, uint32_t constid,
           uint32_t sizedwords, const uint32_t *dwords)
{
   assert((constid % 4) == 0);
   assert((sizedwords % 4) == 0);

   struct fd_bo **replacements =
      (struct fd_bo **)calloc(sizedwords, sizeof(struct fd_bo *));
   for (int i = 0; i < MAX_BUFS; i++) {
      if (kernel->buf_addr_regs[i] != INVALID_REG) {
         unsigned idx = kernel->buf_addr_regs[i];

         /* assert() is gone in NDEBUG. Skip the write instead of
          * running off the end of replacements[].
          */
         if (idx >= sizedwords)
            continue;
         replacements[idx] = kernel->bufs[i];
      }
   }

   OUT_PKT3(ring, CP_LOAD_STATE, 2 + sizedwords);
   OUT_RING(ring, CP_LOAD_STATE_0_DST_OFF(constid / 2) |
                     CP_LOAD_STATE_0_STATE_SRC(SS_DIRECT) |
                     CP_LOAD_STATE_0_STATE_BLOCK(SB_FRAG_SHADER) |
                     CP_LOAD_STATE_0_NUM_UNIT(sizedwords / 2));
   OUT_RING(ring, CP_LOAD_STATE_1_EXT_SRC_ADDR(0) |
                     CP_LOAD_STATE_1_STATE_TYPE(ST_CONSTANTS));
   for (unsigned i = 0; i < sizedwords; i++) {
      if (replacements[i])
         OUT_RELOC(ring, replacements[i], 0, 0, 0);
      else
         OUT_RING(ring, dwords[i]);
   }

   free(replacements);
}

static void
cs_const_emit(struct fd_ringbuffer *ring, struct kernel *kernel)
{
   struct ir3_kernel *ir3_kernel = to_ir3_kernel(kernel);
   struct ir3_shader_variant *v = ir3_kernel->v;

   const struct ir3_const_state *const_state = ir3_const_state(v);
   uint32_t base = const_state->allocs.max_const_offset_vec4;
   const struct ir3_imm_const_state *imm_state = &v->imm_state;
   int size = DIV_ROUND_UP(imm_state->count, 4);

   /* truncate size to avoid writing constants that shader
    * does not use:
    */
   size = MIN2(size + base, v->constlen) - base;

   /* convert out of vec4: */
   base *= 4;
   size *= 4;

   if (size > 0)
      emit_const(ring, kernel, base, size, imm_state->values);
}

static void
a3xx_emit_grid(struct kernel *kernel, uint32_t grid[3],
               struct fd_submit *submit)
{
   struct fd_ringbuffer *ring = fd_submit_new_ringbuffer(
      submit, 0,
      (enum fd_ringbuffer_flags)(FD_RINGBUFFER_PRIMARY |
                                 FD_RINGBUFFER_GROWABLE));

   a3xx_emit_preamble(ring);
   cs_program_emit(ring, kernel);
   cs_const_emit(ring, kernel);

   const unsigned *local_size = kernel->local_size;
   const unsigned *num_groups = grid;

   /* The asm has no work_dim. A zero ends the count. */
   unsigned work_dim = 0;
   for (int i = 0; i < 3; i++) {
      if (!grid[i])
         break;
      work_dim++;
   }

   /* A 7-dword write stops before HLSQ_CL_CONTROL at 0x2211. */
   OUT_PKT0(ring, REG_A3XX_HLSQ_CL_NDRANGE_0_REG, 7);
   OUT_RING(ring, A3XX_HLSQ_CL_NDRANGE_0_REG_WORKDIM(work_dim) |
                     A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE0(local_size[0]) |
                     A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE1(local_size[1]) |
                     A3XX_HLSQ_CL_NDRANGE_0_REG_LOCALSIZE2(local_size[2]));
   OUT_RING(ring, local_size[0] * num_groups[0]); /* GLOBAL_WORK[0].SIZE */
   OUT_RING(ring, 0);                             /* GLOBAL_WORK[0].OFFSET */
   OUT_RING(ring, local_size[1] * num_groups[1]);
   OUT_RING(ring, 0);
   OUT_RING(ring, local_size[2] * num_groups[2]);
   OUT_RING(ring, 0);

   struct ir3_kernel *ir3_kernel = to_ir3_kernel(kernel);
   struct ir3_shader_variant *v = ir3_kernel->v;

   uint32_t local_invocation_id =
      ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
   uint32_t work_group_id = ir3_kernel->info.wgid;
   uint32_t num_wg_id = ir3_kernel->info.numwg;

   OUT_PKT0(ring, REG_A3XX_HLSQ_CL_CONTROL_0_REG, 2);
   OUT_RING(ring,
            A3XX_HLSQ_CL_CONTROL_0_REG_WGIDCONSTID(work_group_id) |
               A3XX_HLSQ_CL_CONTROL_0_REG_KERNELDIMCONSTID(INVALID_REG) |
               A3XX_HLSQ_CL_CONTROL_0_REG_LOCALIDREGID(local_invocation_id));
   OUT_RING(ring,
            A3XX_HLSQ_CL_CONTROL_1_REG_BASEIDCONSTID(INVALID_REG) |
               A3XX_HLSQ_CL_CONTROL_1_REG_WORKGROUPSIZECONSTID(INVALID_REG));

   OUT_PKT0(ring, REG_A3XX_HLSQ_CL_KERNEL_CONST_REG, 4);
   OUT_RING(ring, A3XX_HLSQ_CL_KERNEL_CONST_REG_BASEIDCONSTID(INVALID_REG) |
                     A3XX_HLSQ_CL_KERNEL_CONST_REG_NUMWGCONSTID(num_wg_id));
   OUT_RING(ring, grid[0]); /* HLSQ_CL_KERNEL_GROUP_X */
   OUT_RING(ring, grid[1]);
   OUT_RING(ring, grid[2]);

   OUT_PKT0(ring, REG_A3XX_HLSQ_CL_WG_OFFSET_REG, 1);
   OUT_RING(ring, A3XX_HLSQ_CL_WG_OFFSET_REG_BASEIDCONSTID(INVALID_REG));

   OUT_PKT3(ring, CP_RUN_OPENCL, 1);
   OUT_RING(ring, 0);

   OUT_WFI(ring);
}

struct backend *
a3xx_init(struct fd_device *dev, const struct fd_dev_id *dev_id)
{
   struct a3xx_backend *a3xx_backend =
      (struct a3xx_backend *)calloc(1, sizeof(*a3xx_backend));

   a3xx_backend->base = (struct backend){
      .assemble = a3xx_assemble,
      .disassemble = a3xx_disassemble,
      .emit_grid = a3xx_emit_grid,
   };

   struct ir3_compiler_options compiler_options = {
      .disable_cache = true,
   };
   a3xx_backend->compiler = ir3_compiler_create(
      dev, dev_id, fd_dev_info_raw(dev_id), &compiler_options);
   a3xx_backend->dev = dev;

   return &a3xx_backend->base;
}
