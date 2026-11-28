/*
 * Copyright 2026 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "compiler/gen/gen.h"
#include "compiler/gen/gen_enums.h"
#include "compiler/gen/gen_helpers.h"
#include "dev/intel_debug.h"
#include "util/macros.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "jay.h"
#include "jay_builder.h"
#include "jay_ir.h"
#include "jay_opcodes.h"
#include "jay_private.h"

static inline gen_reg_type
to_gen_reg_type(enum jay_type type)
{
   /* clang-format off */
   switch (type) {
   case JAY_TYPE_UNTYPED:
   case JAY_TYPE_U8:   return GEN_TYPE_UB;
   case JAY_TYPE_U16:  return GEN_TYPE_UW;
   case JAY_TYPE_U32:  return GEN_TYPE_UD;
   case JAY_TYPE_U64:  return GEN_TYPE_UQ;
   case JAY_TYPE_S8:   return GEN_TYPE_B;
   case JAY_TYPE_S16:  return GEN_TYPE_W;
   case JAY_TYPE_S32:  return GEN_TYPE_D;
   case JAY_TYPE_S64:  return GEN_TYPE_Q;
   case JAY_TYPE_F16:  return GEN_TYPE_HF;
   case JAY_TYPE_F32:  return GEN_TYPE_F;
   case JAY_TYPE_F64:  return GEN_TYPE_DF;
   case JAY_TYPE_BF16: return GEN_TYPE_BF;
   default: UNREACHABLE("invalid type");
   }
   /* clang-format on */
}

#define GEN_INST_BYTES 16

struct jay_codegen {
   const struct intel_device_info *devinfo;

   gen_inst *insts;
   int num_insts;
   int insts_cap;

   /* Indices of the active loop headers. */
   struct util_dynarray loop_stack;

   uint8_t *output;
   int output_size;

   /* struct intel_shader_reloc */
   struct util_dynarray relocs;

   /* Index of the EOT to terminate the thread early. */
   int halt_target_offset;
};

static inline void
to_gen_reg_nr(jay_shader *s,
              const jay_inst *I,
              signed idx,
              unsigned *restrict nr,
              unsigned *restrict offset_B,
              unsigned *restrict stride_B)
{
   unsigned grf_size_B = jay_grf_size_B(s);
   bool is_dest = idx < 0;
   enum jay_type type = is_dest ? I->type : jay_src_type(I, idx);
   jay_def d = is_dest ? I->dst : I->src[idx];

   struct jay_register_block block = { .stride = JAY_STRIDE_4 /* default */ };
   unsigned reg_w = d.reg, simd_offs = I->simd_offs;

   *nr = 0;
   *offset_B = 0;

   if (!jay_is_null(d) && (d.file == GPR || d.file == UGPR)) {
      block = jay_lookup_block(&s->partition, reg_w, d.file);
      *nr = block.start_grf;
      reg_w -= block.start_gpr;
      assert(reg_w + jay_num_regs(d) <= block.len_gpr &&
             "must not cross partitions");
   }

   *stride_B = jay_stride_to_bits(block.stride) / 8;

   if (!is_dest && jay_opcode_infos[I->op].split_src) {
      /* These opcodes supply one source per split instruction, so set the
       * implicit offset to zero because each source has already been offset
       * by the required amount.
       */
      simd_offs = 0;
   } else if (I->op == JAY_OPCODE_QUAD_SWAP || I->op == JAY_OPCODE_INTERLEAVE) {
      simd_offs = 0;
   }

   if (d.file == UGPR || (d.file == ACCUM && I->uniform)) {
      if (d.file == UGPR) {
         *nr += (reg_w / (2 * jay_ugpr_per_grf(s)));
         *offset_B = (reg_w % (2 * jay_ugpr_per_grf(s))) * 2;
      } else {
         *nr = reg_w * jay_grf_per_gpr(s) / 2;
      }

      bool vectorized = jay_num_regs(d) * 2 > MAX2(jay_type_size_B(type), 2);

      /* Handle SIMD split of vectorized uniform code. The mov case comes up
       * from the SEL_ACTIVE lowering for 64-bit code, CVT with lane IDs.
       */
      if (vectorized &&
          (I->uniform || I->op == JAY_OPCODE_MOV || I->op == JAY_OPCODE_CVT)) {
         unsigned simd_width = jay_simd_width_physical(s, I);

         *offset_B += simd_offs * simd_width * jay_type_size_B(type);
      }

      /* Normalize */
      *nr += *offset_B / grf_size_B;
      *offset_B %= grf_size_B;
   } else if (d.file == GPR || d.file == ACCUM) {
      unsigned simd_width_instr = jay_simd_width_physical(s, I);
      unsigned simd_width_block = s->dispatch_width >> block.split;

      assert(!(block.split && block.stride == JAY_STRIDE_2) &&
             "todo: handle this case");
      assert(simd_width_block >= simd_width_instr);

      unsigned subblock_grf =
         jay_grf_per_gpr_at_width(s, simd_width_block);

      if (block.stride == JAY_STRIDE_2) {
         /* Select between lo/hi halves of the GPR */
         *nr += (reg_w / 2) * jay_grf_per_gpr(s);
         *offset_B = (reg_w & 1) * 2 * s->dispatch_width;
      } else {
         /* Treat low bits as an offset in 2-byte words into the GRF */
         unsigned mask = BITFIELD_MASK(*stride_B / 4);
         *nr += ((reg_w & ~mask) / 2) * subblock_grf;
         *offset_B = (reg_w & mask) * 2;
      }

      /* SIMD split multiplication always uses acc0, so skip the usual SIMD
       * offsetting for this case. Other accumulators use the zero-initialized
       * (split = 0) default block per the data model.
       */
      if (I->op == JAY_OPCODE_MUL_32_PART && d.file == ACCUM) {
         simd_offs = 0;
      }

      unsigned simd_offs_lanes = simd_offs * simd_width_instr;
      if (I->op == JAY_OPCODE_BROADCAST_IMM && idx == 0) {
         simd_offs_lanes = jay_broadcast_imm_lane(I);
      }

      unsigned offs_in_subblock_lanes = simd_offs_lanes % simd_width_block;
      unsigned subblock_idx = simd_offs_lanes / simd_width_block;

      unsigned subblock_B = (block.len_gpr / 2) * subblock_grf * grf_size_B;
      unsigned subblock_offs_B = subblock_idx * subblock_B;
      unsigned local_offs_B = offs_in_subblock_lanes * *stride_B;

      *offset_B += subblock_offs_B + local_offs_B;

      /* Normalize */
      *nr += *offset_B / grf_size_B;
      *offset_B %= grf_size_B;
   } else if (d.file == FLAG) {
      /* Explicit flags act like UGPRs. As sources they broadcast to all lanes,
       * so we may ignore the SIMD offset. As destinations, they are written by
       * SIMD1 instructions and are never SIMD split.
       */
      assert(simd_offs == 0 || idx >= 0);
      *nr = GEN_ARF_FLAG + d.reg / 2;
      *offset_B = (d.reg % 2) * 2;
   } else if (d.file == GATHER) {
      *nr = GEN_ARF_SCALAR;
      *offset_B = d.reg * 2;
   } else if (d.file == J_ADDRESS) {
      *nr = GEN_ARF_ADDRESS;
      *offset_B = d.reg * 2;
   } else if (d.file == J_ARF) {
      *nr = jay_base_index(d);
      *offset_B = d.reg * 4;
   } else {
      UNREACHABLE("unexpected file");
   }
}

static inline gen_operand
to_gen_operand(jay_shader *s, const jay_inst *I, signed idx)
{
   const struct intel_device_info *devinfo = s->devinfo;
   bool is_dest = idx < 0;
   enum jay_type type = is_dest ? I->type : jay_src_type(I, idx);
   jay_def d = is_dest ? I->dst : I->src[idx];
   gen_operand R;

   if (jay_is_null(d)) {
      R = gen_null();
   } else if (jay_is_imm(d)) {
      uint32_t imm = jay_as_uint(d);

      /* Immediates have size restrictions but can sign/zero extend */
      if (jay_type_size_bits(type) == 64) {
         type = jay_type_resize(type, 32);
      } else if (jay_num_isa_srcs(I) == 3) {
         /* First apply sign-extend so we get the logical 32-bit immediate */
         if (jay_base_type(type) == JAY_TYPE_S) {
            imm = util_sign_extend(imm, jay_type_size_bits(type));
         }

         if (jay_type_is_any_float(type)) {
            /* Float types need to match */
            assert(imm <= UINT16_MAX && type == JAY_TYPE_F16);
         } else if (jay_base_type(type) == JAY_TYPE_S &&
                    (int16_t) imm == (int32_t) imm) {
            /* Sign-extend 16-bit */
            type = JAY_TYPE_S16;
         } else {
            /* Zero-extend 16-bit */
            assert(imm <= UINT16_MAX);
            type = JAY_TYPE_U16;
         }
      }

      R = gen_imm_ud(imm);
   } else {
      unsigned nr, offset_B, stride_B;
      to_gen_reg_nr(s, I, idx, &nr, &offset_B, &stride_B);

      if (d.file == UGPR || (d.file == ACCUM && I->uniform)) {
         R = d.file == UGPR ? gen_grf(nr, 0) : gen_accumulator(nr);
         R = gen_retype(gen_restride(R, 0, 1, 0), GEN_TYPE_UD);

         bool vectorized = jay_num_regs(d) * 2 > MAX2(jay_type_size_B(type), 2);

         /* Handle 3-src restrictions and vectorized uniform code. */
         if (is_dest || vectorized) {
            R = gen_restride(R, 2, 2, 1);
         }

         /* Some operations have special restrictions on the destination =
          * stride, but if we write a single UGPR the stride is ignored..
          * Specify whatever stride is needed to satisfy the rules.
          */
         if (is_dest && I->num_srcs > 0) {
            /* BSpec 56640 "Special Restrictions" says:
             *
             *    "Conversion between HF and Integer must be DWord-aligned
             *     and strided by a DWord on the destination."
             */
            enum jay_type src0_type = jay_src_type(I, 0);
            if ((I->type == JAY_TYPE_F16 &&
                 !jay_type_is_any_float(src0_type)) ||
                (src0_type == JAY_TYPE_F16 &&
                 !jay_type_is_any_float(I->type))) {
               assert(!vectorized && "must not vectorize HF<->Int");
               R = gen_restride(R, 4, 2, 2);
            }

            /* Packed floats have restrictions on mixed sizes.  Use <2>. */
            if (I->type == JAY_TYPE_F16 &&
                jay_type_size_bits(src0_type) != 16) {
               assert(!vectorized && "must not vectorize mixed float");
               R = gen_restride(R, 4, 2, 2);
            }

            /* bf16 destination has stride restrictions */
            if (I->type == JAY_TYPE_BF16 && !vectorized) {
               R = gen_restride(R, 4, 2, 2);
            }
         }
      } else if (d.file == GPR || d.file == ACCUM) {
         uint32_t type_B = jay_type_size_B(type);
         R = d.file == GPR ? gen_grf(nr, 0) : gen_accumulator(nr);
         R = gen_restride(R, 1, 1, 0);

         if (stride_B == (type_B * 4)) {
            R = gen_restride(R, 8, 2, 4);
         } else if (stride_B == (type_B * 2)) {
            R = gen_restride(R, 4, 2, 2);
         } else {
            assert(stride_B == type_B);
         }

         /* Broadcast is equivalent to <8, 8, 1> for SIMD1 instructions. Use that
          * instead due to regioning restrictions.
          */
         if (jay_simd_width_physical(s, I) == 1) {
            R = gen_restride(R, 0, 1, 0);
         }
      } else if (d.file == FLAG ||
                 d.file == GATHER ||
                 d.file == J_ADDRESS ||
                 d.file == J_ARF) {
         R = gen_arf(nr, 0);
      } else {
         UNREACHABLE("unexpected file");
      }

      R = gen_byte_offset(devinfo, R, offset_B);
   }

   R.negate = d.negate;
   R.abs = d.abs;
   R.type = to_gen_reg_type(type);
   return R;
}

/**
 * Byte offset of a GPR/UGPR src from the start of the register file, as
 * used for indirect addressing. Registers are in 16-bit units.
 */
unsigned
jay_reg_offset_B(jay_shader *s, const jay_inst *I, signed idx)
{
   assert(I->src[idx].file == GPR || I->src[idx].file == UGPR);

   unsigned nr, offset_B, _;
   to_gen_reg_nr(s, I, idx, &nr, &offset_B, &_);
   return nr * jay_grf_size_B(s) + offset_B;
}

#define OP(jay, hw, num) [JAY_OPCODE_##jay] = { GEN_OP_##hw, num }

static const struct {
   enum gen_opcode op;
   unsigned num_srcs;
} jay_to_gen_opcodes[] = {
   /* clang-format off */
   OP(ADD3, ADD3, 3),
   OP(ADD, ADD, 2),
   OP(ADD_RTNE, ADD, 2),
   OP(AND, AND, 2),
   OP(AND_U32_U16, AND, 2),
   OP(AND_SN, AND, 2),
   OP(ASR, ASR, 2),
   OP(AVG, AVG, 2),
   OP(BFE, BFE, 3),
   OP(BFI1, BFI1, 2),
   OP(BFI2, BFI2, 3),
   OP(BFN, BFN, 3),
   OP(BFREV, BFREV, 1),
   OP(BREAK, BREAK, 0),
   OP(BROADCAST_IMM, MOV, 1),
   OP(CBIT, CBIT, 1),
   OP(CMP, CMP, 2),
   OP(CSEL, CSEL, 3),
   OP(CVT, MOV, 1),
   OP(DEINTERLEAVE, MOV, 1),
   OP(DESWIZZLE_EVEN, MOV, 1),
   OP(DESWIZZLE_ODD, MOV, 2),
   OP(DP4A_SS, DP4A, 3),
   OP(DP4A_SU, DP4A, 3),
   OP(DP4A_UU, DP4A, 3),
   OP(DPAS, DPAS, 3),
   OP(ELSE, ELSE, 0),
   OP(ENDIF, ENDIF, 0),
   OP(EXPAND_QUAD, MOV, 2),
   OP(EXTRACT_BYTE_PER_8LANES, MOV, 2),
   OP(EXTRACT_SUBSPAN_INFO, AND, 2),
   OP(FBH, FBH, 1),
   OP(FBL, FBL, 1),
   OP(FRC, FRC, 1),
   OP(HALT, HALT, 0),
   OP(IF, IF, 0),
   OP(INTERLEAVE, MOV, 2),
   OP(LANE_ID_8, MOV, 0),
   OP(LZD, LZD, 1),
   OP(MAC, MAC, 2),
   OP(MAD, MAD, 3),
   OP(MATH, MATH, 1),
   OP(MAX, SEL, 2),
   OP(MIN, SEL, 2),
   OP(MODIFIER, MOV, 1),
   OP(MOV_IMM64, MOV, 0),
   OP(MOV, MOV, 1),
   OP(MACL, MACL, 2),
   OP(MACH, MACH, 2),
   OP(MUL_32_PART, MUL, 2),
   OP(MUL_32X16, MUL, 2),
   OP(MUL, MUL, 2),
   OP(MULLH, MULLH, 2),
   OP(NOT, NOT, 1),
   OP(NOP, NOP, 0),
   OP(OFFSET_PACKED_PIXEL_COORDS, ADD, 2),
   OP(COARSE_PIXEL_CORNERS, AND, 1),
   OP(OR, OR, 2),
   OP(QUAD_BROADCAST, MOV, 1),
   OP(QUAD_LEFT, MOV, 1),
   OP(QUAD_RIGHT, MOV, 1),
   OP(QUAD_SWAP, MOV, 1),
   OP(RELOC, MOV, 0),
   OP(REPLICATE, MOV, 1),
   OP(REPLICATE_U64_HALF, MOV, 1),
   OP(RNDD, RNDD, 1),
   OP(RNDE, RNDE, 1),
   OP(RNDZ, RNDZ, 1),
   OP(ROL, ROL, 2),
   OP(ROR, ROR, 2),
   OP(SEL, SEL, 2),
   OP(SEND, SEND, 0),
   OP(SHL, SHL, 2),
   OP(SHUFFLE_UP, MOV, 1),
   OP(SHUFFLE_DOWN, MOV, 1),
   OP(SHR_ODD_SUBSPANS_BY_4, SHR, 1),
   OP(SHR, SHR, 2),
   OP(MOV_INDIRECT, MOV, 0),
   OP(MOVI, MOVI, 0),
   OP(SYNC, SYNC, 1),
   OP(WHILE, WHILE, 0),
   OP(XOR, XOR, 2),
   OP(ZIP, MOV, 4),
   OP(SLICE_REPACK, MOV, 1),
   OP(SLICE_VNNI, MOV, 0),
   /* clang-format on */
};

static void
emit(struct jay_codegen *jc,
     struct gen_inst *gen,
     jay_function *f,
     const jay_inst *I)
{
   jay_shader *s = f->shader;
   gen->exec_size = jay_simd_width_physical(s, I);
   gen->no_mask = I->uniform || jay_opcode_infos[I->op].no_mask;
   gen->chan_offset = I->simd_offs * gen->exec_size;
   gen->swsb = I->dep;
   gen->saturate = I->saturate;
   gen->cmod = I->op == JAY_OPCODE_MIN ? GEN_CONDITION_LT :
               I->op == JAY_OPCODE_MAX ? GEN_CONDITION_GE :
                                         I->conditional_mod;

   /* Grab the hardware predicate, corresponding either to a logical predicate
    * or SEL's selector.
    */
   const jay_def *pred = I->predication ? jay_inst_get_predicate((void *) I) :
                         I->op == JAY_OPCODE_SEL ? &I->src[2] :
                                                   NULL;

   gen->pred_control = pred ? GEN_PREDICATE_NORMAL : GEN_PREDICATE_NONE;
   gen->pred_inv = pred && pred->negate;

   if (!jay_is_null(I->cond_flag)) {
      assert(!(pred && pred->reg != I->cond_flag.reg) && "must be tied");
      pred = &I->cond_flag;
   }

   if (pred) {
      gen->flag_nr = pred->reg / 2;
      gen->flag_subnr = pred->reg % 2;
   }

   gen->opcode = jay_to_gen_opcodes[I->op].op;
   gen->dst = to_gen_operand(s, I, -1);

   if (jay_to_gen_opcodes[I->op].num_srcs) {
      if (!jay_opcode_infos[I->op].split_src) {
         for (unsigned i = 0; i < jay_to_gen_opcodes[I->op].num_srcs; ++i) {
            gen->src[i] = to_gen_operand(s, I, i);
         }
      } else {
         assert(jay_to_gen_opcodes[I->op].num_srcs > I->simd_offs);
         gen->src[0] = to_gen_operand(s, I, I->simd_offs);
      }
   }

   switch (I->op) {
   case JAY_OPCODE_WHILE: {
      assert(util_dynarray_num_elements(&jc->loop_stack, int) > 0);
      int target = util_dynarray_pop(&jc->loop_stack, int);
      gen->src[0] = gen_imm_d(GEN_INST_BYTES * (target - (jc->num_insts - 1)));
      break;
   }

   case JAY_OPCODE_MATH:
      gen->src[1] = gen_null();
      gen->math.func = (gen_math) jay_math_op(I);
      break;

   case JAY_OPCODE_BFN:
      gen->boolean_func_ctrl = jay_bfn_ctrl(I);
      break;

   case JAY_OPCODE_DESWIZZLE_ODD: {
      bool hi = I->simd_offs == 0 ? true : jay_deswizzle_odd_src2_hi(I);
      gen->chan_offset = 0;
      gen->src[0] =
         gen_byte_offset(jc->devinfo, gen->src[0], hi ? jay_grf_size_B(s) : 0);
      break;
   }

   case JAY_OPCODE_DESWIZZLE_EVEN: {
      unsigned stride = jay_grf_size_B(s);
      gen->exec_size = jc->devinfo->ver < 20 ? 8 : 16;
      gen->dst = gen_byte_offset(jc->devinfo, gen->dst, stride);
      gen->src[0] = gen_byte_offset(jc->devinfo, gen->src[0],
                                    jay_deswizzle_even_src_hi(I) * stride);
      break;
   }

   case JAY_OPCODE_CVT:
      gen->src[0] =
         gen_element_offset(jc->devinfo, gen->src[0], jay_cvt_index(I));
      break;

   case JAY_OPCODE_SYNC:
      /* Use gen_null() as-is which leaves the type zeroed. This is necessary to
       * compact syncs, but it is invalid for instructions that respect the
       * type, so this is the simplest solution.
       */
      if (jay_is_null(I->src[0])) {
         gen->src[0] = gen_null();
      } else {
         gen->src[0] = gen_restride(gen->src[0], 0, 1, 0);
      }

      gen->sync.func = (gen_sync_func) jay_sync_op(I);
      break;

   case JAY_OPCODE_MOV_IMM64:
      gen->src[0] = gen_imm_uq(jay_mov_imm64_imm(I));
      break;

   case JAY_OPCODE_SHUFFLE_UP:
      gen->dst = gen_element_offset(jc->devinfo, gen->dst, jay_shuffle_up_k(I));
      break;

   case JAY_OPCODE_SHUFFLE_DOWN:
      gen->src[0] =
         gen_element_offset(jc->devinfo, gen->src[0], jay_shuffle_down_k(I));
      break;

   case JAY_OPCODE_DEINTERLEAVE:
      gen->src[0] =
         gen_element_offset(jc->devinfo, gen_restride(gen->src[0], 2, 1, 0),
                            jay_deinterleave_hi(I));
      break;

   case JAY_OPCODE_REPLICATE_U64_HALF: {
      bool hi = jay_replicate_u64_half_hi(I);
      unsigned factor = (f->shader->dispatch_width * jay_num_values(I->dst)) /
                        jay_num_values(I->src[0]);

      unsigned dst_offs = hi;
      unsigned src_offs = (2 * (gen->chan_offset / factor)) + hi;

      gen->dst = gen_element_offset(jc->devinfo,
                                    gen_restride(gen->dst, 0, 0, 2), dst_offs);
      gen->src[0] =
         gen_element_offset(jc->devinfo,
                            gen_restride(gen->src[0], 2, factor, 0), src_offs);
      break;
   }

   case JAY_OPCODE_REPLICATE: {
      unsigned factor = (f->shader->dispatch_width * jay_num_values(I->dst)) /
                        jay_num_values(I->src[0]);
      gen->src[0] = gen_restride(gen->src[0], 1, factor, 0);
      break;
   }

   case JAY_OPCODE_INTERLEAVE: {
      gen->dst =
         gen_element_offset(jc->devinfo, gen_restride(gen->dst, 0, 0, 2),
                            I->simd_offs);
      gen->chan_offset = 0; /* It's NoMask */
      break;
   }

   case JAY_OPCODE_RELOC: {
      util_dynarray_append(&jc->relocs,
                           ((struct intel_shader_reloc){
                              .id = jay_reloc_param(I),
                              .type = INTEL_SHADER_RELOC_TYPE_MOV_IMM,
                              .offset = GEN_INST_BYTES * (jc->num_insts - 1),
                              .delta = jay_reloc_base(I),
                           }));

      gen->src[0] = gen_imm_ud(GEN_UNCOMPACTABLE_PATCH_IMM);
      break;
   }

   case JAY_OPCODE_QUAD_BROADCAST:
      gen->src[0] =
         gen_element_offset(jc->devinfo, gen_restride(gen->src[0], 4, 4, 0),
                            jay_quad_broadcast_index(I));
      break;

   case JAY_OPCODE_QUAD_LEFT:
   case JAY_OPCODE_QUAD_RIGHT:
      gen->src[0] =
         gen_element_offset(jc->devinfo, gen_restride(gen->src[0], 2, 2, 0),
                            I->op == JAY_OPCODE_QUAD_RIGHT);
      break;

   case JAY_OPCODE_QUAD_SWAP:
      if (jay_quad_swap_direction(I) == JAY_QUAD_SWAP_HORIZONTAL) {
         /* Horizontal swaps can be done in 2 instructions */
         gen->dst.region.hstride = 2;
         gen->src[0] = gen_restride(gen->src[0], 2, 1, 0);

         if (I->simd_offs == 0) {
            /* tmp.XZ <- src.YW */
            gen->src[0] = gen_element_offset(jc->devinfo, gen->src[0], 1);
         } else {
            /* tmp.YW <- src.XZ */
            gen->dst = gen_element_offset(jc->devinfo, gen->dst, 1);
         }
      } else {
         /* Vertical and diagonal swaps take 4 instructions */
         gen->dst = gen_element_offset(jc->devinfo, gen->dst, I->simd_offs);
         gen->dst.region.hstride = 4;
         gen->src[0] =
            gen_element_offset(jc->devinfo, gen_restride(gen->src[0], 16, 4, 4),
                               I->simd_offs ^ jay_quad_swap_direction(I));
      }

      /* It's all NoMask anyway */
      gen->chan_offset = 0;
      break;

   case JAY_OPCODE_BROADCAST_IMM: {
      if (gen->src[0].file != GEN_IMM) {
         gen->src[0] = gen_restride(gen->src[0], 0, 1, 0);
      }
      break;
   }

   case JAY_OPCODE_SEND: {
      assert(
         (jay_is_null(I->src[1]) ||
          jay_is_imm(I->src[1]) ||
          I->src[1].file == J_ADDRESS) &&
         "if ex_desc is not null or immediate, it must be an address register");

      gen_operand ex_desc = to_gen_operand(s, I, 1);
      if (I->src[2].file == GATHER) {
         gen->src[0] = gen_retype(to_gen_operand(s, I, 2), GEN_TYPE_UD);
         gen->src[1] = gen_null();
      } else {
         gen->src[0] = gen_retype(to_gen_operand(s, I, 3), GEN_TYPE_UD);
         gen->src[1] = gen_retype(to_gen_operand(s, I, 4), GEN_TYPE_UD);
      }

      gen->opcode = jay_send_check_tdr(I) ? GEN_OP_SENDC : GEN_OP_SEND;
      gen->send.eot = jay_send_eot(I);
      gen->send.sfid = (gen_sfid) jay_send_sfid(I);
      gen->send.ex_bso = jay_send_bindless(I);
      gen->dst.type = GEN_TYPE_UD;

      if (jay_is_imm(I->src[0]))
         gen->send.desc_imm = jay_as_uint(I->src[0]);
      else
         gen->send.desc_is_reg = true;

      if (ex_desc.file == GEN_IMM) {
         gen->send.ex_desc_imm = ex_desc.imm;
      } else {
         uint32_t ex_imm = jay_send_ex_desc_imm(I);
         gen->send.ex_desc_is_reg = true;
         gen->send.ex_desc_subnr = ex_desc.subnr;
         gen->send.ex_desc_imm_extra = ex_imm & INTEL_MASK(31, 12);
         gen->send.src1_len = gen_message_ex_desc_ex_mlen(jc->devinfo, ex_imm);
      }

      break;
   }

   /* On Gfx20+, the viewport index, render target array index, and facing
    * fields come together in consecutive words for each pair of subspans.
    * We use a <1;8,0>W region so that each pair of 4-lane subspans reads
    * the right value, and split to SIMD16 since the high subspans come
    * in a separate register.
    */
   case JAY_OPCODE_EXTRACT_SUBSPAN_INFO:
      gen->src[0] =
         gen_restride(gen_retype(gen->src[0], GEN_TYPE_UW), 1, 8, 0);
      gen->src[1] = gen_imm_uw(jay_extract_subspan_info_mask(I));
      break;

   case JAY_OPCODE_EXPAND_QUAD:
      gen->src[0] = gen_restride(gen->src[0], 1, 4, 0);
      break;

   case JAY_OPCODE_OFFSET_PACKED_PIXEL_COORDS:
      jay_foreach_src(I, nr) {
         assert(I->src[nr].file != GPR ||
                jay_def_stride(s, I->src[nr]) <= JAY_STRIDE_4);
      }

      gen->exec_size *= 2;
      gen->chan_offset = 0;
      gen->dst = gen_retype(gen->dst, GEN_TYPE_UW);
      if (jay_is_imm(I->src[1])) {
         gen->src[0] = gen_retype(gen->src[0], GEN_TYPE_UW);
         gen->src[1] = gen_imm_uv(0x11100100);
      } else {
         gen_operand new_src1 = gen_retype(gen->src[0], GEN_TYPE_UW);
         gen->src[0] =
            gen_restride(gen_retype(gen->src[1], GEN_TYPE_UW), 0, 8, 1);
         gen->src[1] = new_src1;
      }
      break;

   case JAY_OPCODE_COARSE_PIXEL_CORNERS:
      gen->exec_size = 16;
      gen->chan_offset = 0;
      gen->dst = gen_retype(gen->dst, GEN_TYPE_UW);
      gen->src[0] = gen_retype(gen->src[0], GEN_TYPE_UW);
      gen->src[1] = gen_imm_uv(0xfff00f00);
      break;

   case JAY_OPCODE_LANE_ID_8:
      gen->src[0] = gen_imm_uv(0x76543210 + 0x11111111 * jay_lane_id_8_base(I));
      break;

   case JAY_OPCODE_EXTRACT_BYTE_PER_8LANES: {
      gen->src[0] =
         gen_restride(gen_retype(gen->src[0], GEN_TYPE_UB), 1, 8, 0);
      break;
   }

   case JAY_OPCODE_SHR_ODD_SUBSPANS_BY_4:
      gen->src[1] = gen_imm_uv(0x44440000);
      break;

   case JAY_OPCODE_MUL_32_PART:
      gen->src[1] = gen_subscript(jc->devinfo, gen->src[1], GEN_TYPE_UW, 0);
      break;

   case JAY_OPCODE_MACL:
   case JAY_OPCODE_MACH:
      assert(jc->devinfo->ver < 35);
      gen->acc_wr_control = jc->devinfo->ver < 20;
      break;

   case JAY_OPCODE_MOV_INDIRECT:
      /* UGPR broadcasts are both useless (degrading to a plain move) and would
       * generate incorrect code (since we do not zero out the offset). Just
       * assert that we don't see them, we handled them during isel.  Sub-dword
       * reads can select a byte or word within a scalar UGPR.
       */
      assert(I->src[0].file == GPR ||
             (I->src[0].file == UGPR &&
              (jay_num_values(I->src[0]) > 1 ||
               jay_type_size_bits(I->type) < 32)));

      assert(!jay_mov_indirect_lane_stride(I) || I->src[0].file == GPR);

      gen->src[0] = gen_grf(0, I->src[1].reg);
      gen->src[0].type = to_gen_reg_type(I->type);
      gen->src[0].indirect = true;
      gen->src[0].addr_imm = 0;

      if (jay_num_regs(I->src[1]) * 2 > MAX2(jay_type_size_B(I->type), 2)) {
         gen->src[0].region.vstride = GEN_VSTRIDE_ONE_DIMENSIONAL;
      } else if (jay_mov_indirect_lane_stride(I)) {
         gen->src[0] =
            gen_restride(gen->src[0], 32 / jay_type_size_bits(I->type), 1, 0);
      } else {
         gen->src[0] = gen_restride(gen->src[0], 0, 1, 0);
      }
      break;

   case JAY_OPCODE_MOVI: {
      unsigned base_B = jay_reg_offset_B(s, I, 0);
      unsigned grf_size = jay_grf_size_B(s);

      assert(jay_type_size_bits(I->type) == 32);
      /* a0.n[5:0] + imm[5:0] wraps within the GRF, so the data must not
       * cross a GRF boundary.
       */
      assert(base_B % grf_size + 4 * s->dispatch_width <= grf_size);

      gen->src[0] = gen_grf(0, I->src[1].reg);
      gen->src[0].type = GEN_TYPE_UD;
      gen->src[0].indirect = true;
      gen->src[0].addr_imm = 0;
      gen->src[0] = gen_restride(gen->src[0], 1, 1, 0);
      assert(base_B <= UINT16_MAX);
      gen->src[1] = gen_imm_uw(base_B);
      break;
   }

   case JAY_OPCODE_HALT:
      if (jay_halt_predicate_all(I)) {
         assert(I->predication);
         gen->pred_control =
            jc->devinfo->ver >= 20 ? GEN_PREDICATE_XE2_ALL : GEN_PREDICATE_ALLV;
      }
      break;

   case JAY_OPCODE_DPAS: {
      gen_reg_type acc_type = to_gen_reg_type(jay_dpas_acc_type(I));
      gen_reg_type src_type = to_gen_reg_type(jay_dpas_src_type(I));

      gen->dst = gen_retype(gen->dst, acc_type);
      gen->src[0] = gen_retype(gen->src[0], acc_type);
      gen->src[1] = gen_retype(gen->src[1], src_type);
      gen->src[2] = gen_retype(gen->src[2], src_type);

      gen->dpas.sdepth = jay_dpas_sdepth(I);
      gen->dpas.rcount = jay_dpas_rcount(I);
      gen->exec_size = jc->devinfo->ver >= 20 ? 16 : 8;
      break;
   }

   case JAY_OPCODE_SLICE_VNNI: {
      const bool from_vnni = jay_slice_vnni_from_vnni(I);
      const unsigned cluster_size = jay_slice_vnni_cluster_size(I);
      const unsigned packing = 2;
      const unsigned de = jay_slice_vnni_index(I);
      assert(cluster_size > 0 && de < packing);

      const uint8_t src_byte_offsets[2] = {
         jay_slice_vnni_src_byte_offset0(I),
         jay_slice_vnni_src_byte_offset1(I),
      };

      gen->dst = gen_retype(
         gen_byte_offset(jc->devinfo, gen->dst, de * 2), GEN_TYPE_UW);
      gen->dst = gen_restride(gen->dst, 0, 0, 2);

      gen_operand src = to_gen_operand(s, I, de);
      src = gen_retype(src, GEN_TYPE_UW);
      src = gen_byte_offset(jc->devinfo, src, src_byte_offsets[de]);

      if (from_vnni) {
         const unsigned width = cluster_size / packing;
         const unsigned hstride = packing * packing;
         src = gen_restride(src, 1, width, hstride);
      } else {
         const unsigned vstride =
            gen->exec_size > cluster_size ? 2 * cluster_size : cluster_size;
         src = gen_restride(src, vstride, cluster_size, 1);
      }

      gen->src[0] = src;
      break;
   }

   case JAY_OPCODE_SLICE_REPACK: {
      const unsigned elem_bits = 32 >> jay_slice_repack_factor_log2(I);
      unsigned idx = jay_slice_repack_index(I) * gen->exec_size;
      const unsigned unpacked_B = idx * 4;
      const unsigned packed_B = idx * (elem_bits / 8);
      gen_reg_type t = to_gen_reg_type(jay_type(JAY_TYPE_U, elem_bits));

      gen_operand *unpacked = &gen->src[0];
      gen_operand *packed = &gen->dst;

      if (jay_slice_repack_unpack(I))
         SWAP(unpacked, packed);

      *packed = gen_retype(gen_byte_offset(jc->devinfo, *packed, packed_B), t);
      *unpacked =
         gen_retype(gen_byte_offset(jc->devinfo, *unpacked, unpacked_B), t);

      if (elem_bits == 16)
         *unpacked = gen_restride(*unpacked, 4, 2, 2);
      else if (elem_bits == 8)
         *unpacked = gen_restride(*unpacked, 8, 2, 4);

      break;
   }

   default:
      break;
   }

   static_assert(GEN_OP_ILLEGAL == 0);
   if (!gen->opcode) {
      jay_print_inst(stderr, f, (jay_inst *) I);
      UNREACHABLE("Unhandled opcode");
   }
}

intel_shader_bin *
jay_to_binary(jay_shader *s,
              void *const_data,
              size_t const_data_size,
              bool debug)
{
   intel_shader_bin *bin = rzalloc(s, intel_shader_bin);
   bin->info = s->info;
   void *mem_ctx = ralloc_context(NULL);

   int total_gen_insts = 0;
   jay_foreach_function(s, f) {
      jay_inst *last = NULL;

      jay_foreach_block(f, block) {
         jay_foreach_inst_in_block_safe(block, I) {
            total_gen_insts++;

            /* Workaround for an issue with branch prediction for WHILE
             * instructions that may lead to misrendering or GPU hangs.
             * See HSDs 22020521218 and 16026360541.
             */
            if (I->op == JAY_OPCODE_WHILE &&
                (last && jay_op_is_control_flow(last->op)) &&
                s->devinfo->ver >= 20) {

               jay_builder b = jay_init_builder(f, jay_before_inst(I));
               jay_NOP(&b);
               total_gen_insts++;
            }

            last = I;

            /* Apply suboffsets first to avoid issues with u8->u32 strides */
            if (I->op == JAY_OPCODE_CVT) {
               unsigned type_size_B =
                  jay_type_size_bits(jay_cvt_src_type(I)) / 8;

               if (type_size_B < 4) {
                  unsigned index_B = jay_cvt_index(I) * type_size_B;
                  I->src[0].reg += index_B / 2;

                  if (jay_num_values(I->src[0]) == 2) {
                     I->src[0].num_values_m1 = 0;
                  }

                  jay_set_cvt_index(I, index_B & 1);
               }
            }
         }
      }
   }

   const unsigned max_code_size = total_gen_insts * GEN_INST_BYTES;
   const unsigned output_capacity =
      const_data_size > 0 ? align(max_code_size, 32) + const_data_size :
                            max_code_size;

   struct jay_codegen jc = {
      .devinfo = s->devinfo,
      .insts = rzalloc_array(mem_ctx, gen_inst, total_gen_insts),
      .insts_cap = total_gen_insts,
      .output = rzalloc_size(bin, output_capacity),
      .halt_target_offset = -1,
   };
   util_dynarray_init(&jc.loop_stack, mem_ctx);
   util_dynarray_init(&jc.relocs, bin);

   int code_size;

   /* TODO: Multifunction properly */
   jay_foreach_function(s, f) {
      jay_foreach_block(f, block) {
         if (block->physical_loop_header) {
            util_dynarray_append(&jc.loop_stack, jc.num_insts);
         }

         if (block->eot_halt_target) {
            jc.halt_target_offset = jc.num_insts;
         }

         jay_foreach_inst_in_block(block, I) {
            // jay_print_inst(stderr, f, (jay_inst *) I);

            assert(jc.num_insts < jc.insts_cap);
            emit(&jc, &jc.insts[jc.num_insts++], f, I);
         }
      }
   }

   assert(util_dynarray_num_elements(&jc.loop_stack, int) == 0);

   for (int i = 0; i < jc.num_insts; i++) {
      gen_inst *gen = &jc.insts[i];

      /* TODO: Check if jay still needs this normalization. */
      if (gen->dst.region.hstride == 0)
         gen->dst.region.hstride = 1;

      /* TODO: Check if jay still needs this normalization. */
      if ((gen->src[2].file == GEN_GRF || gen->src[2].file == GEN_ARF) &&
          gen->src[2].region.hstride == 0 &&
          gen->src[2].region.width == 1 &&
          gen->src[2].region.vstride == 1)
         gen->src[2] = gen_restride(gen->src[2], 8, 8, 1);

      /* Once all lanes are demoted, HALT jumps to the EOT block. The UIP
       * points there too, so whichever target the HW takes, the thread ends
       * at the EOT. Which lanes are enabled in that block afterwards is not
       * known, so don't rely on the lane masking there.
       *
       * Pointing the UIP past the end of the program instead should keep
       * every lane disabled in that block, making the masking predictable.
       * In testing that hangs unless a dummy EOT is placed at the UIP
       * target, which costs an extra instruction, so we do not do it for now.
       */
      if (gen->opcode == GEN_OP_HALT) {
         assert(jc.halt_target_offset != -1);
         gen->src[0] = gen_imm_d((jc.halt_target_offset - i) * 16);
         gen->src[1] = gen->src[0];
      }
   }

   gen_finish_structured_cf(jc.insts, jc.num_insts, -1);

   const unsigned num_relocs =
      util_dynarray_num_elements(&jc.relocs, struct intel_shader_reloc);

   int *inst_offsets =
      num_relocs > 0 ? rzalloc_array(mem_ctx, int, jc.num_insts) : NULL;

   gen_encode_params enc_params = {
      .devinfo = jc.devinfo,
      .compact_all = !INTEL_DEBUG(DEBUG_NO_COMPACTION),
#ifdef NDEBUG
      .skip_validation = true,
#endif
      .insts = jc.insts,
      .num_insts = jc.num_insts,
      .mem_ctx = bin,
      .raw_bytes = jc.output,
      .raw_bytes_size = max_code_size,
      .encoded_offsets = inst_offsets,
   };

   bool encoded = gen_encode(&enc_params);
   if (!encoded) {
      gen_print_params print_params = {
         .devinfo = jc.devinfo,
         .fp = stderr,
         .insts = jc.insts,
         .num_insts = jc.num_insts,
         .errors = enc_params.errors,
         .num_errors = enc_params.num_errors,
      };
      gen_print(&print_params);
      ralloc_free(mem_ctx);
      UNREACHABLE("invalid assembly");
   }

   code_size = enc_params.raw_bytes_size;
   jc.output_size = code_size;

   /* Update reloc offsets to use the actual encoded offsets, which
    * will account for instruction compaction.
    */
   for (unsigned i = 0; i < num_relocs; i++) {
      struct intel_shader_reloc *reloc =
         util_dynarray_element(&jc.relocs, struct intel_shader_reloc, i);
      assert(reloc->type == INTEL_SHADER_RELOC_TYPE_MOV_IMM);
      assert(reloc->offset % GEN_INST_BYTES == 0);

      unsigned inst_idx = reloc->offset / GEN_INST_BYTES;
      assert(inst_idx < (unsigned) jc.num_insts);

      reloc->offset = inst_offsets[inst_idx];
   }

   if (debug || s->archiver) {
      gen_print_params print_params = {
         .devinfo = jc.devinfo,
         .insts = jc.insts,
         .num_insts = jc.num_insts,
         .raw_bytes = jc.output,
         .raw_bytes_size = code_size,
      };

      if (debug) {
         print_params.fp = stderr;
         gen_print(&print_params);
      }

      if (s->archiver) {
         print_params.fp = debug_archiver_start_file(
            s->archiver, ralloc_asprintf(s, "GEN%u/0", s->dispatch_width));
         gen_print(&print_params);
         debug_archiver_finish_file(s->archiver);

         FILE *bin_dump = debug_archiver_start_file(
            s->archiver, ralloc_asprintf(s, "BIN%u/0", s->dispatch_width));
         fwrite(jc.output, 1, jc.output_size, bin_dump);
         debug_archiver_finish_file(s->archiver);
      }
   }

   assert(bin->info.const_data_size == 0);
   if (const_data_size > 0) {
      unsigned offset = align(jc.output_size, 32);
      assert(offset + const_data_size <= output_capacity);
      memcpy(jc.output + offset, const_data, const_data_size);
      jc.output_size = offset + const_data_size;
      bin->info.const_data_size = const_data_size;
      bin->info.const_data_offset = offset;
   }

   bin->code = jc.output;
   bin->code_size = jc.output_size;
   bin->relocs = jc.relocs.data;
   bin->num_relocs = num_relocs;

   ralloc_free(mem_ctx);
   return bin;
}
