/*
 * Copyright 2026 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include "compiler/brw/brw_eu_defines.h"
#include "util/hash_table.h"
#include "util/lut.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/sparse_bitset.h"
#include "util/u_math.h"
#include "jay_builder.h"
#include "jay_builder_opcodes.h"
#include "jay_ir.h"
#include "jay_opcodes.h"
#include "jay_private.h"

/**
 * Vectors need to be allocated to contiguous registers. This means that a value
 * cannot appear in multiple channels of an instruction, as register allocation
 * would need to assign the same value to locations <X+i> and <X+j>.
 *
 * If a value appears in multiple positions, we emit copies to legalize.
 */
static void
lower_contiguous_sources(jay_builder *b, jay_inst *I)
{
   b->cursor = jay_before_inst(I);
   uint32_t seen[JAY_MAX_DEF_LENGTH], nr_seen = 0;

   jay_foreach_src(I, s) {
      if (jay_num_values(I->src[s]) > 1 || I->op == JAY_OPCODE_SEND) {
         bool duplicate_vector = false;
         for (unsigned i = 0; i < s; ++i) {
            duplicate_vector |= jay_defs_equivalent(I->src[s], I->src[i]);
         }

         /* If the whole vector is reused as-is, there's no RA implication.
          * However, for SENDs the hardware bans repeated sources.
          */
         if (duplicate_vector && I->op != JAY_OPCODE_SEND) {
            continue;
         }

         jay_foreach_index(I->src[s], c, index) {
            /* Search for the index */
            unsigned i;
            for (i = 0; i < nr_seen && seen[i] != index; ++i) {
            }

            if (i == nr_seen) {
               /* Record a new index */
               assert(nr_seen < ARRAY_SIZE(seen));
               seen[nr_seen++] = index;
            } else {
               /* Insert a copy to access a duplicated index */
               jay_def copy =
                  jay_alloc_def(b, I->src[s].file,
                                jay_size_to_bits(I->src[s].size), 1);
               jay_def x = jay_extract(I->src[s], c);
               x.negate = x.abs = false; /* XXX: rework modifiers */
               jay_MOV(b, copy, x)->type =
                  JAY_TYPE_U | jay_size_to_bits(copy.size);
               jay_insert_channel(b, &I->src[s], c, copy);
            }
         }

         jay_replace_src(&I->src[s], I->src[s]);
      }
   }
}

static uint64_t
imm_key(enum jay_type T, uint32_t imm)
{
   /* We have separate keys per bitsize to model zero-extension issues and so on
    * properly.  We could optimize this but it doesn't really matter.
    */
   unsigned bits = jay_type_size_bits(T);
   return imm | ((uint64_t) bits << 32);
}

static jay_def
lower_imm_to_ugpr(jay_builder *b,
                  jay_inst *I,
                  unsigned s,
                  struct hash_table_u64 *constants)
{
   uint32_t imm = jay_as_uint(I->src[s]);
   enum jay_type T = jay_src_type(I, s);

   jay_inst *mov = _mesa_hash_table_u64_search(constants, imm_key(T, imm));
   if (mov)
      return jay_extract_range(mov->dst, 0, jay_type_vector_length(T));

   /* Try to use the lower 16-bits of a 32-bit constant we already emitted.
    *
    * TODO: It would be better to record constants 16-bits at a time and then
    * vectorize things as needed. But this is good for now.
    */
   if (jay_type_size_bits(T) == 16) {
      mov = _mesa_hash_table_u64_search(constants, imm_key(JAY_TYPE_U32, imm));
      if (mov) {
         b->cursor = jay_after_inst(mov);
         jay_def halves = jay_alloc_def(b, UGPR, 16, 2);
         jay_inst *unpack = jay_UNPACK(b, halves, mov->dst);
         jay_def half = jay_extract(halves, 0);
         _mesa_hash_table_u64_insert(constants, imm_key(T, imm), unpack);
         return half;
      }
   }

   /* Try to use source modifiers to reuse a constant if we can */
   if (T == JAY_TYPE_F32 && jay_has_src_mods(I, s)) {
      mov = _mesa_hash_table_u64_search(constants, imm_key(T, fui(-uif(imm))));
      if (mov)
         return jay_negate(mov->dst);
   }

   /* If this is a new constant, insert a move and cache it. Currently, we pool
    * constants per-function. Inserting everything at the start guarantees that
    * these moves dominate all their uses, although it hurts register pressure.
    * The spiller should rematerialize constants where necessary to ensure we
    * don't lose the wave, but we could still probably optimize this.
    */
   unsigned bits = jay_type_size_bits(T);
   jay_def x = jay_alloc_def(b, UGPR, MIN2(bits, 32), bits == 64 ? 2 : 1);
   mov = jay_MOV(b, x, imm);
   mov->type = JAY_TYPE_U | bits;
   _mesa_hash_table_u64_insert(constants, imm_key(T, imm), mov);
   return x;
}

bool
jay_try_swap_src01(jay_inst *I)
{
   if (I->op == JAY_OPCODE_SEL) {
      /* sel(a, b, p) = sel(b, a, !p) */
      I->src[2].negate ^= true;
   } else if (I->op == JAY_OPCODE_CMP || I->op == JAY_OPCODE_DEMOTE) {
      I->conditional_mod = gen_condition_swap_sources(I->conditional_mod);
   } else if (I->op == JAY_OPCODE_BFN) {
      jay_set_bfn_ctrl(I, util_lut3_swap_sources(jay_bfn_ctrl(I), 0, 1));
   } else if (!jay_opcode_infos[I->op]._2src_commutative) {
      /* Nothing to do for commutative, but otherwise we give up */
      return false;
   }

   SWAP(I->src[0], I->src[1]);
   return true;
}

/*
 * Instructions can only encode immediates in certain positions. Lower
 * immediates to moves where necessary.
 */
static void
lower_immediates(jay_builder *b, jay_inst *I, struct hash_table_u64 *constants)
{
   if (I->num_srcs == 0)
      return;

   /* Canonicalize compare-with-zero to increase freedom */
   if (I->op == JAY_OPCODE_CMP &&
       jay_is_zero(I->src[1]) &&
       jay_is_null(I->dst) &&
       I->type == JAY_TYPE_U32 &&
       !I->predication) {

      assert(!jay_is_null(I->cond_flag));
      I->op = JAY_OPCODE_MOV;
      jay_shrink_sources(I, 1);
   }

   /* One source supports immediates but the other does not, so swap. */
   unsigned nr_srcs = jay_num_isa_srcs(I);
   unsigned other = nr_srcs == 2 ? 0 : 1;
   if ((other < I->num_srcs && jay_is_imm(I->src[other])) &&
       !_mesa_hash_table_u64_search(constants,
                                    imm_key(jay_src_type(I, other),
                                            jay_as_uint(I->src[other])))) {
      if (I->op == JAY_OPCODE_MAD && jay_type_is_any_float(I->type)) {
         SWAP(I->src[1], I->src[2]);
      } else {
         jay_try_swap_src01(I);
      }
   }

   /* Immediates allowed only in certain cases, lower the rest */
   jay_foreach_src(I, s) {
      if (jay_is_imm(I->src[s])) {
         /* In general, one machine source cannot take an immediate */
         bool allowed = s < 3 && s != other;

         /* Eligible three-source instructions can have exactly one immediate
          * (src0 or src2) and it must be 16-bit.
          */
         if (nr_srcs == 3) {
            unsigned ver = b->shader->devinfo->ver;
            allowed &= I->op == JAY_OPCODE_BFN ||
                       I->op == JAY_OPCODE_ADD3 ||
                       I->op == JAY_OPCODE_MAD ||
                       I->op == JAY_OPCODE_DP4A_SS ||
                       I->op == JAY_OPCODE_DP4A_SU ||
                       I->op == JAY_OPCODE_DP4A_UU ||
                       (ver >= 12 && I->op == JAY_OPCODE_BFE);

            uint32_t imm = jay_as_uint(I->src[s]);
            bool is_int = !jay_type_is_any_float(I->type);

            /* Gen9 does not support 3-src immediates */
            allowed &= ver >= 11 &&
                       (is_int || I->type == JAY_TYPE_F16) &&
                       (imm == (uint16_t) imm ||
                        (jay_base_type(jay_src_type(I, s)) == JAY_TYPE_S &&
                         (int16_t) imm == (int32_t) imm));

            /* MAD/DP4A can have at most one immediate source on Gfx11 */
            allowed &= (ver >= 12 || s == 0 || !jay_is_imm(I->src[0])) ||
                       !(I->op == JAY_OPCODE_MAD ||
                         I->op == JAY_OPCODE_DP4A_SS ||
                         I->op == JAY_OPCODE_DP4A_SU ||
                         I->op == JAY_OPCODE_DP4A_UU);
         }

         /* SENDs have immediate messages descriptors but not payloads */
         if (I->op == JAY_OPCODE_SEND) {
            allowed = s < 2;
         }

         /* RA expects real register sources for pack/unpack.  GPR cases are
          * handled by lower_packing().
          */
         if (I->op == JAY_OPCODE_PACK || I->op == JAY_OPCODE_UNPACK) {
            allowed = I->dst.file == GPR;
         }

         if (!allowed) {
            I->src[s] = lower_imm_to_ugpr(b, I, s, constants);
         }
      }
   }
}

static void
lower_bf16_restrictions(jay_builder *b, jay_inst *I)
{
   /* BSpec 56640 disallows broadcast of bfloat16 scalar.
    * Insert a MOV to eliminate bfloat scalar broadcast.
    */
   jay_foreach_src(I, s) {
      bool is_bf16 = jay_src_type(I, s) == JAY_TYPE_BF16;
      bool is_broadcast = I->src[s].file == UGPR;
      if (is_bf16 && is_broadcast && I->dst.file != UGPR) {
         b->cursor = jay_before_inst(I);
         jay_def tmp = jay_alloc_def(b, GPR, 32, 1);
         jay_MOV(b, tmp, I->src[s]);
         jay_replace_src(&I->src[s], tmp);
      }
   }
}

/*
 * If multiple phis in a block read the same source, RA will need to insert at
 * least one copy regardless, but the messy resulting phi webs means RA will end
 * up inserting many copies (or even swaps). Instead, we lower away repeated
 * sources pre-RA by inserting that single copy preemptively, allowing RA's phi
 * web heuristics to do their job.
 *
 * This is less heavyhanded than a full CSSA lowering.
 */
static void
lower_repeated_phi_srcs(jay_function *f,
                        jay_block *block,
                        struct u_sparse_bitset *seen)
{
   jay_foreach_phi_src_in_block(block, phi) {
      unsigned idx = jay_index(phi->src[0]);
      if (u_sparse_bitset_test(seen, idx)) {
         jay_builder b = jay_init_builder(f, jay_after_block_logical(block));
         jay_def repl = jay_alloc_def(&b, phi->src[0].file,
                                      jay_size_to_bits(phi->src[0].size), 1);
         jay_inst *mov = jay_MOV(&b, repl, phi->src[0]);
         mov->type = JAY_TYPE_U | jay_size_to_bits(repl.size);
         if (jay_is_flag(phi->src[0])) {
            mov->type = jay_flag_type(f);
         }

         jay_replace_src(&phi->src[0], repl);
      } else {
         u_sparse_bitset_set(seen, idx);
      }
   }

   u_sparse_bitset_clear_all(seen);
}

static void
lower_send_desc_address_registers(jay_builder *b, jay_inst *I)
{
   if (I->op != JAY_OPCODE_SEND)
      return;

   for (unsigned i = 0; i < 2; ++i) {
      if (jay_is_null(I->src[i]))
         continue;

      /* desc/ex_desc should have been in a UGPR so we could have more easily
       * performed optimizations with it. It doesn't need to be an address
       * register yet since we're moving it to one here.
       */
      assert(jay_is_uniform(I->src[i]));

      b->cursor = jay_before_inst(I);
      jay_def tmp = jay_alloc_def(b, J_ADDRESS, 32, 1);

      if (i == 0 || !jay_send_bindless(I)) {
         jay_PACK_MLEN(b, tmp, I->src[i], jay_null());
      } else {
         /* We are using both an address register and the immediate portion of
          * the SEND instruction. The message length will be packed into the
          * immediate, so no PACK_MLEN is needed for the address register.
          */
         jay_MOV(b, tmp, I->src[i]);
      }

      jay_replace_src(&I->src[i], tmp);
   }
}

/*
 * Add any necessary MOVs for PACK and UNPACK sources so that when 16-bit
 * lowering happens (after partitioning and spilling), no new defs need to
 * be allocated.
 */
static void
lower_packing(jay_function *f)
{
   /* Map each UNPACK output to its 32-bit source and half:
    *
    *    r1:r2 = unpack.u16 r0   -->   r1 = {r0, 0}, r2 = {r0, 1}
    */
   uint64_t *unpack_alias = calloc(f->ssa_alloc, sizeof(*unpack_alias));

   jay_foreach_inst_in_func(f, block, I) {
      if (I->op == JAY_OPCODE_UNPACK) {
         if (I->src[0].file != I->dst.file) {
            jay_builder b = jay_init_builder(f, jay_before_inst(I));
            jay_def def = jay_alloc_def(&b, I->dst.file, 32, 1);
            jay_MOV(&b, def, I->src[0]);
            jay_replace_src(&I->src[0], def);
         }

         uint32_t src_idx = jay_index(I->src[0]);
         jay_foreach_comp(I->dst, c) {
            unpack_alias[jay_channel(I->dst, c)] =
               ((uint64_t) src_idx << 1) | c;
         }
      } else if (I->op == JAY_OPCODE_PACK) {
         assert(I->dst.file == GPR || I->dst.file == UGPR ||
                I->dst.file == FLAG);
         jay_builder b = jay_init_builder(f, jay_before_inst(I));
         enum jay_file src_file = I->uniform ? UGPR : GPR;

         if (I->src[0].file != src_file || I->src[1].file != src_file) {
            for (unsigned s = 0; s < 2; ++s) {
               if (I->src[s].file != src_file) {
                  jay_def def = jay_alloc_def(&b, src_file, 16, 1);
                  jay_MOV(&b, def, I->src[s])->type = JAY_TYPE_U16;
                  jay_replace_src(&I->src[s], def);
               }
            }
         } else {
            /* Both sources are pre-existing defs in src_file.  Split
             * duplicates so 16-bit lowering can form a valid collect:
             *
             *    r5 = pack.u32 r1, r1   -->   r6 = mov.u16 r1
             *                                 r5 = pack.u32 r1, r6
             *
             * Distinct UNPACKs of the same 32-bit half will also be remapped
             * to the same SSA index by 16-bit lowering, so split those too.
             */
            uint32_t s0 = jay_index(I->src[0]);
            uint32_t s1 = jay_index(I->src[1]);
            if (s0 == s1 ||
                (unpack_alias[s0] && unpack_alias[s0] == unpack_alias[s1])) {
               jay_def copy = jay_alloc_def(&b, src_file, 16, 1);
               jay_MOV(&b, copy, I->src[1])->type = JAY_TYPE_U16;
               jay_replace_src(&I->src[1], copy);
            }
         }
      }
   }

   free(unpack_alias);
}

void
jay_lower_pre_ra(jay_shader *s)
{
   struct hash_table_u64 *constants = _mesa_hash_table_u64_create(NULL);

   jay_foreach_function(s, f) {
      /* If we prioritize instruction count, pool constants per function. If we
       * prioritize register pressure, pool per block. This is a heuristic fed
       * by the pressure scheduler. When we have a more competent remat story,
       * this heuristic can hopefully go away but it helps a lot right now.
       */
      _mesa_hash_table_u64_clear(constants);

      struct u_sparse_bitset phi_srcs;
      u_sparse_bitset_init(&phi_srcs, f->ssa_alloc, NULL);
      bool needs_lower_packing = false;

      jay_foreach_block(f, block) {
         if (f->prioritize_pressure) {
            _mesa_hash_table_u64_clear(constants);
         }

         jay_foreach_inst_in_block(block, I) {
            jay_builder b = { .shader = s, .func = f };

            lower_send_desc_address_registers(&b, I);

            lower_bf16_restrictions(&b, I);

            /* We use predicated-default with flags to optimize OR/AND of
             * booleans. RA forcibly ties the flags for this case, so insert
             * copies to legalize that. These copies are usually coalesced.
             */
            if (I->predication > 1) {
               b.cursor = jay_before_inst(I);
               jay_def copy =
                  jay_alloc_def(&b, FLAG, jay_type_size_bits(jay_flag_type(f)),
                                1);
               jay_MOV(&b, copy, I->src[I->num_srcs - 1])->type =
                  jay_flag_type(f);
               assert(jay_defs_equivalent(I->src[I->num_srcs - 1],
                                          I->src[I->num_srcs - 2]));
               jay_replace_src(&I->src[I->num_srcs - 1], copy);
               jay_replace_src(&I->src[I->num_srcs - 2], copy);
            }

            /* lower_immediates must be last since it consumes I */
            lower_contiguous_sources(&b, I);
            b.cursor = f->prioritize_pressure ? jay_before_inst(I) :
                                                jay_before_function(f);
            lower_immediates(&b, I, constants);
            needs_lower_packing |=
               I->op == JAY_OPCODE_PACK ||
               (I->op == JAY_OPCODE_UNPACK && I->src[0].file != I->dst.file);
         }

         lower_repeated_phi_srcs(f, block, &phi_srcs);
      }

      if (needs_lower_packing) {
         lower_packing(f);
      }

      u_sparse_bitset_free(&phi_srcs);
   }

   _mesa_hash_table_u64_destroy(constants);
}
