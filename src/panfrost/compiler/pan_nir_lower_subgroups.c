/*
 * Copyright (C) 2026 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "panfrost/model/pan_model.h"
#include "nir.h"
#include "pan_nir.h"

static nir_def *
inactive_val_for_reduce_op(nir_builder *b, nir_op op, unsigned bit_size)
{
   nir_const_value ident_const = nir_alu_binop_identity(op, bit_size);
   return nir_build_imm(b, 1, bit_size, &ident_const);
}

static unsigned
select_bit_size_for_reduction_op(nir_op op, unsigned bit_size)
{
   /* IMUL.v4i8 doesn't work because we don't have a proper inactive value for
    * it. We need to upgrade to i16. */
   if (bit_size == 8 && op == nir_op_imul)
      return 16;

   return bit_size;
}

static unsigned
get_cluster_size(nir_intrinsic_instr *intr, unsigned arch_major)
{
   unsigned subgroup_size = pan_subgroup_size(arch_major);
   unsigned cluster_size = nir_intrinsic_cluster_size(intr);

   /* Enforced at the VTN level. */
   assert(util_is_power_of_two_or_zero(cluster_size));

   if (!cluster_size)
      return subgroup_size;

   /* Clamp instead of crashing when we have a cluster size that's bigger than
    * the subgroup size. */
   return MIN2(cluster_size, subgroup_size);
}

static nir_def *
lower_reduce_op(nir_builder *b, nir_intrinsic_instr *intr,
                unsigned arch_major)
{
   unsigned subgroup_size = pan_subgroup_size(arch_major);
   unsigned cluster_size = get_cluster_size(intr, arch_major);
   nir_op op = nir_intrinsic_reduction_op(intr);
   nir_alu_type base_type =
      nir_alu_type_get_base_type(nir_op_infos[op].output_type);
   unsigned selected_bit_size =
      select_bit_size_for_reduction_op(op, intr->def.bit_size);
   nir_def *this_lane_val = nir_convert_to_bit_size(
      b, intr->src[0].ssa, base_type, selected_bit_size);

   nir_def *inactive_val =
      nir_replicate(b, inactive_val_for_reduce_op(b, op, selected_bit_size),
                    intr->num_components);

   /* For a cluster size of 2, the extra conditional is pure overhead since
    * we get our result in just one step anyway. For a cluster of 4, we're
    * trading 2 CLPER+<OP> for a WMASK+ICMP+BRANCH sequence in the best
    * case scenario, but that's at cost of instruction shader count.
    * Note that LANE_OP_ACCUM only requires that the first active lane
    * starts at zero and that any further active lanes are contiguous. The
    * constraints are also per cluster not per warp, but optimizing for these
    * cases involves more complicated tests which in turn involves more
    * instructions, at which point the benefits are less obvious, so we keep
    * things simple and test for full occupancy.
    */
   nir_def *use_accum =
      cluster_size < 8 ? nir_imm_false(b)
                       : nir_ieq_imm(b, nir_ballot(b, 1, 32, nir_imm_true(b)),
                                     BITFIELD_MASK(subgroup_size));
   nir_def *fast_lane_accum = this_lane_val;
   nir_def *slow_lane_accum = this_lane_val;

   nir_push_if(b, use_accum);
   {
      const unsigned steps = util_logbase2(cluster_size);

      for (unsigned i = 0; i < steps; i++) {
         nir_def *other_lane_accum = nir_clper_accum_pan(
            b, selected_bit_size, fast_lane_accum, nir_imm_intN_t(b, 1 << i, 8),
            inactive_val,
            .cluster_size = cluster_size == subgroup_size ? 0 : cluster_size);

         fast_lane_accum =
            nir_build_alu2(b, op, fast_lane_accum, other_lane_accum);
      }
   }
   nir_push_else(b, NULL);
   {
      for (unsigned i = 1; i < cluster_size; i++) {
         nir_def *other_lane_val = nir_clper_rotate_pan(
            b, selected_bit_size, this_lane_val, nir_imm_intN_t(b, i, 8),
            inactive_val,
            .cluster_size = cluster_size == subgroup_size ? 0 : cluster_size);

         slow_lane_accum =
            nir_build_alu2(b, op, slow_lane_accum, other_lane_val);
      }
   }
   nir_pop_if(b, NULL);
   nir_def *this_lane_accum = nir_if_phi(b, fast_lane_accum, slow_lane_accum);

   return nir_convert_to_bit_size(b, this_lane_accum, base_type,
                                  intr->def.bit_size);
}

static nir_def *
lower_scan_op(nir_builder *b, nir_intrinsic_instr *intr, unsigned subgroup_size)
{
   nir_op op = nir_intrinsic_reduction_op(intr);
   nir_alu_type base_type =
      nir_alu_type_get_base_type(nir_op_infos[op].output_type);
   unsigned selected_bit_size =
      select_bit_size_for_reduction_op(op, intr->def.bit_size);
   nir_def *this_lane_val = nir_convert_to_bit_size(
      b, intr->src[0].ssa, base_type, selected_bit_size);
   nir_def *inactive_val =
      nir_replicate(b, inactive_val_for_reduce_op(b, op, selected_bit_size),
                    intr->num_components);
   nir_def *this_lane_accum = intr->intrinsic == nir_intrinsic_exclusive_scan
                                 ? inactive_val
                                 : this_lane_val;

   /* We add every other lane value coming before us. The shift operator
    * doesn't wrap, meaning we'll get the inactive value when we're outside
    * of the subgroup bounds.
    * TODO: add a fast version when all lanes of a warp are active, similar to
    * what we do in lower_reduce_op(). */
   for (int shift = -subgroup_size + 1; shift < 0; shift++) {
      nir_def *other_lane_val =
         nir_clper_shift_pan(b, selected_bit_size, this_lane_val,
                             nir_imm_intN_t(b, shift, 8), inactive_val);

      this_lane_accum = nir_build_alu2(b, op, this_lane_accum, other_lane_val);
   }

   return nir_convert_to_bit_size(b, this_lane_accum, base_type,
                                  intr->def.bit_size);
}

static nir_def *
lower_quad_swap(nir_builder *b, nir_intrinsic_instr *intr, unsigned arch_ver)
{
   unsigned mask;

   switch (intr->intrinsic) {
   case nir_intrinsic_quad_swap_horizontal:
      mask = 1;
      break;
   case nir_intrinsic_quad_swap_vertical:
      mask = 2;
      break;
   case nir_intrinsic_quad_swap_diagonal:
      mask = 3;
      break;
   default:
      UNREACHABLE("Unhandled quad intrinsic");
   }

   /* CLPER(lane_op=XOR) was introduced in v7.2. */
   if (arch_ver >= PAN_PROD_ID(7, 2, 0)) {
      return nir_clper_xor_pan(
         b, intr->def.bit_size, intr->src[0].ssa, nir_imm_intN_t(b, mask, 8),
         nir_undef(b, intr->num_components, intr->def.bit_size),
         .cluster_size = 4);
   }

   /* On earlier versions, we emit a bcsel ladder of constant CLPERs. */
   nir_def *lane = nir_iand_imm(b, nir_load_subgroup_invocation(b), 3);
   nir_def *res = nir_clper_pan(
      b, intr->def.bit_size, intr->src[0].ssa, nir_imm_intN_t(b, mask, 8),
      nir_undef(b, intr->num_components, intr->def.bit_size),
      .cluster_size = 4);
   for (unsigned i = 1; i < 4; ++i) {
      res = nir_bcsel(
         b, nir_ieq_imm(b, lane, i),
         nir_clper_pan(b, intr->def.bit_size, intr->src[0].ssa,
                       nir_imm_intN_t(b, i ^ mask, 8),
                       nir_undef(b, intr->num_components, intr->def.bit_size),
                       .cluster_size = 4),
         res);
   }

   return res;
}

static bool
lower_subgroup_op(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   uint32_t gpu_prod_id = *((unsigned *)data);
   uint32_t arch_ver = gpu_prod_id & PAN_PROD_ID_ARCH_MASK;
   unsigned arch_major = PAN_PROD_ID_ARCH_MAJOR(gpu_prod_id);
   nir_def *res;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_subgroup_id: {
      nir_def *local_id = nir_load_local_invocation_id(b);
      nir_def *local_size = nir_load_workgroup_size(b);

      /* local_id.x + local_size.x * (local_id.y + local_size.y * local_id.z) */
      nir_def *flat_local_id =
         nir_iadd(b, nir_channel(b, local_id, 0),
                  nir_imul(b, nir_channel(b, local_size, 0),
                           nir_iadd(b, nir_channel(b, local_id, 1),
                                    nir_imul(b, nir_channel(b, local_size, 1),
                                             nir_channel(b, local_id, 2)))));

      /* nir_udiv_imm with a power of two divisor, which pan_subgroup_size is,
       * will construct a right shift instead of an udiv. */
      res = nir_udiv_imm(b, flat_local_id, pan_subgroup_size(arch_major));
      break;
   }

   case nir_intrinsic_load_num_subgroups: {
      unsigned subgroup_size = pan_subgroup_size(arch_major);
      nir_def *local_size = nir_load_workgroup_size(b);
      /* workgroup_size.x * workgroup_size.y * workgroup_size.z */
      nir_def *workgroup_size =
         nir_imul(b,
                  nir_imul(b, nir_channel(b, local_size, 0),
                           nir_channel(b, local_size, 1)),
                  nir_channel(b, local_size, 2));
      /*
       * DIV_ROUND_UP(workgroup_size, subgroup_size). subgroup_size is a power
       * of two, so nir_udiv_imm lowers the division to a right shift. Using the
       * runtime workgroup size (like load_subgroup_id above) keeps this correct
       * for kernels with a variable local size.
       */
      res = nir_udiv_imm(b, nir_iadd_imm(b, workgroup_size, subgroup_size - 1),
                         subgroup_size);
      break;
   }

   case nir_intrinsic_shuffle:
      /* If the lane is divergent, we can't lower to CLPER(op=NONE). */
      if (nir_src_is_divergent(&intr->src[1]))
         return false;

      FALLTHROUGH;
   case nir_intrinsic_read_invocation:
      res = nir_clper_pan(
         b, intr->def.bit_size, intr->src[0].ssa, nir_u2u8(b, intr->src[1].ssa),
         nir_undef(b, intr->def.num_components, intr->def.bit_size));
      break;

   case nir_intrinsic_reduce:
      /* Generic lowering is better for boolean types. */
      if (intr->def.bit_size == 1)
         return false;

      /* Reduction ops are lowered to CLPER(lane_op=ROTATE) which was
       * introduced in v9. */
      if (arch_ver < PAN_PROD_ID(9, 0, 0))
         return false;

      res = lower_reduce_op(b, intr, arch_major);
      break;

   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_exclusive_scan:
      /* Generic lowering is better for boolean types. */
      if (intr->def.bit_size == 1)
         return false;

      /* Scan ops are lowered to  CLPER(lane_op=SHIFT) which was introduced in
       * v7.2. */
      if (arch_ver < PAN_PROD_ID(7, 2, 0))
         return false;

      res = lower_scan_op(b, intr, pan_subgroup_size(arch_major));
      break;

   case nir_intrinsic_quad_broadcast:
      /* CLPER(lane_op=NONE) is always supported but the lane needs to be
       * invariant across the warp. */
      if (nir_src_is_divergent(&intr->src[1]))
         return false;

      res = nir_clper_pan(
         b, intr->def.bit_size, intr->src[0].ssa, nir_u2u8(b, intr->src[1].ssa),
         nir_undef(b, intr->num_components, intr->def.bit_size),
         .cluster_size = 4);
      break;

   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
      res = lower_quad_swap(b, intr, arch_ver);
      break;

   case nir_intrinsic_rotate: {
      unsigned cluster_size = get_cluster_size(intr, arch_major);

      if (cluster_size == 1) {
         res = intr->src[0].ssa;
         break;
      }

      /* CLPER(lane_op=ROTATE) was added in v9. If the lane source is divergent,
       * we can't guarantee invariance across the warp. */
      if (arch_ver < PAN_PROD_ID(9, 0, 0) ||
          nir_src_is_divergent(&intr->src[1]))
         return false;

      res = nir_clper_rotate_pan(
         b, intr->def.bit_size, intr->src[0].ssa, nir_u2u8(b, intr->src[1].ssa),
         nir_undef(b, intr->num_components, intr->def.bit_size),
         .cluster_size =
            cluster_size == pan_subgroup_size(arch_major) ? 0 : cluster_size);
      break;
   }

   case nir_intrinsic_shuffle_xor:
      /* CLPER(lane_op=XOR was added in v7. If the lane source is divergent, we
       * can't guarantee invariance across the warp. */
      if (arch_ver < PAN_PROD_ID(7, 2, 0) ||
          nir_src_is_divergent(&intr->src[1]))
         return false;

      res = nir_clper_xor_pan(
         b, intr->def.bit_size, intr->src[0].ssa, nir_u2u8(b, intr->src[1].ssa),
         nir_undef(b, intr->num_components, intr->def.bit_size));
      break;

   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_down: {
      /* CLPER(lane_op=SHIFT was added in v7. If the lane source is divergent, we
       * can't guarantee invariance across the warp. */
      if (arch_ver < PAN_PROD_ID(7, 2, 0) ||
          nir_src_is_divergent(&intr->src[1]))
         return false;

      nir_def *shift = intr->intrinsic == nir_intrinsic_shuffle_down
                          ? intr->src[1].ssa
                          : nir_ineg(b, intr->src[1].ssa);

      res = nir_clper_shift_pan(
         b, intr->def.bit_size, intr->src[0].ssa, nir_i2i8(b, shift),
         nir_undef(b, intr->num_components, intr->def.bit_size));
      break;
   }

   default:
      return false;
   }

   nir_def_replace(&intr->def, res);
   return true;
}

static bool
legalize_clper_filter(const nir_instr *instr, UNUSED const void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_clper_pan:
   case nir_intrinsic_clper_xor_pan:
   case nir_intrinsic_clper_shift_pan:
   case nir_intrinsic_clper_accum_pan:
   case nir_intrinsic_clper_rotate_pan:
      /* CLPER legalization only needed on non 32-bit scalar. */
      return intr->def.bit_size != 32 || intr->num_components != 1;
   default:
      return false;
   }
}

/* This is a simple scalarization pass that takes CLPER's limited vectorization
 * support into account:
 * - all 64-bit CLPERs are lowered to 32-bit ones
 * - all 8/16-bit CLPERs are padded to be a 32-bit aligned and split into 32-bit
 *   CLPERs */
static nir_def *
legalize_clper(nir_builder *b, nir_instr *instr, void *data)
{
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

   assert(intr->def.bit_size != 32 || intr->num_components != 1);

   if (intr->def.bit_size == 1) {
      /* First turn boolean CLPERs into integer ones. The generated instruction
       * will in be bit-size legalized on the next legalize_clper() call. */
      switch (intr->intrinsic) {
#define CASE(variant)                                                          \
   case nir_intrinsic_##variant##_pan:                                         \
      return nir_i2b(b, nir_##variant##_pan(                                   \
                           b, 8, nir_b2i8(b, intr->src[0].ssa),                \
                           intr->src[1].ssa, nir_b2i8(b, intr->src[2].ssa),    \
                           .cluster_size = nir_intrinsic_cluster_size(intr)));

      CASE(clper)
      CASE(clper_xor)
      CASE(clper_accum)
      CASE(clper_shift)
      CASE(clper_rotate)
#undef CASE

      default:
         UNREACHABLE("Invalid clper op");
      }
   }

   unsigned total_bit_size = intr->def.bit_size * intr->num_components;
   unsigned padded_num_comps =
      ALIGN_POT(total_bit_size, 32) / intr->def.bit_size;
   nir_def *padded_val =
      nir_pad_vector_imm_int(b, intr->src[0].ssa, 0, padded_num_comps);
   nir_def *padded_inactive_val =
      nir_replicate(b, nir_channel(b, intr->src[2].ssa, 0), padded_num_comps);

   nir_def *clpers[NIR_MAX_VEC_COMPONENTS * 2] = {NULL};
   unsigned num_clpers = DIV_ROUND_UP(total_bit_size, 32);

   for (unsigned i = 0; i < num_clpers; i++) {
      switch (intr->intrinsic) {
#define CASE(variant)                                                          \
   case nir_intrinsic_##variant##_pan:                                         \
      clpers[i] = nir_##variant##_pan(                                         \
         b, 32, nir_extract_bits(b, &padded_val, 1, i * 32, 1, 32),            \
         intr->src[1].ssa,                                                     \
         nir_extract_bits(b, &padded_inactive_val, 1, i * 32, 1, 32),          \
         .cluster_size = nir_intrinsic_cluster_size(intr));                    \
      break;

      CASE(clper)
      CASE(clper_xor)
      CASE(clper_accum)
      CASE(clper_shift)
      CASE(clper_rotate)
#undef CASE

      default:
         UNREACHABLE("Invalid clper op");
      }
   }

   return nir_extract_bits(b, clpers, num_clpers, 0, intr->num_components,
                           intr->def.bit_size);
}


bool
pan_nir_lower_subgroups(nir_shader *nir, uint32_t gpu_prod_id)
{
   unsigned arch_major = PAN_PROD_ID_ARCH_MAJOR(gpu_prod_id);
   bool progress = false;

   /* This pass is assuming Bifrost and above. */
   assert(arch_major >= 6);

   /* G71 keeps coarse derivatives: it has its own via DAVG, like Midgard. */
   bool lower_coarse_derivs = gpu_prod_id >= PAN_PROD_ID(6, 1, 0);

   if (lower_coarse_derivs) {
      /* Before anything else, lower coarse derivatives to quad_broadcast, so
       * our first round of lower_subgroup_op can do optimal quad_broadcast
       * lowering.
       */
      const nir_lower_subgroups_options lower_ddx = {
         .subgroup_size = pan_subgroup_size(arch_major),
         .ballot_bit_size = 32,
         .ballot_components = 1,
         .lower_coarse_derivs = true,
      };

      NIR_PASS(progress, nir, nir_lower_subgroups, &lower_ddx);
   }

   /* First pass is here to lower all the subgroup ops we have optimal lowering
    * for. This requires updated divergence analysis.
    */
   nir_divergence_analysis(nir);
   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, lower_subgroup_op,
            nir_metadata_none, &gpu_prod_id);

   const nir_lower_subgroups_options lower_subgroup_opts = {
      .subgroup_size = pan_subgroup_size(arch_major),
      .ballot_bit_size = 32,
      .ballot_components = 1,
      .lower_to_scalar = true,
      .lower_vote = true,
      .lower_vote_feq = true,
      .lower_vote_ieq = true,
      .lower_vote_bool_eq = true,
      .lower_first_invocation_to_ballot = true,
      .lower_read_first_invocation = true,
      .lower_subgroup_masks = true,
      .lower_quad_vote = true,
      .lower_elect = true,
      .lower_inverse_ballot = true,
      .lower_shuffle = true,
      .lower_boolean_shuffle = true,
      .lower_relative_shuffle = true,
      .lower_rotate_to_shuffle = true,
      .lower_quad = true,
      .lower_reduce = true,
      .lower_boolean_reduce = true,
      .lower_quad_broadcast_dynamic_to_const = true,
   };

   /* Lower all the subgroup ops we were not able to lower during the first
    * pass. */
   NIR_PASS(progress, nir, nir_lower_subgroups, &lower_subgroup_opts);

   /* Second pass is here to lower the subgroup ops that were generated by
    * nir_lower_subgroups. */
   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, lower_subgroup_op,
            nir_metadata_none, &gpu_prod_id);

   /* Legalize the CLPERs that were emitted. */
   NIR_PASS(progress, nir, nir_shader_lower_instructions, legalize_clper_filter,
            legalize_clper, &gpu_prod_id);

   return progress;
}
