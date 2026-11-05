/*
 * Copyright © 2026 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include "intel_nir.h"
#include "intel_shader.h"
#include "compiler/nir/nir_builder.h"

/*
 * Global abort buffer layout (8-byte aligned throughout, starts zeroed):
 *
 *   offset 0:  [ reservation_offset : u64 ]   (initialized to 8)
 *   offset 8:  [ record 0 ]
 *   ...
 *   offset N:  [ record k ]
 *              [ 0 ... ]
 *
 * Each record (slot_size = align(8 + message_size, 8)):
 *
 *   +0         +4         +8                         +8 + message_size
 *   +----------+----------+--------------------------+-----------+
 *   | R | size |    0     |      message payload     |  0..7 pad |
 *   +----------+----------+--------------------------+-----------+
 *     ^   ^
 *     |   +-- bits [30:0]: message_size (< 2^31)
 *     +------ bit  [31]:   INTEL_SHADER_ABORT_RECORD_READY
 *
 * An aborting invocation reserves a slot with a 64-bit atomic add on
 * reservation_offset, writes and flushes the payload, then writes and
 * flushes (READY | message_size) as a 32-bit store.  Only the writer at
 * offset 8 stops the queue (e.g. with a page fault), after its own record
 * is flushed.
 *
 * The host scans from offset 8 for the contiguous prefix of READY records,
 * stopping at the first entry without READY since its size and payload may
 * be incomplete.  It clears READY in place so the buffer matches the API
 * format and copies the prefix directly to the application.
 */

static nir_jump_type
abort_exit_type(const nir_shader *nir)
{
   /* Keep nir_jump_abort for RT stages until RT epilogue and combined
    * intersection/any-hit lowering have run, then lower it to btd_retire+halt.
    */
   return mesa_shader_stage_is_rt(nir->info.stage) ?
      nir_jump_abort : nir_jump_halt;
}

static void
emit_abort_exit(nir_builder *b)
{
   if (b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      nir_demote(b);
      b->shader->info.fs.uses_discard = true;
   }
   nir_jump(b, abort_exit_type(b->shader));
}

static nir_deref_instr *
abort_uint64_deref(nir_builder *b, nir_deref_instr *buffer, nir_def *offset)
{
   nir_deref_instr *deref =
      nir_build_deref_cast(b, &nir_build_deref_array(b, buffer, offset)->def,
                           nir_var_mem_global, glsl_uint64_t_type(), 0);
   deref->cast.align_mul = 8;
   return deref;
}

static nir_deref_instr *
abort_uint_deref(nir_builder *b, nir_deref_instr *buffer, nir_def *offset)
{
   nir_deref_instr *deref =
      nir_build_deref_cast(b, &nir_build_deref_array(b, buffer, offset)->def,
                           nir_var_mem_global, glsl_uint_type(), 0);
   deref->cast.align_mul = 8;
   return deref;
}

struct lower_abort_options {
   unsigned buffer_size;
   bool by_timeout;
};

static void
emit_abort_fault(nir_builder *b, bool by_timeout)
{
   if (by_timeout) {
      /* Keep the loop side-effecting so NIR does not remove it. */
      nir_push_loop(b);
      nir_barrier(b,
                  .execution_scope = SCOPE_SUBGROUP,
                  .memory_scope = SCOPE_DEVICE,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_global);
      nir_pop_loop(b, NULL);
   } else {
      nir_store_global(b, nir_imm_int(b, 1), nir_imm_int64(b, 0),
                       .access = ACCESS_VOLATILE);
   }
}

static void
lower_abort_record(nir_builder *b, nir_deref_instr *buffer,
                   nir_deref_instr *message, unsigned buffer_size,
                   bool by_timeout)
{
   const unsigned first_offset = sizeof(struct intel_shader_abort_header);
   const unsigned message_size = glsl_get_explicit_size(message->type, true);
   const unsigned header_size = sizeof(struct intel_shader_abort_record);
   const unsigned slot_size = align(header_size + message_size, 8);
   assert(buffer_size >= first_offset + slot_size);
   assert(message_size < INTEL_SHADER_ABORT_RECORD_READY);

   /* Use a 64-bit atomic add so large contending dispatches cannot wrap the
    * reservation counter back into the valid buffer range.  Compare the split
    * halves directly since buffer_size - slot_size fits in 32 bits, avoiding
    * the redundant compare produced by general 64-bit unsigned comparison.
    */
   nir_deref_instr *counter = abort_uint64_deref(b, buffer, nir_imm_int64(b, 0));
   nir_def *offset =
      nir_deref_atomic(b, 64, &counter->def, nir_imm_int64(b, slot_size),
                       .atomic_op = nir_atomic_op_iadd);
   nir_def *offset32 = nir_unpack_64_2x32_split_x(b, offset);
   nir_def *offset_hi = nir_unpack_64_2x32_split_y(b, offset);
   nir_def *oob = nir_ior(b, nir_ine_imm(b, offset_hi, 0),
                          nir_ugt_imm(b, offset32, buffer_size - slot_size));
   nir_push_if(b, oob);
   {
      emit_abort_exit(b);
   }
   nir_pop_if(b, NULL);

   /* Write payload first and flush L1 and L3 to system memory before setting
    * the per-record ready bit, so the host never observes a ready record
    * ahead of its payload.
    */
   if (message_size > 0) {
      nir_deref_instr *dst =
         nir_build_deref_cast(b,
            &nir_build_deref_array(b, buffer, nir_iadd_imm(b, offset, header_size))->def,
            nir_var_mem_global, message->type, 0);
      dst->cast.align_mul = 8;
      nir_copy_deref(b, dst, message);

      nir_barrier(b, .memory_scope = SCOPE_CROSS_DEVICE,
                  .memory_semantics = NIR_MEMORY_RELEASE,
                  .memory_modes = nir_var_mem_global);
   }

   nir_deref_instr *length = abort_uint_deref(b, buffer, offset);
   nir_store_deref(b, length,
                   nir_imm_int(b, message_size | INTEL_SHADER_ABORT_RECORD_READY), ~0);

   /* Flush the ready marker from L3 to system memory before the queue faults
    * or times out without executing a command-stream flush.
    */
   nir_barrier(b, .memory_scope = SCOPE_CROSS_DEVICE,
               .memory_semantics = NIR_MEMORY_RELEASE,
               .memory_modes = nir_var_mem_global);

   /* Only the first reservation may stop the queue, and only after flushing
    * its ready record.
    */
   nir_push_if(b, nir_ieq_imm(b, offset32, first_offset));
   {
      emit_abort_fault(b, by_timeout);
      emit_abort_exit(b);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
abort_buffer_address(nir_builder *b)
{
   return nir_pack_64_2x32_split(
      b,
      nir_load_reloc_const_intel(b, BRW_SHADER_RELOC_ABORT_BUFFER_ADDR_LOW),
      nir_load_reloc_const_intel(b, BRW_SHADER_RELOC_ABORT_BUFFER_ADDR_HIGH));
}

static bool
lower_abort_intrinsic(nir_builder *b, nir_intrinsic_instr *intrin,
                      void *_options)
{
   if (intrin->intrinsic != nir_intrinsic_abort)
      return false;

   const struct lower_abort_options *options = _options;
   b->cursor = nir_before_instr(&intrin->instr);
   nir_deref_instr *buffer =
      nir_build_deref_cast(b, abort_buffer_address(b), nir_var_mem_global,
                           glsl_array_type(glsl_uint8_t_type(), 0, 1), 0);
   lower_abort_record(b, buffer, nir_src_as_deref(intrin->src[0]),
                      options->buffer_size, options->by_timeout);
   nir_push_if(b, nir_imm_true(b));
   {
      emit_abort_exit(b);
   }
   nir_pop_if(b, NULL);
   nir_instr_remove(&intrin->instr);
   return true;
}

bool
intel_nir_lower_abort(nir_shader *nir, unsigned buffer_size, bool by_timeout)
{
   struct lower_abort_options options = { buffer_size, by_timeout };
   return nir_shader_intrinsics_pass(nir, lower_abort_intrinsic,
                                     nir_metadata_none, &options);
}
