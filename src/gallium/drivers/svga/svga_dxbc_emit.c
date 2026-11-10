/*
 * Copyright (c) 2026 Broadcom. All Rights Reserved.
 * The term “Broadcom” refers to Broadcom Inc.
 * and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */

/**
 * VGPU10 token emitter: the instruction, operand and declaration tokens
 * and the shader signature of a VGPU10 shader. svga_nir_to_dxbc.c
 * drives it, turning NIR into calls to the functions here.
 */

#include "svga_dxbc_emit.h"

#include <assert.h>
#include <string.h>

#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_debug.h"

#include "svga_context.h"
#include "svga_debug.h"
#include "svga_screen.h"
#include "svga_shader.h"
#include "VGPU10ShaderTokens.h"

/* Shader signature  */
struct svga_shader_signature
{
   SVGA3dDXShaderSignatureHeader header;
   SVGA3dDXShaderSignatureEntry inputs[PIPE_MAX_SHADER_INPUTS];
   SVGA3dDXShaderSignatureEntry outputs[PIPE_MAX_SHADER_OUTPUTS];
   SVGA3dDXShaderSignatureEntry patchConstants[PIPE_MAX_SHADER_OUTPUTS];
};

struct svga_dxbc_emitter
{
   /* The token output buffer */
   unsigned size;
   char *buf;
   char *ptr;

   mesa_shader_stage unit;
   unsigned version;               /* shader version */

   unsigned inst_start_token;      /* starting token position for cur instr */
   unsigned reserved_token;        /* index to the reserved token */
   unsigned temp_token;            /* index to the temp declaration token */

   bool register_overflow;      /* true if we exceed SVGA register limit */
   bool out_of_memory;          /* true if a token could not be emitted */

   bool debug_dxbc;              /* dump tokens/signatures when set */
   bool uses_precise_qualifier;  /* disables the refactoringAllowed flag */

   /* shader limits, copied from the screen at init time */
   unsigned max_vs_inputs;
   unsigned max_vs_outputs;
   unsigned max_gs_inputs;

   struct {
      bool forceEarlyDepthStencil;
   } fs;

   /* Shader signature */
   struct svga_shader_signature signature;
};


static bool
expand(struct svga_dxbc_emitter *emit)
{
   char *new_buf;
   unsigned newsize = emit->size * 2;

   new_buf = REALLOC(emit->buf, emit->size, newsize);

   if (!new_buf) {
      /* Most callers carry on without the tokens they could not emit, so
       * remember it: the translation fails instead of making a shader with
       * them missing.
       */
      emit->out_of_memory = true;
      return false;
   }

   emit->size = newsize;
   emit->ptr = new_buf + (emit->ptr - emit->buf);
   emit->buf = new_buf;
   return true;
}

/**
 * Create and initialize a new svga_dxbc_emitter object.
 */
static struct svga_dxbc_emitter *
alloc_emitter(void)
{
   struct svga_dxbc_emitter *emit = CALLOC(1, sizeof(*emit));

   if (!emit)
      return NULL;

   /* to initialize the output buffer */
   emit->size = 512;
   if (!expand(emit)) {
      FREE(emit);
      return NULL;
   }
   return emit;
}

static inline bool
reserve(struct svga_dxbc_emitter *emit,
        unsigned nr_dwords)
{
   while (emit->ptr - emit->buf + nr_dwords * sizeof(uint32) >= emit->size) {
      if (!expand(emit))
         return false;
   }

   return true;
}

static bool
emit_dword(struct svga_dxbc_emitter *emit, uint32 dword)
{
   if (!reserve(emit, 1))
      return false;

   *(uint32 *)emit->ptr = dword;
   emit->ptr += sizeof dword;
   return true;
}

/** Return the number of tokens in the emitter's buffer */
static unsigned
emit_get_num_tokens(const struct svga_dxbc_emitter *emit)
{
   return (emit->ptr - emit->buf) / sizeof(unsigned);
}

/**
 * We need to call this before we begin emitting a VGPU10 instruction.
 */
static void
begin_emit_instruction(struct svga_dxbc_emitter *emit)
{
   assert(emit->inst_start_token == 0);
   /* Save location of the instruction's VGPU10OpcodeToken0 token.
    * Note, we can't save a pointer because it would become invalid if
    * we have to realloc the output buffer.
    */
   emit->inst_start_token = emit_get_num_tokens(emit);
}


/**
 * We need to call this after we emit the last token of a VGPU10 instruction.
 * This function patches in the opcode token's instructionLength field.
 */
static void
end_emit_instruction(struct svga_dxbc_emitter *emit)
{
   VGPU10OpcodeToken0 *tokens = (VGPU10OpcodeToken0 *) emit->buf;
   unsigned inst_length;

   assert(emit->inst_start_token > 0);

   /* Compute instruction length and patch that into the start of
    * the instruction.
    */
   inst_length = emit_get_num_tokens(emit) - emit->inst_start_token;

   assert(inst_length > 0);

   tokens[emit->inst_start_token].instructionLength = inst_length;

   emit->inst_start_token = 0; /* reset to zero for error checking */
}


static void emit_dst_register(struct svga_dxbc_emitter *emit,
                              const struct svga_ureg_dst *dst);
static void emit_src_register(struct svga_dxbc_emitter *emit,
                              const struct svga_ureg_src *src);
static void emit_opcode_precise(struct svga_dxbc_emitter *emit,
                                VGPU10_OPCODE_TYPE opcode,
                                VGPU10_VMWARE_OPCODE_TYPE sub_opcode,
                                bool saturate, bool precise);


/**
 * Emit a VGPU10 instruction: the opcode token, then its destination
 * operands, then its source operands. Zero-operand instructions (RET,
 * LOOP, ENDIF) pass 0/NULL for both operand arrays.
 */
bool
svga_dxbc_emit_instruction_opn(struct svga_dxbc_emitter *emit,
                               unsigned opcode,
                               unsigned num_dsts,
                               const struct svga_ureg_dst *dsts,
                               unsigned num_srcs,
                               const struct svga_ureg_src *srcs)
{
   VGPU10OpcodeToken0 token;

   token.value = 0;
   token.opcodeType = opcode;
   /* The saturate modifier lives in the opcode token, but is requested on
    * the destinations (see svga_ureg_dst_saturate()). It applies to all of
    * them, and the one that asks for it isn't always the first: SINCOS
    * writes cos to the second.
    */
   for (unsigned i = 0; i < num_dsts; i++)
      token.saturate |= dsts[i].Saturate;

   begin_emit_instruction(emit);
   if (!emit_dword(emit, token.value)) {
      emit->inst_start_token = 0;
      return false;
   }

   for (unsigned i = 0; i < num_dsts; i++)
      emit_dst_register(emit, &dsts[i]);
   for (unsigned i = 0; i < num_srcs; i++)
      emit_src_register(emit, &srcs[i]);

   end_emit_instruction(emit);

   return true;
}


static void
check_register_index(struct svga_dxbc_emitter *emit,
                     unsigned operandType, unsigned index)
{
   bool overflow_before = emit->register_overflow;

   switch (operandType) {
   case VGPU10_OPERAND_TYPE_CONSTANT_BUFFER:
   case VGPU10_OPCODE_DCL_CONSTANT_BUFFER:
      if (index >= VGPU10_MAX_CONSTANT_BUFFER_ELEMENT_COUNT) {
         emit->register_overflow = true;
      }
      break;
   case VGPU10_OPERAND_TYPE_INPUT:
   case VGPU10_OPERAND_TYPE_INPUT_PRIMITIVEID:
   case VGPU10_OPCODE_DCL_INPUT:
   case VGPU10_OPCODE_DCL_INPUT_SGV:
   case VGPU10_OPCODE_DCL_INPUT_SIV:
   case VGPU10_OPCODE_DCL_INPUT_PS:
   case VGPU10_OPCODE_DCL_INPUT_PS_SGV:
   case VGPU10_OPCODE_DCL_INPUT_PS_SIV:
      if ((emit->unit == MESA_SHADER_VERTEX &&
           index >= emit->max_vs_inputs) ||
          (emit->unit == MESA_SHADER_GEOMETRY &&
           index >= emit->max_gs_inputs) ||
          (emit->unit == MESA_SHADER_FRAGMENT &&
           index >= VGPU10_MAX_PS_INPUTS)) {
         emit->register_overflow = true;
      }
      break;
   case VGPU10_OPERAND_TYPE_OUTPUT:
   case VGPU10_OPCODE_DCL_OUTPUT:
   case VGPU10_OPCODE_DCL_OUTPUT_SGV:
   case VGPU10_OPCODE_DCL_OUTPUT_SIV:
      if ((emit->unit == MESA_SHADER_VERTEX &&
           index >= emit->max_vs_outputs) ||
          (emit->unit == MESA_SHADER_GEOMETRY &&
           index >= VGPU10_MAX_GS_OUTPUTS) ||
          (emit->unit == MESA_SHADER_FRAGMENT &&
           index >= VGPU10_MAX_PS_OUTPUTS)) {
         emit->register_overflow = true;
      }
      break;
   default:
      break;
   }

   if (emit->register_overflow && !overflow_before) {
      debug_printf("svga_nir_to_dxbc: register index %u out of range for "
                   "operand type %u (stage %d)\n",
                   index, operandType, emit->unit);
   }
}


/**
 * The following functions encode a svga_ureg_src/dst operand into VGPU10
 * operand tokens. This is the emitter's half of the operand layer; the
 * translator's half (get_src(), turning a nir_src into a svga_ureg_src)
 * is in svga_nir_to_dxbc.c.
 */

static inline VGPU10_OPERAND_NUM_COMPONENTS
set_operand0_num_components(VGPU10_OPERAND_TYPE operandType, bool isScalar)
{
   switch (operandType) {
   case VGPU10_OPERAND_TYPE_INPUT_PRIMITIVEID:
   case VGPU10_OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID:
      return VGPU10_OPERAND_1_COMPONENT;
   case VGPU10_OPERAND_TYPE_THREAD_GROUP_SHARED_MEMORY:
   case VGPU10_OPERAND_TYPE_UAV:
      /* As a LD_RAW/STORE_RAW source (shared memory, see emit_mem()) or a
       * LD_UAV_TYPED/STORE_UAV_TYPED/RESINFO source (image/buffer/atomic-
       * counter-buffer UAVs, see emit_uav_register()) it is a normal
       * 4-component vector. As an IMM_ATOMIC_* resource operand it carries
       * no component data at all, matching emit_memory_register()'s
       * MEM_ATOMIC_COUNTER case and emit_uav_register()'s UAV_ATOMIC case
       * in svga_tgsi_vgpu10.c respectively; the atomic src is built
       * pre-scalarized (see emit_shared_atomic()) so that is used here to
       * tell the two apart.
       */
      return isScalar ? VGPU10_OPERAND_0_COMPONENT :
                        VGPU10_OPERAND_4_COMPONENT;
   default:
      return VGPU10_OPERAND_4_COMPONENT;
   }
}


static inline bool
is_swizzle_scalar(const struct svga_ureg_src *src)
{
   return src->SwizzleX == src->SwizzleY &&
          src->SwizzleY == src->SwizzleZ &&
          src->SwizzleZ == src->SwizzleW;
}


static inline unsigned
set_operand0_selection_mode(VGPU10_OPERAND_TYPE operandType, bool isScalar)
{
   switch (operandType) {
   case VGPU10_OPERAND_TYPE_INPUT_COVERAGE_MASK:
      return VGPU10_OPERAND_4_COMPONENT_SELECT_1_MODE;
   case VGPU10_OPERAND_TYPE_INPUT_PRIMITIVEID:
   case VGPU10_OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID:
      return VGPU10_OPERAND_4_COMPONENT_MASK_MODE;
   case VGPU10_OPERAND_TYPE_UAV:
   case VGPU10_OPERAND_TYPE_THREAD_GROUP_SHARED_MEMORY:
      /* This is the pre-scalarized 0-component resource operand of an
        IMM_ATOMIC_* instruction (see set_operand0_num_components()).
       * With no components there is nothing to select/swizzle, so the
       * actual mode ought to be moot -- but matching TGSI's
       * emit_uav_register()/emit_memory_register(), which leave this
       * field at its zero-initialized MASK_MODE for the UAV_ATOMIC/
       * MEM_ATOMIC_COUNTER case, turned out to matter: the device
       * silently drops the atomic op if this is SELECT_1_MODE instead.
       */
      return isScalar ? VGPU10_OPERAND_4_COMPONENT_MASK_MODE
                      : VGPU10_OPERAND_4_COMPONENT_SWIZZLE_MODE;
   default:
      return isScalar ? VGPU10_OPERAND_4_COMPONENT_SELECT_1_MODE
                      : VGPU10_OPERAND_4_COMPONENT_SWIZZLE_MODE;
   }
}


/**
 * Fill in operand0's index-dimension and index-representation fields:
 * whether the operand is indexed with one subscript or two (constant
 * buffers are bank+offset; most everything else is a flat array), and
 * whether either subscript is relative-addressed.
 */
static VGPU10OperandToken0
set_operand0_indexing(VGPU10OperandToken0 operand0, bool indirect,
                      bool index2D, bool indirect2D)
{
   VGPU10_OPERAND_INDEX_REPRESENTATION index0Rep, index1Rep;
   VGPU10_OPERAND_INDEX_DIMENSION indexDim;

   switch (operand0.operandType) {
   case VGPU10_OPERAND_TYPE_IMMEDIATE32:
   case VGPU10_OPERAND_TYPE_INPUT_PRIMITIVEID:
   case VGPU10_OPERAND_TYPE_INPUT_GS_INSTANCE_ID:
   case VGPU10_OPERAND_TYPE_INPUT_THREAD_ID:
   case VGPU10_OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP:
   case VGPU10_OPERAND_TYPE_INPUT_THREAD_GROUP_ID:
   case VGPU10_OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP_FLATTENED:
   case VGPU10_OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID:
   case VGPU10_OPERAND_TYPE_RASTERIZER:
   case VGPU10_OPERAND_TYPE_INPUT_COVERAGE_MASK:
   case VGPU10_OPERAND_TYPE_INPUT_DOMAIN_POINT:
      /* No index at all -- these name a single fixed-function register. */
      indexDim = VGPU10_OPERAND_INDEX_0D;
      break;
   default:
      indexDim = index2D ? VGPU10_OPERAND_INDEX_2D : VGPU10_OPERAND_INDEX_1D;
      break;
   }

   if (indexDim == VGPU10_OPERAND_INDEX_2D) {
      index0Rep = indirect2D ? VGPU10_OPERAND_INDEX_IMMEDIATE32_PLUS_RELATIVE
                             : VGPU10_OPERAND_INDEX_IMMEDIATE32;
      index1Rep = indirect ? VGPU10_OPERAND_INDEX_IMMEDIATE32_PLUS_RELATIVE
                           : VGPU10_OPERAND_INDEX_IMMEDIATE32;
   } else if (indexDim == VGPU10_OPERAND_INDEX_1D) {
      index0Rep = indirect ? VGPU10_OPERAND_INDEX_IMMEDIATE32_PLUS_RELATIVE
                           : VGPU10_OPERAND_INDEX_IMMEDIATE32;
      index1Rep = 0;
   } else {
      index0Rep = 0;
      index1Rep = 0;
   }

   operand0.indexDimension = indexDim;
   operand0.index0Representation = index0Rep;
   operand0.index1Representation = index1Rep;

   return operand0;
}


/**
 * Emit the relative-addressing register for an indirect index. VGPU10
 * relative addressing always reads from a temp -- there is no operand
 * type field for it to vary, so callers must guarantee the index they
 * hand in already lives in one (see get_src() in svga_nir_to_dxbc.c).
 */
static void
emit_indirect_register(struct svga_dxbc_emitter *emit,
                       unsigned addr_reg_index)
{
   VGPU10OperandToken0 operand0;

   operand0.value = 0;
   operand0.operandType = VGPU10_OPERAND_TYPE_TEMP;
   operand0.numComponents = VGPU10_OPERAND_4_COMPONENT;
   operand0.indexDimension = VGPU10_OPERAND_INDEX_1D;
   operand0.index0Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;
   operand0.selectionMode = VGPU10_OPERAND_4_COMPONENT_SELECT_1_MODE;
   operand0.swizzleX = 0;
   operand0.swizzleY = 1;
   operand0.swizzleZ = 2;
   operand0.swizzleW = 3;

   emit_dword(emit, operand0.value);
   emit_dword(emit, addr_reg_index);
}


/**
 * Emit the index dword(s) an operand0 token declared it would have,
 * including any relative-addressing registers.
 */
static void
emit_operand0_indexing(struct svga_dxbc_emitter *emit,
                       VGPU10OperandToken0 operand0, unsigned index,
                       bool indirect, unsigned indirectIndex,
                       bool index2D, unsigned index2,
                       bool indirect2D, unsigned indirect2DIndex)
{
   if (operand0.indexDimension < VGPU10_OPERAND_INDEX_1D)
      return;

   if (index2D) {
      emit_dword(emit, index2);
      if (indirect2D)
         emit_indirect_register(emit, indirect2DIndex);
   }

   emit_dword(emit, index);

   if (indirect) {
      assert(operand0.operandType != VGPU10_OPERAND_TYPE_TEMP);
      emit_indirect_register(emit, indirectIndex);
   }
}


/**
 * Encode a svga_ureg_src as VGPU10 operand tokens: the source-operand
 * half of every instruction that isn't zero-operand.
 */
static void
emit_src_register(struct svga_dxbc_emitter *emit,
                  const struct svga_ureg_src *src)
{
   VGPU10_OPERAND_TYPE operandType = src->Type;
   bool index2d = src->Dimension ||
                 operandType == VGPU10_OPERAND_TYPE_CONSTANT_BUFFER;
   bool isScalar = is_swizzle_scalar(src);
   VGPU10OperandToken0 operand0 = {0};
   VGPU10OperandToken1 operand1 = {0};

   operand0.operandType = operandType;
   operand0.numComponents =
      set_operand0_num_components(operandType, isScalar);
   operand0.selectionMode =
      set_operand0_selection_mode(operandType, isScalar);
   operand0.swizzleX = src->SwizzleX;
   operand0.swizzleY = src->SwizzleY;
   operand0.swizzleZ = src->SwizzleZ;
   operand0.swizzleW = src->SwizzleW;
   operand0 = set_operand0_indexing(operand0, src->Indirect, index2d,
                                    src->DimIndirect);

   if (src->Absolute || src->Negate) {
      operand0.extended = 1;
      operand1.extendedOperandType = VGPU10_EXTENDED_OPERAND_MODIFIER;
      if (src->Absolute && !src->Negate)
         operand1.operandModifier = VGPU10_OPERAND_MODIFIER_ABS;
      else if (!src->Absolute && src->Negate)
         operand1.operandModifier = VGPU10_OPERAND_MODIFIER_NEG;
      else
         operand1.operandModifier = VGPU10_OPERAND_MODIFIER_ABSNEG;
   }

   if (operandType == VGPU10_OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID)
      operand0.mask = 0;

   emit_dword(emit, operand0.value);
   if (operand0.extended)
      emit_dword(emit, operand1.value);

   emit_operand0_indexing(emit, operand0, src->Index, src->Indirect,
                          src->IndirectIndex, index2d, src->DimensionIndex,
                          src->DimIndirect, src->DimIndIndex);
}


/**
 * Encode a svga_ureg_dst as VGPU10 operand tokens: the destination half
 * of every instruction that writes a result.
 */
static void
emit_dst_register(struct svga_dxbc_emitter *emit,
                  const struct svga_ureg_dst *dst)
{
   VGPU10_OPERAND_TYPE operandType = dst->Type;
   bool index2d = dst->Dimension ||
                 operandType == VGPU10_OPERAND_TYPE_CONSTANT_BUFFER;
   VGPU10OperandToken0 operand0 = {0};

   operand0.operandType = operandType;

   if (operandType == VGPU10_OPERAND_TYPE_NULL) {
      operand0.numComponents = VGPU10_OPERAND_0_COMPONENT;
   }
   else if (operandType == VGPU10_OPERAND_TYPE_OUTPUT_COVERAGE_MASK ||
            operandType == VGPU10_OPERAND_TYPE_OUTPUT_DEPTH) {
      operand0.indexDimension = VGPU10_OPERAND_INDEX_0D;
      operand0.numComponents = VGPU10_OPERAND_1_COMPONENT;
   }
   else {
      check_register_index(emit, operandType, dst->Index);

      operand0.selectionMode = VGPU10_OPERAND_4_COMPONENT_MASK_MODE;
      if (dst->WriteMask) {
         operand0.numComponents = VGPU10_OPERAND_4_COMPONENT;
         operand0.mask = dst->WriteMask;
      }
      operand0 = set_operand0_indexing(operand0, dst->Indirect, index2d,
                                       false);
   }

   emit_dword(emit, operand0.value);

   emit_operand0_indexing(emit, operand0, dst->Index, dst->Indirect,
                          dst->IndirectIndex, index2d, dst->DimensionIndex,
                          false, 0);
}


/**
 * Emit the opcode token of a sample instruction. Constant texel offsets
 * ride along in an extended token rather than as an operand.
 */
static void
emit_sample_opcode(struct svga_dxbc_emitter *emit, VGPU10_OPCODE_TYPE opcode,
                   const int offsets[3])
{
   VGPU10OpcodeToken0 token0;
   VGPU10OpcodeToken1 token1;

   token0.value = 0;
   token0.opcodeType = opcode;

   if (offsets[0] || offsets[1] || offsets[2]) {
      assert(offsets[0] >= VGPU10_MIN_TEXEL_FETCH_OFFSET &&
             offsets[0] <= VGPU10_MAX_TEXEL_FETCH_OFFSET);
      assert(offsets[1] >= VGPU10_MIN_TEXEL_FETCH_OFFSET &&
             offsets[1] <= VGPU10_MAX_TEXEL_FETCH_OFFSET);
      assert(offsets[2] >= VGPU10_MIN_TEXEL_FETCH_OFFSET &&
             offsets[2] <= VGPU10_MAX_TEXEL_FETCH_OFFSET);

      token0.extended = 1;
      token1.value = 0;
      token1.opcodeType = VGPU10_EXTENDED_OPCODE_SAMPLE_CONTROLS;
      token1.offsetU = offsets[0];
      token1.offsetV = offsets[1];
      token1.offsetW = offsets[2];
   }

   emit_dword(emit, token0.value);
   if (token0.extended)
      emit_dword(emit, token1.value);
}


/**
 * Emit the texture operand of a sample instruction.
 */
static void
emit_resource_register(struct svga_dxbc_emitter *emit, unsigned index)
{
   VGPU10OperandToken0 operand0;

   check_register_index(emit, VGPU10_OPERAND_TYPE_RESOURCE, index);

   operand0.value = 0;
   operand0.operandType = VGPU10_OPERAND_TYPE_RESOURCE;
   operand0.indexDimension = VGPU10_OPERAND_INDEX_1D;
   operand0.numComponents = VGPU10_OPERAND_4_COMPONENT;
   operand0.selectionMode = VGPU10_OPERAND_4_COMPONENT_SWIZZLE_MODE;
   operand0.swizzleX = VGPU10_COMPONENT_X;
   operand0.swizzleY = VGPU10_COMPONENT_Y;
   operand0.swizzleZ = VGPU10_COMPONENT_Z;
   operand0.swizzleW = VGPU10_COMPONENT_W;

   emit_dword(emit, operand0.value);
   emit_dword(emit, index);
}


/**
 * Emit the sampler operand of a sample instruction.
 */
static void
emit_sampler_register(struct svga_dxbc_emitter *emit,
                      const struct svga_ureg_src *sampler)
{
   VGPU10OperandToken0 operand0;

   check_register_index(emit, VGPU10_OPERAND_TYPE_SAMPLER, sampler->Index);

   operand0.value = 0;
   operand0.operandType = VGPU10_OPERAND_TYPE_SAMPLER;
   operand0.indexDimension = VGPU10_OPERAND_INDEX_1D;

   if (is_swizzle_scalar(sampler)) {
      operand0.numComponents = VGPU10_OPERAND_4_COMPONENT;
      operand0.selectionMode = VGPU10_OPERAND_4_COMPONENT_SELECT_1_MODE;
      operand0.swizzleX = sampler->SwizzleX;
      operand0.swizzleY = sampler->SwizzleY;
      operand0.swizzleZ = sampler->SwizzleZ;
      operand0.swizzleW = sampler->SwizzleW;
   }

   emit_dword(emit, operand0.value);
   emit_dword(emit, sampler->Index);
}


/**
 * Emit a sample instruction.
 *
 * The operand list after the texture and sampler depends on the opcode:
 * SAMPLE_D takes the two derivatives, and SAMPLE_C/_LZ, SAMPLE_L,
 * SAMPLE_B and LD_MS each take exactly one further operand -- the
 * comparison value, explicit LOD, bias or sample index respectively --
 * which is passed as "extra".
 */
void
svga_dxbc_emit_tex_instruction(struct svga_dxbc_emitter *emit,
                               VGPU10_OPCODE_TYPE opcode,
                               const struct svga_ureg_dst *dst,
                               const struct svga_ureg_src *texcoord,
                               unsigned resource_index,
                               const struct svga_ureg_src *sampler,
                               const struct svga_ureg_src *extra,
                               const struct svga_ureg_src *ddx,
                               const struct svga_ureg_src *ddy,
                               const int offsets[3])
{
   begin_emit_instruction(emit);

   emit_sample_opcode(emit, opcode, offsets);
   emit_dst_register(emit, dst);
   emit_src_register(emit, texcoord);
   emit_resource_register(emit, resource_index);

   /* A plain fetch reads the texture directly and has no sampler. */
   if (opcode != VGPU10_OPCODE_LD && opcode != VGPU10_OPCODE_LD_MS)
      emit_sampler_register(emit, sampler);

   if (opcode == VGPU10_OPCODE_SAMPLE_D) {
      assert(ddx != NULL && ddy != NULL);
      emit_src_register(emit, ddx);
      emit_src_register(emit, ddy);
   } else if (extra != NULL) {
      emit_src_register(emit, extra);
   }

   end_emit_instruction(emit);
}


/**
 * Emit a gather instruction. Unlike a sample, a per-texel offset is a
 * real operand here (the GATHER4_PO forms) rather than part of the
 * opcode token, and the sampler's swizzle selects which channel of the
 * four texels is returned.
 */
void
svga_dxbc_emit_tg4_instruction(struct svga_dxbc_emitter *emit,
                               VGPU10_OPCODE_TYPE opcode,
                               const struct svga_ureg_dst *dst,
                               const struct svga_ureg_src *texcoord,
                               unsigned resource_index,
                               const struct svga_ureg_src *sampler,
                               const struct svga_ureg_src *ref,
                               const struct svga_ureg_src *offset)
{
   begin_emit_instruction(emit);

   emit_opcode_precise(emit, opcode, 0, false, false);
   emit_dst_register(emit, dst);
   emit_src_register(emit, texcoord);

   if (offset != NULL)
      emit_src_register(emit, offset);

   emit_resource_register(emit, resource_index);
   emit_sampler_register(emit, sampler);

   if (ref != NULL)
      emit_src_register(emit, ref);

   end_emit_instruction(emit);
}


/**
 * Emit a unary double precision instruction that is an SVGA extension
 * rather than a core opcode: VMWARE sub-opcode DRSQ (reciprocal square
 * root) or DFRC (fract).
 */
void
svga_dxbc_emit_vmware_double_instruction(struct svga_dxbc_emitter *emit,
                                         VGPU10_VMWARE_OPCODE_TYPE sub_opcode,
                                         const struct svga_ureg_dst *dst,
                                         const struct svga_ureg_src *src)
{
   VGPU10OpcodeToken0 token0;

   token0.value = 0;
   token0.opcodeType = VGPU10_OPCODE_VMWARE;
   token0.vmwareOpcodeType = sub_opcode;

   begin_emit_instruction(emit);
   emit_dword(emit, token0.value);
   emit_dst_register(emit, dst);
   emit_src_register(emit, src);
   end_emit_instruction(emit);
}


/**
 * Emit a resource query. The result is always returned as integers.
 */
void
svga_dxbc_emit_resinfo_instruction(struct svga_dxbc_emitter *emit,
                                   const struct svga_ureg_dst *dst,
                                   const struct svga_ureg_src *resource,
                                   const struct svga_ureg_src *lod)
{
   VGPU10OpcodeToken0 token0;

   check_register_index(emit, resource->Type, resource->Index);

   begin_emit_instruction(emit);

   token0.value = 0;
   token0.opcodeType = VGPU10_OPCODE_RESINFO;
   token0.resinfoReturnType = VGPU10_RESINFO_RETURN_UINT;
   emit_dword(emit, token0.value);

   emit_dst_register(emit, dst);
   emit_src_register(emit, lod);
   emit_src_register(emit, resource);

   end_emit_instruction(emit);
}


/**
 * Emit a VGPU10 IF instruction, testing the scalar boolean in "src".
 */
void
svga_dxbc_emit_if_instruction(struct svga_dxbc_emitter *emit,
                              const struct svga_ureg_src *src)
{
   VGPU10OpcodeToken0 opcode0;

   assert(is_swizzle_scalar(src));

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_IF;
   opcode0.testBoolean = VGPU10_INSTRUCTION_TEST_NONZERO;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_src_register(emit, src);
   end_emit_instruction(emit);
}


/**
 * Emit a VGPU10 DISCARD instruction, testing the scalar boolean in "src".
 */
void
svga_dxbc_emit_discard_instruction(struct svga_dxbc_emitter *emit,
                                   const struct svga_ureg_src *src)
{
   VGPU10OpcodeToken0 opcode0;

   assert(is_swizzle_scalar(src));

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DISCARD;
   opcode0.testBoolean = VGPU10_INSTRUCTION_TEST_NONZERO;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_src_register(emit, src);
   end_emit_instruction(emit);
}


/**
 * Fill in one shader-signature entry.
 */
static void
set_shader_signature_entry(SVGA3dDXShaderSignatureEntry *e,
                           unsigned index,
                           SVGA3dDXSignatureSemanticName sgnName,
                           unsigned mask,
                           SVGA3dDXSignatureRegisterComponentType compType,
                           SVGA3dDXSignatureMinPrecision minPrecision)
{
   e->registerIndex = index;
   e->semanticName = sgnName;
   e->mask = mask;
   e->componentType = compType;
   e->minPrecision = minPrecision;
}


/**
 * Emit a declaration instruction: opcode token, operand token, the
 * register index (and size, when the operand is 2D-indexed), and an
 * optional name token.
 */
static void
emit_decl_instruction(struct svga_dxbc_emitter *emit,
                      VGPU10OpcodeToken0 opcode0,
                      VGPU10OperandToken0 operand0,
                      VGPU10NameToken name_token,
                      unsigned index, unsigned size)
{
   assert(opcode0.opcodeType);

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_dword(emit, operand0.value);

   if (operand0.indexDimension == VGPU10_OPERAND_INDEX_1D) {
      /* Next token is the index of the register to declare */
      emit_dword(emit, index);
   }
   else if (operand0.indexDimension >= VGPU10_OPERAND_INDEX_2D) {
      /* Next token is the size of the register, then its index */
      emit_dword(emit, size);
      emit_dword(emit, index);
   }

   if (name_token.value)
      emit_dword(emit, name_token.value);

   end_emit_instruction(emit);
}


static void
emit_index_range_declaration(struct svga_dxbc_emitter *emit,
                             VGPU10_OPERAND_INDEX_DIMENSION dim,
                             VGPU10_OPERAND_TYPE operandType,
                             VGPU10_OPERAND_NUM_COMPONENTS numComp,
                             unsigned mask,
                             unsigned size,
                             unsigned startIndex,
                             unsigned count)
{
   /* Index ranges are only declared on SM5, as in svga_tgsi_vgpu10.c. An
    * SM4.1 context still gets here for a dynamically indexed array, and
    * runs fine without the declaration.
    */
   if (emit->version < 50)
      return;

   VGPU10OpcodeToken0 opcode0;
   VGPU10OperandToken0 operand0;

   assert(operandType == VGPU10_OPERAND_TYPE_INPUT ||
          operandType == VGPU10_OPERAND_TYPE_INPUT_CONTROL_POINT ||
          operandType == VGPU10_OPERAND_TYPE_INPUT_PATCH_CONSTANT ||
          operandType == VGPU10_OPERAND_TYPE_OUTPUT ||
          operandType == VGPU10_OPERAND_TYPE_OUTPUT_CONTROL_POINT);
   assert(numComp <= VGPU10_OPERAND_4_COMPONENT);
   assert(dim <= VGPU10_OPERAND_INDEX_2D);

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_INDEX_RANGE;

   operand0.value = 0;
   operand0.numComponents = numComp;
   operand0.indexDimension = dim;
   operand0.operandType = operandType;
   operand0.mask = mask;
   operand0.index0Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;

   if (dim == VGPU10_OPERAND_INDEX_2D)
      operand0.index1Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_dword(emit, operand0.value);

   if (dim == VGPU10_OPERAND_INDEX_2D)
      emit_dword(emit, size);

   emit_dword(emit, startIndex);
   emit_dword(emit, count);

   end_emit_instruction(emit);
}


/**
 * Emit an opcode token. "precise" is honoured only on SM5.
 */
static void
emit_opcode_precise(struct svga_dxbc_emitter *emit,
                    VGPU10_OPCODE_TYPE opcode,
                    VGPU10_VMWARE_OPCODE_TYPE sub_opcode,
                    bool saturate, bool precise)
{
   VGPU10OpcodeToken0 token0;

   assert(sub_opcode == 0 || opcode == VGPU10_OPCODE_VMWARE);

   token0.value = 0;
   token0.opcodeType = opcode;
   token0.vmwareOpcodeType = sub_opcode;
   token0.instructionLength = 0;   /* filled in by end_emit_instruction() */
   token0.saturate = saturate;
   token0.preciseValues = precise && emit->version >= 50;

   emit_dword(emit, token0.value);

   emit->uses_precise_qualifier |= token0.preciseValues;
}


static void
emit_stream_register(struct svga_dxbc_emitter *emit, unsigned index)
{
   VGPU10OperandToken0 operand0;

   operand0.value = 0;
   operand0.operandType = VGPU10_OPERAND_TYPE_STREAM;
   operand0.indexDimension = VGPU10_OPERAND_INDEX_1D;
   operand0.numComponents = VGPU10_OPERAND_0_COMPONENT;

   emit_dword(emit, operand0.value);
   emit_dword(emit, index);
}


/**
 * Emit a property (shader-global declaration) instruction.
 */
static void
emit_property_instruction(struct svga_dxbc_emitter *emit,
                          VGPU10OpcodeToken0 opcode0, unsigned nData,
                          unsigned data)
{
   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   if (nData)
      emit_dword(emit, data);
   end_emit_instruction(emit);
}


/**
 * Declare the temp register count. The real count is not known until the
 * body has been walked, so this records the token position and writes a
 * placeholder; svga_dxbc_emit_temp_count() patches it afterwards.
 */
void
svga_dxbc_emit_temp_declaration(struct svga_dxbc_emitter *emit,
                                unsigned num_temps)
{
   VGPU10OpcodeToken0 opcode0 = {0};

   assert(num_temps > 0);

   emit->temp_token = (emit->ptr - emit->buf) / sizeof(VGPU10OpcodeToken0);

   opcode0.opcodeType = VGPU10_OPCODE_DCL_TEMPS;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_dword(emit, num_temps);
   end_emit_instruction(emit);
}


/**
 * Backpatch the temp count recorded by svga_dxbc_emit_temp_declaration().
 */
void
svga_dxbc_emit_temp_count(struct svga_dxbc_emitter *emit, unsigned num_temps)
{
   if (num_temps == 0)
      return;

   assert(num_temps <= VGPU10_MAX_TEMPS);
   check_register_index(emit, VGPU10_OPCODE_DCL_TEMPS, num_temps);

   VGPU10ProgramToken *tokens = (VGPU10ProgramToken *) emit->buf;
   VGPU10OpcodeToken0 *ptoken =
      (VGPU10OpcodeToken0 *)&tokens[emit->temp_token];

   assert(ptoken->opcodeType == VGPU10_OPCODE_DCL_TEMPS);
   ptoken++;
   ptoken->value = num_temps;
}


/**
 * Declare an indexable (dynamically addressable) temp array.
 */
void
svga_dxbc_emit_indexable_temp_declaration(struct svga_dxbc_emitter *emit,
                                          unsigned index, unsigned size)
{
   VGPU10OpcodeToken0 opcode0 = {0};

   assert(size > 0);

   opcode0.opcodeType = VGPU10_OPCODE_DCL_INDEXABLE_TEMP;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_dword(emit, index);   /* array index */
   emit_dword(emit, size);    /* number of temporaries */
   emit_dword(emit, 4);       /* components per temporary */
   end_emit_instruction(emit);
}


/**
 * Declare a constant buffer slot holding "count" vec4 constants.
 */
void
svga_dxbc_emit_constbuf_declaration(struct svga_dxbc_emitter *emit,
                                    unsigned index, unsigned count)
{
   VGPU10OpcodeToken0 opcode0;
   VGPU10OperandToken0 operand0;

   if (count >= VGPU10_MAX_CONSTANT_BUFFER_ELEMENT_COUNT ||
       index >= VGPU10_MAX_CONSTANT_BUFFERS) {
      emit->register_overflow = true;
   }

   check_register_index(emit, VGPU10_OPCODE_DCL_CONSTANT_BUFFER, count);

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_CONSTANT_BUFFER;
   opcode0.accessPattern = VGPU10_CB_IMMEDIATE_INDEXED;

   operand0.value = 0;
   operand0.numComponents = VGPU10_OPERAND_4_COMPONENT;
   operand0.indexDimension = VGPU10_OPERAND_INDEX_2D;
   operand0.index0Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;
   operand0.index1Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;
   operand0.operandType = VGPU10_OPERAND_TYPE_CONSTANT_BUFFER;
   operand0.selectionMode = VGPU10_OPERAND_4_COMPONENT_SWIZZLE_MODE;
   operand0.swizzleX = VGPU10_COMPONENT_X;
   operand0.swizzleY = VGPU10_COMPONENT_Y;
   operand0.swizzleZ = VGPU10_COMPONENT_Z;
   operand0.swizzleW = VGPU10_COMPONENT_W;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_dword(emit, operand0.value);
   emit_dword(emit, index);
   emit_dword(emit, count);
   end_emit_instruction(emit);
}


/**
 * Declare the immediate constant buffer: a CUSTOMDATA block carrying
 * "num_immediates" 32-bit values, which the shader body then addresses as
 * vec4 slots.
 *
 * Unlike every other declaration this does not use
 * begin/end_emit_instruction(): a CUSTOMDATA block carries its own
 * explicit length dword rather than the instructionLength field those
 * backpatch.
 */
void
svga_dxbc_emit_immediate_constbuf(struct svga_dxbc_emitter *emit,
                                  unsigned num_immediates,
                                  const union svga_ureg_immediate_data *imm)
{
   VGPU10OpcodeToken0 token;

   /* The buffer is vec4-indexed, so the caller must declare whole vec4s. */
   assert(num_immediates % 4 == 0);
   assert(num_immediates <=
          VGPU10_MAX_IMMEDIATE_CONSTANT_BUFFER_ELEMENT_COUNT);

   if (num_immediates == 0)
      return;

   token.value = 0;
   token.opcodeType = VGPU10_OPCODE_CUSTOMDATA;
   token.customDataClass = VGPU10_CUSTOMDATA_DCL_IMMEDIATE_CONSTANT_BUFFER;

   emit_dword(emit, token.value);
   emit_dword(emit, 2 + num_immediates);
   for (unsigned i = 0; i < num_immediates; i++)
      emit_dword(emit, imm[i].Uint);
}


/**
 * Declare a UBO accessed as a raw shader-resource view instead of a
 * constant buffer.
 */
void
svga_dxbc_emit_rawbuf_declaration(struct svga_dxbc_emitter *emit,
                                  unsigned index)
{
   VGPU10OpcodeToken0 opcode0;
   VGPU10OperandToken0 operand0;

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_RESOURCE_RAW;
   opcode0.resourceDimension = VGPU10_RESOURCE_DIMENSION_UNKNOWN;

   operand0.value = 0;
   operand0.numComponents = VGPU10_OPERAND_0_COMPONENT;
   operand0.indexDimension = VGPU10_OPERAND_INDEX_1D;
   operand0.index0Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;
   operand0.operandType = VGPU10_OPERAND_TYPE_RESOURCE;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_dword(emit, operand0.value);
   emit_dword(emit, index);
   end_emit_instruction(emit);
}


/**
 * Declare each sampler in the bitmask.
 */
void
svga_dxbc_emit_sampler_declaration(struct svga_dxbc_emitter *emit,
                                   unsigned sampler_declared)
{
   for (unsigned i = 0; sampler_declared; i++, sampler_declared >>= 1) {
      if (!(sampler_declared & 0x1))
         continue;

      VGPU10OpcodeToken0 opcode0;
      VGPU10OperandToken0 operand0;

      opcode0.value = 0;
      opcode0.opcodeType = VGPU10_OPCODE_DCL_SAMPLER;
      opcode0.samplerMode = VGPU10_SAMPLER_MODE_DEFAULT;

      operand0.value = 0;
      operand0.numComponents = VGPU10_OPERAND_0_COMPONENT;
      operand0.operandType = VGPU10_OPERAND_TYPE_SAMPLER;
      operand0.indexDimension = VGPU10_OPERAND_INDEX_1D;
      operand0.index0Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;

      begin_emit_instruction(emit);
      emit_dword(emit, opcode0.value);
      emit_dword(emit, operand0.value);
      emit_dword(emit, i);
      end_emit_instruction(emit);
   }
}


/**
 * Declare a shader-resource view per texture in the bitmask, carrying its
 * dimension, return type and sample count.
 */
void
svga_dxbc_emit_resource_declaration(struct svga_dxbc_emitter *emit,
                                    unsigned resource_declared,
                                    const VGPU10_RESOURCE_DIMENSION *dim,
                                    const VGPU10_RESOURCE_RETURN_TYPE
                                       *return_type,
                                    const unsigned *num_samples)
{
   for (unsigned i = 0; resource_declared; i++, resource_declared >>= 1) {
      if (!(resource_declared & 0x1))
         continue;

      VGPU10OpcodeToken0 opcode0;
      VGPU10OperandToken0 operand0;
      VGPU10ResourceReturnTypeToken rt;

      opcode0.value = 0;
      opcode0.opcodeType = VGPU10_OPCODE_DCL_RESOURCE;
      opcode0.resourceDimension = dim[i];
      opcode0.sampleCount = num_samples[i];

      operand0.value = 0;
      operand0.numComponents = VGPU10_OPERAND_0_COMPONENT;
      operand0.operandType = VGPU10_OPERAND_TYPE_RESOURCE;
      operand0.indexDimension = VGPU10_OPERAND_INDEX_1D;
      operand0.index0Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;

      rt.value = 0;
      rt.component0 = rt.component1 =
      rt.component2 = rt.component3 = return_type[i];

      begin_emit_instruction(emit);
      emit_dword(emit, opcode0.value);
      emit_dword(emit, operand0.value);
      emit_dword(emit, i);
      emit_dword(emit, rt.value);
      end_emit_instruction(emit);
   }
}


/**
 * GS input primitive type, max output vertex count, and (SM5) invocation
 * count. Output topology is emitted later, after the stream declaration.
 */
void
svga_dxbc_emit_gs_property(struct svga_dxbc_emitter *emit,
                           VGPU10_PRIMITIVE prim_type,
                           unsigned out_vertex_count,
                           unsigned invocations)
{
   VGPU10OpcodeToken0 opcode0;

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_GS_INPUT_PRIMITIVE;
   opcode0.primitive = prim_type;
   emit_property_instruction(emit, opcode0, 0, 0);

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_MAX_OUTPUT_VERTEX_COUNT;
   emit_property_instruction(emit, opcode0, 1, out_vertex_count);

   if (emit->version >= 50 && invocations > 0) {
      opcode0.value = 0;
      opcode0.opcodeType = VGPU10_OPCODE_DCL_GS_INSTANCE_COUNT;
      emit_property_instruction(emit, opcode0, 1, invocations);
   }
}


/**
 * Declare the compute shader thread group dimensions.
 * map tgsi's emit_compute_shader_declarations
 */
void
svga_dxbc_emit_cs_thread_group_decl(struct svga_dxbc_emitter *emit,
                                    unsigned width,
                                    unsigned height,
                                    unsigned depth)
{
   VGPU10OpcodeToken0 opcode0;

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_THREAD_GROUP;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_dword(emit, width);
   emit_dword(emit, height);
   emit_dword(emit, depth);
   end_emit_instruction(emit);
}


/**
 * Declare a GS output stream.
 */
void
svga_dxbc_emit_stream_declaration(struct svga_dxbc_emitter *emit,
                                  unsigned stream)
{
   assert(emit->unit == MESA_SHADER_GEOMETRY);
   assert(emit->version >= 41);

   begin_emit_instruction(emit);
   emit_opcode_precise(emit, VGPU10_OPCODE_DCL_STREAM, 0, false, false);
   emit_stream_register(emit, stream);
   end_emit_instruction(emit);
}


/**
 * Emit a geometry shader's vertex-emit or primitive-cut.
 *
 * Only SM5 can address a stream, so the pre-SM5 opcodes take no operand
 * and there is nothing but stream 0 to emit to.
 */
void
svga_dxbc_emit_stream_instruction(struct svga_dxbc_emitter *emit,
                                  VGPU10_OPCODE_TYPE opcode, unsigned stream)
{
   begin_emit_instruction(emit);
   emit_opcode_precise(emit, opcode, 0, false, false);

   if (emit->version >= 50)
      emit_stream_register(emit, stream);
   else
      assert(stream == 0);

   end_emit_instruction(emit);
}


void
svga_dxbc_emit_gs_prim_topology_property(
   struct svga_dxbc_emitter *emit, VGPU10_PRIMITIVE_TOPOLOGY prim_topology)
{
   VGPU10OpcodeToken0 opcode0;

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY;
   opcode0.primitiveTopology = prim_topology;
   emit_property_instruction(emit, opcode0, 0, 0);
}


/**
 * Add an output signature entry directly, without emitting a declaration.
 * GS declares the same register once per stream, so signature entries are
 * collected separately to avoid duplicates.
 */
void
svga_dxbc_add_shader_output_signature(struct svga_dxbc_emitter *emit,
                                      unsigned index,
                                      unsigned writemask,
                                      SVGA3dDXSignatureSemanticName sgnName)
{
   struct svga_shader_signature *sgn = &emit->signature;
   SVGA3dDXShaderSignatureEntry *sgnEntry =
      &sgn->outputs[sgn->header.numOutputSignatures++];
   set_shader_signature_entry(sgnEntry, index,
                              sgnName, writemask,
                              SVGADX_SIGNATURE_REGISTER_COMPONENT_UNKNOWN,
                              SVGADX_SIGNATURE_MIN_PRECISION_DEFAULT);
}


/**
 * Add a patch constant signature entry, for an output a hull shader's
 * fork phase writes: a tess factor or a per-patch output. These are
 * matched against the domain shader's patch constant inputs, so they go
 * in the patch constant signature and not the output signature.
 */
void
svga_dxbc_add_patch_constant_signature(struct svga_dxbc_emitter *emit,
                                       unsigned index,
                                       unsigned writemask,
                                       SVGA3dDXSignatureSemanticName sgnName)
{
   struct svga_shader_signature *sgn = &emit->signature;
   SVGA3dDXShaderSignatureEntry *sgnEntry =
      &sgn->patchConstants[sgn->header.numPatchConstantSignatures++];
   set_shader_signature_entry(sgnEntry, index,
                              sgnName, writemask,
                              SVGADX_SIGNATURE_REGISTER_COMPONENT_UNKNOWN,
                              SVGADX_SIGNATURE_MIN_PRECISION_DEFAULT);
}


/**
 * Declare the fragment depth output
 */
void
svga_dxbc_emit_fragdepth_output_declaration(struct svga_dxbc_emitter *emit)
{
   VGPU10OpcodeToken0 opcode0;
   VGPU10OperandToken0 operand0;
   VGPU10NameToken name_token;

   assert(emit->unit == MESA_SHADER_FRAGMENT);

   opcode0.value = operand0.value = name_token.value = 0;

   opcode0.opcodeType = VGPU10_OPCODE_DCL_OUTPUT;
   operand0.operandType = VGPU10_OPERAND_TYPE_OUTPUT_DEPTH;
   operand0.numComponents = VGPU10_OPERAND_1_COMPONENT;
   operand0.indexDimension = VGPU10_OPERAND_INDEX_0D;
   operand0.mask = 0;

   emit_decl_instruction(emit, opcode0, operand0, name_token, 0, 1);
}


/**
 * Declare the sample-mask output.
 */
void
svga_dxbc_emit_samplemask_output_declaration(struct svga_dxbc_emitter *emit)
{
   VGPU10OpcodeToken0 opcode0;
   VGPU10OperandToken0 operand0;
   VGPU10NameToken name_token;

   assert(emit->unit == MESA_SHADER_FRAGMENT);
   assert(emit->version >= 41);

   opcode0.value = operand0.value = name_token.value = 0;

   opcode0.opcodeType = VGPU10_OPCODE_DCL_OUTPUT;
   operand0.operandType = VGPU10_OPERAND_TYPE_OUTPUT_COVERAGE_MASK;
   operand0.numComponents = VGPU10_OPERAND_0_COMPONENT;
   operand0.indexDimension = VGPU10_OPERAND_INDEX_0D;
   operand0.mask = 0;

   emit_decl_instruction(emit, opcode0, operand0, name_token, 0, 1);
}


/**
 * Emit input register declarations for "count" consecutive registers from
 * "index". "size" is the array length, used only for 2D-indexed operands.
 */
void
svga_dxbc_emit_input_declaration(struct svga_dxbc_emitter *emit,
                                 VGPU10_OPCODE_TYPE opcodeType,
                                 VGPU10_OPERAND_TYPE operandType,
                                 VGPU10_OPERAND_INDEX_DIMENSION dim,
                                 unsigned index, unsigned size,
                                 VGPU10_SYSTEM_NAME name,
                                 VGPU10_OPERAND_NUM_COMPONENTS numComp,
                                 VGPU10_OPERAND_4_COMPONENT_SELECTION_MODE
                                    selMode,
                                 unsigned usageMask,
                                 VGPU10_INTERPOLATION_MODE interpMode,
                                 unsigned count,
                                 bool addIndexRange,
                                 bool addSignature,
                                 SVGA3dDXSignatureSemanticName sgnName)
{
   assert(usageMask <= VGPU10_OPERAND_4_COMPONENT_MASK_ALL);
   assert(opcodeType == VGPU10_OPCODE_DCL_INPUT ||
          opcodeType == VGPU10_OPCODE_DCL_INPUT_SIV ||
          opcodeType == VGPU10_OPCODE_DCL_INPUT_SGV ||
          opcodeType == VGPU10_OPCODE_DCL_INPUT_PS ||
          opcodeType == VGPU10_OPCODE_DCL_INPUT_PS_SIV ||
          opcodeType == VGPU10_OPCODE_DCL_INPUT_PS_SGV);
   assert(numComp <= VGPU10_OPERAND_4_COMPONENT);
   assert(selMode <= VGPU10_OPERAND_4_COMPONENT_MASK_MODE);
   assert(dim <= VGPU10_OPERAND_INDEX_3D);

   check_register_index(emit, opcodeType, index);

   for (unsigned j = 0; j < count; j++) {
      VGPU10OpcodeToken0 opcode0;
      VGPU10OperandToken0 operand0;
      VGPU10NameToken name_token;
      unsigned reg = index + j;

      opcode0.value = operand0.value = name_token.value = 0;

      opcode0.opcodeType = opcodeType;
      opcode0.interpolationMode = interpMode;
      operand0.operandType = operandType;
      operand0.numComponents = numComp;
      operand0.selectionMode = selMode;
      operand0.mask = usageMask;
      operand0.indexDimension = dim;
      operand0.index0Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;
      if (dim == VGPU10_OPERAND_INDEX_2D)
         operand0.index1Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;

      name_token.name = name;

      emit_decl_instruction(emit, opcode0, operand0, name_token, reg, size);

      if (emit->debug_dxbc) {
         debug_printf("emit_input_declaration index=%d operandType=%d\n",
                      reg, operand0.operandType);
      }

      /* Only register-mapped operands get a signature entry. */
      if (addSignature &&
          operandType == VGPU10_OPERAND_TYPE_INPUT_PATCH_CONSTANT) {
         struct svga_shader_signature *sgn = &emit->signature;
         SVGA3dDXShaderSignatureEntry *sgnEntry =
            &sgn->patchConstants[sgn->header.numPatchConstantSignatures++];
         set_shader_signature_entry(sgnEntry, reg, sgnName, usageMask,
            SVGADX_SIGNATURE_REGISTER_COMPONENT_UNKNOWN,
            SVGADX_SIGNATURE_MIN_PRECISION_DEFAULT);
      } else if (addSignature &&
                 (operandType == VGPU10_OPERAND_TYPE_INPUT ||
                  operandType == VGPU10_OPERAND_TYPE_INPUT_CONTROL_POINT)) {
         struct svga_shader_signature *sgn = &emit->signature;
         SVGA3dDXShaderSignatureEntry *sgnEntry =
            &sgn->inputs[sgn->header.numInputSignatures++];
         set_shader_signature_entry(
            sgnEntry, reg, sgnName, usageMask,
            SVGADX_SIGNATURE_REGISTER_COMPONENT_UNKNOWN,
            SVGADX_SIGNATURE_MIN_PRECISION_DEFAULT);
      }
   }

   if (addIndexRange && count > 1) {
      emit_index_range_declaration(emit, dim, operandType,
                                   numComp, usageMask, size, index, count);
   }
}


void
svga_dxbc_emit_output_declaration(struct svga_dxbc_emitter *emit,
                                  VGPU10_OPCODE_TYPE type, unsigned index,
                                  VGPU10_SYSTEM_NAME name,
                                  unsigned writemask,
                                  unsigned count,
                                  bool addIndexRange,
                                  bool addSignature,
                                  SVGA3dDXSignatureSemanticName sgnName)
{
   assert(writemask <= VGPU10_OPERAND_4_COMPONENT_MASK_ALL);
   assert(type == VGPU10_OPCODE_DCL_OUTPUT ||
          type == VGPU10_OPCODE_DCL_OUTPUT_SGV ||
          type == VGPU10_OPCODE_DCL_OUTPUT_SIV);

   check_register_index(emit, type, index);

   for (unsigned j = 0; j < count; j++) {
      VGPU10OpcodeToken0 opcode0;
      VGPU10OperandToken0 operand0;
      VGPU10NameToken name_token;
      unsigned reg = index + j;

      opcode0.value = operand0.value = name_token.value = 0;

      opcode0.opcodeType = type;
      operand0.operandType = VGPU10_OPERAND_TYPE_OUTPUT;
      operand0.numComponents = VGPU10_OPERAND_4_COMPONENT;
      operand0.selectionMode = VGPU10_OPERAND_4_COMPONENT_MASK_MODE;
      operand0.mask = writemask;
      operand0.indexDimension = VGPU10_OPERAND_INDEX_1D;
      operand0.index0Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;

      name_token.name = name;

      emit_decl_instruction(emit, opcode0, operand0, name_token, reg, 1);

      if (emit->debug_dxbc) {
         debug_printf("emit_output_declaration index=%d operandType=%d\n",
                      reg, operand0.operandType);
      }

      /* Capture output signature */
      if (addSignature) {
         struct svga_shader_signature *sgn = &emit->signature;
         SVGA3dDXShaderSignatureEntry *sgnEntry =
            &sgn->outputs[sgn->header.numOutputSignatures++];
         set_shader_signature_entry(
            sgnEntry, reg, sgnName, writemask,
            SVGADX_SIGNATURE_REGISTER_COMPONENT_UNKNOWN,
            SVGADX_SIGNATURE_MIN_PRECISION_DEFAULT);
      }
   }

   if (addIndexRange && count > 1) {
      emit_index_range_declaration(emit, VGPU10_OPERAND_INDEX_1D,
                                   VGPU10_OPERAND_TYPE_OUTPUT,
                                   VGPU10_OPERAND_4_COMPONENT,
                                   writemask, 1, index, count);
   }
}


/**
 * Translate gallium shader stage into VGPU10 program type.
 */
static VGPU10_PROGRAM_TYPE
translate_shader_type(mesa_shader_stage type)
{
   switch (type) {
   case MESA_SHADER_VERTEX:
      return VGPU10_VERTEX_SHADER;
   case MESA_SHADER_GEOMETRY:
      return VGPU10_GEOMETRY_SHADER;
   case MESA_SHADER_FRAGMENT:
      return VGPU10_PIXEL_SHADER;
   case MESA_SHADER_TESS_CTRL:
      return VGPU10_HULL_SHADER;
   case MESA_SHADER_TESS_EVAL:
      return VGPU10_DOMAIN_SHADER;
   case MESA_SHADER_COMPUTE:
      return VGPU10_COMPUTE_SHADER;
   default:
      assert(!"Unexpected shader type");
      return VGPU10_VERTEX_SHADER;
   }
}


/**
 * Emit dxbc shader header
 */
/**
 * Declare the tessellator domain, in a hull shader or a domain shader.
 */
static void
svga_dxbc_emit_tessellator_domain(struct svga_dxbc_emitter *emit,
                                  enum mesa_prim prim_mode)
{
   VGPU10OpcodeToken0 opcode0;

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_TESS_DOMAIN;
   switch (prim_mode) {
   case MESA_PRIM_QUADS:
   case MESA_PRIM_LINES:
      opcode0.tessDomain = VGPU10_TESSELLATOR_DOMAIN_QUAD;
      break;
   case MESA_PRIM_TRIANGLES:
      opcode0.tessDomain = VGPU10_TESSELLATOR_DOMAIN_TRI;
      break;
   default:
      debug_printf("svga_nir_to_dxbc: invalid tessellator prim mode %d\n",
                   prim_mode);
      opcode0.tessDomain = VGPU10_TESSELLATOR_DOMAIN_UNDEFINED;
   }
   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   end_emit_instruction(emit);
}


/**
 * The declarations that describe the hull shader as a whole: the control
 * point counts and the tessellator's domain, output primitive and
 * partitioning. They all come from the compile key.
 */
void
svga_dxbc_emit_hull_shader_declarations(struct svga_dxbc_emitter *emit,
                                        const struct svga_compile_key *key)
{
   VGPU10OpcodeToken0 opcode0;

   assert(key->tcs.vertices_per_patch > 0 &&
          key->tcs.vertices_per_patch <= 32);

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_INPUT_CONTROL_POINT_COUNT;
   opcode0.controlPointCount = key->tcs.vertices_per_patch;
   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   end_emit_instruction(emit);

   assert(key->tcs.vertices_out <= 32);

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_OUTPUT_CONTROL_POINT_COUNT;
   opcode0.controlPointCount = key->tcs.vertices_out;
   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   end_emit_instruction(emit);

   svga_dxbc_emit_tessellator_domain(emit, key->tcs.prim_mode);

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_TESS_OUTPUT_PRIMITIVE;
   if (key->tcs.point_mode) {
      opcode0.tessOutputPrimitive = VGPU10_TESSELLATOR_OUTPUT_POINT;
   } else if (key->tcs.prim_mode == MESA_PRIM_LINES) {
      opcode0.tessOutputPrimitive = VGPU10_TESSELLATOR_OUTPUT_LINE;
   } else {
      assert(key->tcs.prim_mode == MESA_PRIM_QUADS ||
             key->tcs.prim_mode == MESA_PRIM_TRIANGLES);

      /* The clockwise flag is the winding GL asked for, the device wants
       * the winding it should generate, which is the opposite.
       */
      opcode0.tessOutputPrimitive = key->tcs.vertices_order_cw
         ? VGPU10_TESSELLATOR_OUTPUT_TRIANGLE_CCW
         : VGPU10_TESSELLATOR_OUTPUT_TRIANGLE_CW;
   }
   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   end_emit_instruction(emit);

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_TESS_PARTITIONING;
   switch (key->tcs.spacing) {
   case PIPE_TESS_SPACING_FRACTIONAL_ODD:
      opcode0.tessPartitioning =
         VGPU10_TESSELLATOR_PARTITIONING_FRACTIONAL_ODD;
      break;
   case PIPE_TESS_SPACING_FRACTIONAL_EVEN:
      opcode0.tessPartitioning =
         VGPU10_TESSELLATOR_PARTITIONING_FRACTIONAL_EVEN;
      break;
   case PIPE_TESS_SPACING_EQUAL:
      opcode0.tessPartitioning = VGPU10_TESSELLATOR_PARTITIONING_INTEGER;
      break;
   default:
      debug_printf("svga_nir_to_dxbc: invalid tessellator spacing %d\n",
                   key->tcs.spacing);
      opcode0.tessPartitioning = VGPU10_TESSELLATOR_PARTITIONING_UNDEFINED;
   }
   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   end_emit_instruction(emit);
}


/**
 * The declarations that describe the domain shader as a whole: the input
 * control point count and the tessellator's domain.
 */
void
svga_dxbc_emit_domain_shader_declarations(struct svga_dxbc_emitter *emit,
                                          unsigned vertices_per_patch,
                                          enum mesa_prim prim_mode)
{
   VGPU10OpcodeToken0 opcode0;

   assert(vertices_per_patch <= 32);

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_INPUT_CONTROL_POINT_COUNT;
   opcode0.controlPointCount = vertices_per_patch;
   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   end_emit_instruction(emit);

   svga_dxbc_emit_tessellator_domain(emit, prim_mode);
}


/**
 * Start a hull shader phase: VGPU10_OPCODE_HS_CONTROL_POINT_PHASE or
 * VGPU10_OPCODE_HS_FORK_PHASE. Everything up to the next phase belongs to
 * it, declarations included.
 */
void
svga_dxbc_emit_hull_shader_phase(struct svga_dxbc_emitter *emit,
                                 VGPU10_OPCODE_TYPE opcode)
{
   VGPU10OpcodeToken0 opcode0;

   opcode0.value = 0;
   opcode0.opcodeType = opcode;
   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   end_emit_instruction(emit);
}


static bool
svga_dxbc_emit_header(struct svga_dxbc_emitter *emit)
{
   VGPU10ProgramToken ptoken;
   VGPU10OpcodeToken0 token;

   /* First token: VGPU10ProgramToken  (version info, program type */

   /* Maximum supported shader version is 50 */
   unsigned version = MIN2(emit->version, 50);

   ptoken.value = 0; /* init whole token to zero */
   ptoken.majorVersion = version / 10;
   ptoken.minorVersion = version % 10;
   ptoken.programType = translate_shader_type(emit->unit);
   if (!emit_dword(emit, ptoken.value))
      return false;

   /* Second token: total length of shader, in tokens.  We can't fill this
    * in until we're all done.  Emit zero for now.
    */
   if (!emit_dword(emit, 0))
      return false;

   if (emit->version >= 50 && emit->unit == MESA_SHADER_TESS_CTRL) {
      /* For hull shader, we need to start the declarations phase first before
       * emitting any declarations including the global flags.
       */
      token.value = 0;
      token.opcodeType = VGPU10_OPCODE_HS_DECLS;
      begin_emit_instruction(emit);
      emit_dword(emit, token.value);
      end_emit_instruction(emit);
   }

   /* A shader declares its global flags once, so this is the only such
    * token. The double-precision flag is known now; refactoringAllowed
    * is not, since it depends on whether the shader turns out to use the
    * precise qualifier, so the token is completed in
    * svga_dxbc_module_complete().
    */
   emit->reserved_token =
      (emit->ptr - emit->buf) / sizeof(VGPU10OpcodeToken0);
   token.value = 0;
   token.opcodeType = VGPU10_OPCODE_DCL_GLOBAL_FLAGS;
   token.instructionLength = 1;
   token.enableDoublePrecisionFloatOps = (version >= 50);
   if (!emit_dword(emit, token.value))
      return false;

   return true;
}


/**
 * Initialize the dxbc emitter module.
 */
struct svga_dxbc_emitter *
svga_dxbc_module_init(struct svga_context *svga,
                      mesa_shader_stage unit,
                      unsigned version)
{
   struct svga_dxbc_emitter *emit;
   struct svga_screen *svgascreen = svga_screen(svga->pipe.screen);

   emit = alloc_emitter();
   if (!emit)
      return NULL;

   emit->debug_dxbc = svgascreen->debug.nir;

   /* shader stage */
   emit->unit = unit;

   emit->version = version;

   /* shader limits */
   emit->max_vs_inputs  = svgascreen->max_vs_inputs;
   emit->max_vs_outputs = svgascreen->max_vs_outputs;
   emit->max_gs_inputs  = svgascreen->max_gs_inputs;

   /* shader signature version */
   emit->signature.header.headerVersion = SVGADX_SIGNATURE_HEADER_VERSION_0;

   if (!svga_dxbc_emit_header(emit)) {
      FREE(emit->buf);
      FREE(emit);
      return NULL;
   }

   return emit;
}


/**
 * Whether the token buffer could not grow, so that tokens are missing.
 */
bool
svga_dxbc_out_of_memory(const struct svga_dxbc_emitter *emit)
{
   return emit->out_of_memory;
}


/**
 * Returns number of emitted tokens and the token string.
 */
void
svga_dxbc_get_tokens(struct svga_dxbc_emitter *emit,
                     unsigned *num_tokens, unsigned **tokens)
{

   *num_tokens = emit_get_num_tokens(emit);
   *tokens = (unsigned *)emit->buf;
}


static void
dump_signature_entries(unsigned count,
                       SVGA3dDXShaderSignatureEntry *s)
{
   for (unsigned i = 0; i < count; i++, s++) {
      debug_printf("regIndex=%d name=%d mask=0x%x compType=%d "
                   "minPrecision=%d\n",
                   s->registerIndex, s->semanticName,
                   s->mask, s->componentType, s->minPrecision);
   }
}


/**
 * Debugging utility to dump the shader signatures.
 */
static void
dump_signatures(struct svga_dxbc_emitter *emit)
{
   struct svga_shader_signature *sgn = &emit->signature;
   SVGA3dDXShaderSignatureHeader *header = &sgn->header;

   debug_printf("Shader Signatures:\n");
   debug_printf("Inputs:\n");
   dump_signature_entries(header->numInputSignatures, &sgn->inputs[0]);
   debug_printf("Outputs:\n");
   dump_signature_entries(header->numOutputSignatures, &sgn->outputs[0]);
   debug_printf("PatchConstants:\n");
   dump_signature_entries(header->numPatchConstantSignatures,
                          &sgn->patchConstants[0]);
}


/**
 * Returns the shader signature info.
 */
void
svga_dxbc_get_signature(struct svga_dxbc_emitter *emit, unsigned *retLen,
                        SVGA3dDXShaderSignatureHeader **retSgn)
{
   struct svga_shader_signature *sgn = &emit->signature;
   SVGA3dDXShaderSignatureHeader *header = &sgn->header;

   /* Calculate the signature length */
   unsigned sgnLen = sizeof(SVGA3dDXShaderSignatureHeader) +
                        (header->numInputSignatures +
                         header->numOutputSignatures +
                         header->numPatchConstantSignatures) *
                        sizeof(SVGA3dDXShaderSignatureEntry);

   /* Allocate buffer for the signature info */
   char *sgnBuf = CALLOC(1, sgnLen);

   *retLen = sgnLen;
   *retSgn = (SVGA3dDXShaderSignatureHeader *)sgnBuf;

   /* Copy the signature info to the shader variant structure */
   memcpy(sgnBuf, header, sizeof(SVGA3dDXShaderSignatureHeader));
   sgnBuf += sizeof(SVGA3dDXShaderSignatureHeader);

   if (header->numInputSignatures) {
      sgnLen =
         header->numInputSignatures * sizeof(SVGA3dDXShaderSignatureEntry);
      memcpy(sgnBuf, &sgn->inputs[0], sgnLen);
      sgnBuf += sgnLen;
   }

   if (header->numOutputSignatures) {
      sgnLen =
         header->numOutputSignatures * sizeof(SVGA3dDXShaderSignatureEntry);
      memcpy(sgnBuf, &sgn->outputs[0], sgnLen);
      sgnBuf += sgnLen;
   }

   if (header->numPatchConstantSignatures) {
      sgnLen =
         header->numPatchConstantSignatures *
         sizeof(SVGA3dDXShaderSignatureEntry);
      memcpy(sgnBuf, &sgn->patchConstants[0], sgnLen);
   }

   if (emit->debug_dxbc) {
      dump_signatures(emit);
   }
}


static void
svga_dxbc_dump_dx10_shader_tokens(struct svga_dxbc_emitter *emit,
                                  const unsigned *tokens)
{
   if (emit->debug_dxbc) {
      debug_printf("### VGPU10 Shader (from NIR, stage %u, sm%u, "
                   "%u tokens):\n",
                   emit->unit, emit->version, emit_get_num_tokens(emit));
      const unsigned num_tokens = emit_get_num_tokens(emit);
      for (unsigned i = 0; i < num_tokens; i++)
         debug_printf("0x%08x%s", tokens[i], (i % 8 == 7) ? "\n" : " ");
      if (num_tokens % 8)
         debug_printf("\n");
      debug_printf("#####################################\n");
   }
}


/**
 * Mark this shader module as completed and replace the
 * second token with the total shader length.
 */
void
svga_dxbc_module_complete(struct svga_dxbc_emitter *emit)
{

   /* Terminate program */
   svga_dxbc_emit_instruction_opn(emit, VGPU10_OPCODE_RET,
                                  0, NULL, 0, NULL);

   /* Replace the second token with total shader length */
   VGPU10ProgramToken *tokens = (VGPU10ProgramToken *) emit->buf;
   tokens[1].value = emit_get_num_tokens(emit);

   /* Finish the global flags token emit_header() reserved. Its opcode and
    * the double-precision flag are already in place.
    */
   VGPU10OpcodeToken0 *ptoken;
   ptoken = (VGPU10OpcodeToken0 *)&tokens[emit->reserved_token];
   assert(ptoken->opcodeType == VGPU10_OPCODE_DCL_GLOBAL_FLAGS);
   ptoken->refactoringAllowed = !emit->uses_precise_qualifier;
   ptoken->forceEarlyDepthStencil = (emit->version >= 50 &&
                                     emit->fs.forceEarlyDepthStencil);

   svga_dxbc_dump_dx10_shader_tokens(emit, (const unsigned *)tokens);
}


/**
 * Release the ownership of the token buffer.
 */
void
svga_dxbc_module_release(struct svga_dxbc_emitter *emit)
{

   /* When the dxbc module is done, the token buffer will be
    * owned by the shader variant.
    */
   emit->buf = NULL;
}


/**
 * Delete the dxbc emitter module. Safe to call whether or not
 * svga_dxbc_module_release() was already called -- emit->buf will be NULL
 * in that case, and FREE(NULL) is a no-op.
 */
void
svga_dxbc_module_destroy(struct svga_dxbc_emitter *emit)
{

   assert(emit);
   FREE(emit->buf);
   FREE(emit);
}

/**
 * Force the early depth and stencil tests of a fragment shader. The flag
 * lives in the global flags token, which svga_dxbc_module_complete()
 * finishes.
 */
void
svga_dxbc_set_force_early_depth_stencil(struct svga_dxbc_emitter *emit)
{
   emit->fs.forceEarlyDepthStencil = true;
}


/**
 * Declare the compute shader's thread group shared memory (TGSM) block.
 * matching the TGSI path's emit_memory_declarations()
 * ("Current state tracker only declares one shared memory for GLSL").
 */
void
svga_dxbc_emit_cs_memory_decl(struct svga_dxbc_emitter *emit,
                              unsigned byte_count,
                              bool globally_coherent)
{
   VGPU10OpcodeToken0 opcode0;
   VGPU10OperandToken0 operand0;

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_TGSM_RAW;
   opcode0.globallyCoherent = globally_coherent ? 1 : 0;

   operand0.value = 0;
   operand0.operandType = VGPU10_OPERAND_TYPE_THREAD_GROUP_SHARED_MEMORY;
   operand0.numComponents = VGPU10_OPERAND_0_COMPONENT;
   operand0.indexDimension = VGPU10_OPERAND_INDEX_1D;
   operand0.index0Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_dword(emit, operand0.value);
   emit_dword(emit, 0); /* the single declared block's index */
   emit_dword(emit, byte_count);
   end_emit_instruction(emit);
}

/**
 * Emit a SYNC instruction: a combined execution/memory barrier. It takes
 * no operands, just flags on the opcode token for what to synchronize,
 * matching the TGSI path's emit_barrier()/emit_memory_barrier() (which
 * emit the same instruction from two different TGSI opcodes).
 */
void
svga_dxbc_emit_sync_instruction(struct svga_dxbc_emitter *emit,
                                bool threads_in_group,
                                bool thread_group_shared,
                                bool uav_memory_group,
                                bool uav_memory_global)
{
   VGPU10OpcodeToken0 opcode0;

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_SYNC;
   opcode0.syncThreadsInGroup = threads_in_group ? 1 : 0;
   opcode0.syncThreadGroupShared = thread_group_shared ? 1 : 0;
   opcode0.syncUAVMemoryGroup = uav_memory_group ? 1 : 0;
   opcode0.syncUAVMemoryGlobal = uav_memory_global ? 1 : 0;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   end_emit_instruction(emit);
}

/**
 * Declare a typed UAV for a shader image, matching TGSI's
 * emit_image_declarations() in svga_tgsi_vgpu10.c.
 */
void
svga_dxbc_emit_uav_typed_declaration(struct svga_dxbc_emitter *emit,
                                     unsigned uav_index,
                                     VGPU10_RESOURCE_DIMENSION dim,
                                     VGPU10_RESOURCE_RETURN_TYPE return_type,
                                     bool globally_coherent)
{
   VGPU10OpcodeToken0 opcode0;
   VGPU10OperandToken0 operand0;
   VGPU10ResourceReturnTypeToken rt;

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_UAV_TYPED;
   opcode0.uavResourceDimension = dim;
   opcode0.globallyCoherent = globally_coherent ? 1 : 0;

   operand0.value = 0;
   operand0.numComponents = VGPU10_OPERAND_0_COMPONENT;
   operand0.operandType = VGPU10_OPERAND_TYPE_UAV;
   operand0.indexDimension = VGPU10_OPERAND_INDEX_1D;
   operand0.index0Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;

   rt.value = 0;
   rt.component0 = rt.component1 =
   rt.component2 = rt.component3 = return_type;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_dword(emit, operand0.value);
   emit_dword(emit, uav_index);
   emit_dword(emit, rt.value);
   end_emit_instruction(emit);
}


/**
 * Declare a raw (untyped, byte addressed) UAV for a shader storage buffer
 * or an atomic counter buffer, matching TGSI's
 * emit_shader_buf_declarations()/emit_atomic_buf_declarations(). TGSI
 * leaves the dimension as UNKNOWN for shader buffers but sets it to
 * BUFFER for atomic counter buffers; neither is believed to matter to a
 * raw UAV, so both are reproduced here via the caller-supplied dim.
 */
void
svga_dxbc_emit_uav_raw_declaration(struct svga_dxbc_emitter *emit,
                                   unsigned uav_index,
                                   VGPU10_RESOURCE_DIMENSION dim,
                                   bool globally_coherent,
                                   bool has_counter)
{
   VGPU10OpcodeToken0 opcode0;
   VGPU10OperandToken0 operand0;

   opcode0.value = 0;
   opcode0.opcodeType = VGPU10_OPCODE_DCL_UAV_RAW;
   opcode0.uavResourceDimension = dim;
   opcode0.globallyCoherent = globally_coherent ? 1 : 0;
   opcode0.uavHasCounter = has_counter ? 1 : 0;

   operand0.value = 0;
   operand0.numComponents = VGPU10_OPERAND_0_COMPONENT;
   operand0.operandType = VGPU10_OPERAND_TYPE_UAV;
   operand0.indexDimension = VGPU10_OPERAND_INDEX_1D;
   operand0.index0Representation = VGPU10_OPERAND_INDEX_IMMEDIATE32;

   begin_emit_instruction(emit);
   emit_dword(emit, opcode0.value);
   emit_dword(emit, operand0.value);
   emit_dword(emit, uav_index);
   end_emit_instruction(emit);
}
