/*
 * Copyright (c) 2026 Broadcom. All Rights Reserved.
 * The term “Broadcom” refers to Broadcom Inc.
 * and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */

/**
 * The NIR to VGPU9 (SM3.0) translator. It walks the NIR shader as
 * svga_nir_compile_shader() lowers it, and writes the tokens with the
 * token emitter at the top of this file.
 */

#include "svga_nir.h"

#include <assert.h>
#include <string.h>

#include "util/u_bitmask.h"
#include "util/u_memory.h"
#include "util/u_qsort.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_legacy.h"

#include "svga_context.h"
#include "svga_debug.h"
#include "svga_shader.h"
#include "svga_shader_nir.h"
#include "svga3d_shaderdefs.h"


/*
 * The VGPU9 token emitter: the instruction, operand and declaration
 * tokens of an SM3.0 shader. The translator below drives it.
 */

/**
 * A source operand: the register token, and for a relative one the
 * address register token that follows it.
 */
struct svga_vgpu9_src {
   SVGA3dShaderSrcToken base;
   SVGA3dShaderSrcToken indirect;
};

/** Pack x, y, z, w (each 0-3) into a source token swizzle. */
#define SVGA_VGPU9_SWIZZLE(x, y, z, w) \
   ((x) | ((y) << 2) | ((z) << 4) | ((w) << 6))

#define SVGA_VGPU9_SWIZZLE_XYZW SVGA_VGPU9_SWIZZLE(0, 1, 2, 3)


static inline SVGA3dShaderInstToken
svga_vgpu9_inst(SVGA3dShaderOpCodeType op)
{
   SVGA3dShaderInstToken inst;

   inst.value = 0;
   inst.op = op;
   return inst;
}


/** An instruction with a comparison, such as IFC, BREAKC or SETP. */
static inline SVGA3dShaderInstToken
svga_vgpu9_inst_comp(SVGA3dShaderOpCodeType op,
                     SVGA3dShaderOpCodeCompFnType comp)
{
   SVGA3dShaderInstToken inst = svga_vgpu9_inst(op);

   inst.control = comp;
   return inst;
}


static inline SVGA3dShaderDestToken
svga_vgpu9_dst(SVGA3dShaderRegType file, unsigned num)
{
   SVGA3dShaderDestToken dst;

   assert(num < (1 << 11));
   assert(file <= SVGA3DREG_PREDICATE);

   dst.value = 0;
   dst.num = num;
   dst.type_upper = file >> 3;
   dst.type_lower = file & 0x7;
   dst.mask = SVGA3DWRITEMASK_ALL;
   dst.reserved0 = 1;
   return dst;
}


static inline SVGA3dShaderDestToken
svga_vgpu9_dst_writemask(SVGA3dShaderDestToken dst, unsigned mask)
{
   assert(dst.mask & mask);
   dst.mask &= mask;
   return dst;
}


static inline SVGA3dShaderDestToken
svga_vgpu9_dst_saturate(SVGA3dShaderDestToken dst)
{
   dst.dstMod |= SVGA3DDSTMOD_SATURATE;
   return dst;
}


static inline struct svga_vgpu9_src
svga_vgpu9_src(SVGA3dShaderRegType file, unsigned num)
{
   struct svga_vgpu9_src src;

   assert(num < (1 << 11));
   assert(file <= SVGA3DREG_PREDICATE);

   src.base.value = 0;
   src.base.num = num;
   src.base.type_upper = file >> 3;
   src.base.type_lower = file & 0x7;
   src.base.swizzle = SVGA_VGPU9_SWIZZLE_XYZW;
   src.base.reserved0 = 1;
   src.indirect.value = 0;
   return src;
}


/** Read back a register that was written as dst. */
static inline struct svga_vgpu9_src
svga_vgpu9_src_from_dst(SVGA3dShaderDestToken dst)
{
   return svga_vgpu9_src(SVGA3dShaderGetRegType(dst.value), dst.num);
}


static inline SVGA3dShaderDestToken
svga_vgpu9_dst_from_src(struct svga_vgpu9_src src)
{
   return svga_vgpu9_dst(SVGA3dShaderGetRegType(src.base.value),
                         src.base.num);
}


/** Compose a swizzle with the one src already has. */
static inline struct svga_vgpu9_src
svga_vgpu9_src_swizzle(struct svga_vgpu9_src src,
                       unsigned x, unsigned y, unsigned z, unsigned w)
{
   const unsigned cur = src.base.swizzle;

   assert(x < 4 && y < 4 && z < 4 && w < 4);

   src.base.swizzle = SVGA_VGPU9_SWIZZLE((cur >> (x * 2)) & 0x3,
                                         (cur >> (y * 2)) & 0x3,
                                         (cur >> (z * 2)) & 0x3,
                                         (cur >> (w * 2)) & 0x3);
   return src;
}


static inline struct svga_vgpu9_src
svga_vgpu9_src_scalar(struct svga_vgpu9_src src, unsigned comp)
{
   return svga_vgpu9_src_swizzle(src, comp, comp, comp, comp);
}


static inline struct svga_vgpu9_src
svga_vgpu9_src_negate(struct svga_vgpu9_src src)
{
   switch (src.base.srcMod) {
   case SVGA3DSRCMOD_NONE:   src.base.srcMod = SVGA3DSRCMOD_NEG;    break;
   case SVGA3DSRCMOD_NEG:    src.base.srcMod = SVGA3DSRCMOD_NONE;   break;
   case SVGA3DSRCMOD_ABS:    src.base.srcMod = SVGA3DSRCMOD_ABSNEG; break;
   case SVGA3DSRCMOD_ABSNEG: src.base.srcMod = SVGA3DSRCMOD_ABS;    break;
   default:
      assert(!"svga_vgpu9_src_negate: unexpected source modifier");
   }
   return src;
}


static inline struct svga_vgpu9_src
svga_vgpu9_src_abs(struct svga_vgpu9_src src)
{
   src.base.srcMod = SVGA3DSRCMOD_ABS;
   return src;
}


/**
 * Index src relative to one component of an address register (a0 or
 * aL).
 */
static inline struct svga_vgpu9_src
svga_vgpu9_src_indirect(struct svga_vgpu9_src src,
                        struct svga_vgpu9_src addr, unsigned comp)
{
   src.base.relAddr = 1;
   src.indirect = svga_vgpu9_src_scalar(addr, comp).base;
   return src;
}


struct svga_vgpu9_emitter
{
   /* The token output buffer */
   unsigned size;
   char *buf;
   char *ptr;

   mesa_shader_stage unit;

   /* Byte offset of the current instruction's opcode token. The size
    * field of an instruction token counts the tokens that follow it, so
    * it is filled in when the next instruction starts.
    */
   unsigned insn_offset;

   bool failed;   /* out of memory */
};


static bool
expand(struct svga_vgpu9_emitter *emit)
{
   unsigned newsize = emit->size * 2;
   char *new_buf = REALLOC(emit->buf, emit->size, newsize);

   if (!new_buf) {
      emit->failed = true;
      return false;
   }

   emit->ptr = new_buf + (emit->ptr - emit->buf);
   emit->buf = new_buf;
   emit->size = newsize;
   return true;
}


static bool
reserve(struct svga_vgpu9_emitter *emit, unsigned nr_dwords)
{
   while (emit->ptr - emit->buf + nr_dwords * sizeof(uint32) >= emit->size) {
      if (!expand(emit))
         return false;
   }
   return true;
}


static bool
emit_dword(struct svga_vgpu9_emitter *emit, uint32 dword)
{
   if (!reserve(emit, 1))
      return false;

   *(uint32 *)emit->ptr = dword;
   emit->ptr += sizeof(dword);
   return true;
}


static bool
emit_dwords(struct svga_vgpu9_emitter *emit, const uint32 *dwords,
            unsigned nr)
{
   if (!reserve(emit, nr))
      return false;

   memcpy(emit->ptr, dwords, nr * sizeof(*dwords));
   emit->ptr += nr * sizeof(*dwords);
   return true;
}


/**
 * Start an instruction, finishing the size of the previous one, as
 * svga_shader_emit_opcode() does on the TGSI path.
 */
static bool
emit_opcode(struct svga_vgpu9_emitter *emit, SVGA3dShaderInstToken inst)
{
   if (!reserve(emit, 1))
      return false;

   if (emit->insn_offset) {
      SVGA3dShaderInstToken *prev =
         (SVGA3dShaderInstToken *)(emit->buf + emit->insn_offset);
      SVGA3dShaderInstToken *here = (SVGA3dShaderInstToken *)emit->ptr;

      prev->size = (here - prev) - 1;
   }

   emit->insn_offset = emit->ptr - emit->buf;
   return emit_dword(emit, inst.value);
}


static bool
emit_src(struct svga_vgpu9_emitter *emit, const struct svga_vgpu9_src *src)
{
   if (src->base.relAddr) {
      assert(src->indirect.reserved0);
      return emit_dword(emit, src->base.value) &&
             emit_dword(emit, src->indirect.value);
   }

   assert(src->base.reserved0);
   return emit_dword(emit, src->base.value);
}


/**
 * Create the emitter for a vertex or fragment shader, and emit the
 * version token.
 */
static struct svga_vgpu9_emitter *
svga_vgpu9_module_init(mesa_shader_stage unit)
{
   struct svga_vgpu9_emitter *emit = CALLOC_STRUCT(svga_vgpu9_emitter);
   SVGA3dShaderVersion header;

   if (!emit)
      return NULL;

   assert(unit == MESA_SHADER_VERTEX || unit == MESA_SHADER_FRAGMENT);

   emit->unit = unit;
   emit->size = 1024;
   emit->buf = MALLOC(emit->size);
   if (!emit->buf) {
      FREE(emit);
      return NULL;
   }
   emit->ptr = emit->buf;

   header.value = unit == MESA_SHADER_VERTEX ? SVGA3D_VS_30 : SVGA3D_PS_30;
   emit_dword(emit, header.value);

   return emit;
}


/**
 * Terminate the shader. The device doesn't take a shader that does not
 * end with END.
 */
static void
svga_vgpu9_module_complete(struct svga_vgpu9_emitter *emit)
{
   emit_opcode(emit, svga_vgpu9_inst(SVGA3DOP_END));
}


/** Whether the emitter ran out of memory at some point. */
static bool
svga_vgpu9_module_failed(const struct svga_vgpu9_emitter *emit)
{
   return emit->failed;
}


static void
svga_vgpu9_get_tokens(struct svga_vgpu9_emitter *emit,
                      unsigned *num_tokens, unsigned **tokens)
{
   *num_tokens = (emit->ptr - emit->buf) / sizeof(unsigned);
   *tokens = (unsigned *)emit->buf;
}


/**
 * Give up the token buffer, which the shader variant now owns, see
 * svga_vgpu9_get_tokens().
 */
static void
svga_vgpu9_module_release(struct svga_vgpu9_emitter *emit)
{
   emit->buf = NULL;
}


/** Safe to call whether or not svga_vgpu9_module_release() was. */
static void
svga_vgpu9_module_destroy(struct svga_vgpu9_emitter *emit)
{
   FREE(emit->buf);
   FREE(emit);
}


/**
 * Emit an instruction: the opcode token, then the destination, if dst
 * isn't NULL, then the sources.
 */
static bool
svga_vgpu9_emit_op(struct svga_vgpu9_emitter *emit,
                   SVGA3dShaderInstToken inst,
                   const SVGA3dShaderDestToken *dst,
                   unsigned num_srcs,
                   const struct svga_vgpu9_src *srcs)
{
   if (!emit_opcode(emit, inst))
      return false;

   if (dst && !emit_dword(emit, dst->value))
      return false;

   for (unsigned i = 0; i < num_srcs; i++) {
      if (!emit_src(emit, &srcs[i]))
         return false;
   }
   return true;
}


/**
 * Declare an input or output register with its usage, for example
 * "dcl_texcoord3 v1" for SVGA3D_DECLUSAGE_TEXCOORD and index 3. The
 * vPos and vFace registers are declared with usage and index 0.
 */
static bool
svga_vgpu9_emit_dcl(struct svga_vgpu9_emitter *emit,
                    SVGA3dShaderDestToken reg,
                    unsigned usage, unsigned index)
{
   SVGA3DOpDclArgs dcl;

   assert(index < 16);
   assert(usage <= SVGA3D_DECLUSAGE_MAX);

   dcl.values[0] = 0;
   dcl.values[1] = 0;
   dcl.dst = reg;
   dcl.usage = usage;
   dcl.index = index;
   dcl.values[0] |= 1u << 31;

   return emit_opcode(emit, svga_vgpu9_inst(SVGA3DOP_DCL)) &&
          emit_dwords(emit, dcl.values, ARRAY_SIZE(dcl.values));
}


/** Declare a sampler, "dcl_2d s0" for example. */
static bool
svga_vgpu9_emit_sampler_dcl(struct svga_vgpu9_emitter *emit,
                            unsigned unit, SVGA3dShaderSamplerType type)
{
   SVGA3DOpDclArgs dcl;

   dcl.values[0] = 0;
   dcl.values[1] = 0;
   dcl.dst = svga_vgpu9_dst(SVGA3DREG_SAMPLER, unit);
   dcl.type = type;
   dcl.values[0] |= 1u << 31;

   return emit_opcode(emit, svga_vgpu9_inst(SVGA3DOP_DCL)) &&
          emit_dwords(emit, dcl.values, ARRAY_SIZE(dcl.values));
}


/** Define the float constant c[index]. */
static bool
svga_vgpu9_emit_def(struct svga_vgpu9_emitter *emit, unsigned index,
                    const float value[4])
{
   SVGA3DOpDefArgs def;

   def.dst = svga_vgpu9_dst(SVGA3DREG_CONST, index);
   memcpy(def.constValues, value, sizeof(def.constValues));

   return emit_opcode(emit, svga_vgpu9_inst(SVGA3DOP_DEF)) &&
          emit_dwords(emit, def.values, ARRAY_SIZE(def.values));
}


/**
 * Define the integer constant i[index], used for the iteration count,
 * start and step of LOOP.
 */
static bool
svga_vgpu9_emit_defi(struct svga_vgpu9_emitter *emit, unsigned index,
                     const int value[4])
{
   SVGA3DOpDefArgs def;

   def.dst = svga_vgpu9_dst(SVGA3DREG_CONSTINT, index);
   memcpy(def.constIValues, value, sizeof(def.constIValues));

   return emit_opcode(emit, svga_vgpu9_inst(SVGA3DOP_DEFI)) &&
          emit_dwords(emit, def.values, ARRAY_SIZE(def.values));
}


struct svga_ntv_emitter {
   struct svga_vgpu9_emitter *module;
   mesa_shader_stage unit;

   struct svga_context *ctx;
   struct nir_shader *nir;
   const struct svga_shader *shader;
   const struct svga_shader_info *shader_info;
   struct svga_compile_key key;
   const struct svga_shader_const_offset *const_offsets;

   bool failed;   /* the shader does not fit in VGPU9's registers */

   /* The register each input and output driver location is read from
    * or written to. An unset output_map entry has value 0.
    */
   struct svga_vgpu9_src input_map[PIPE_MAX_SHADER_INPUTS];
   SVGA3dShaderDestToken output_map[PIPE_MAX_SHADER_OUTPUTS];

   unsigned num_input_regs;    /* v# declared */
   unsigned num_output_regs;   /* o# declared, vertex shader only */
   unsigned num_temps;         /* r# taken */

   struct {
      /* The position and the point size are written to temps, and only
       * copied to their output registers at the end, see
       * emit_vs_postamble(). VGPU9 has no depth in the fragment
       * position, so the position's z and w are copied to a texcoord
       * too, which the fog coordinate shares.
       */
      SVGA3dShaderDestToken pos_temp, pos_out;
      SVGA3dShaderDestToken psiz_temp, psiz_out;
      SVGA3dShaderDestToken depth_fog_out;
   } vs;

   /* Temps for the NIR values, by SSA index, see compute_live_ranges()
    * and assign_temps(). A register is the def of its decl_reg.
    */
   struct {
      unsigned start, end;   /* first and last position it is live at */
      unsigned temp;         /* INVALID_TEMP until it is given one */
      bool is_reg;
      bool needs_temp;

      /* A value takes num_chans channels of its temp, from chan on. A
       * texture lookup writes the channels of the texel it reads, so its
       * result, and a register it writes, start at channel 0 (chan0).
       */
      uint8_t chan, num_chans;
      bool chan0;

      /* Read straight from an input or constant register, src, with no
       * temp of its own, see is_direct_load().
       */
      bool direct;
      struct svga_vgpu9_src src;
   } *value;
   unsigned num_values;

   unsigned *by_start;       /* registers, in order of start */
   unsigned *by_end;         /* all values that need temps, by end */
   unsigned value_count_regs, value_count_temps;
   unsigned next_start, next_end;

   /* The channels of each temp that hold a live value. */
   uint8_t chans_in_use[SVGA3D_TEMPREG_MAX];
   unsigned ip;              /* position of the instruction emitted */
   bool has_loops;

   /* How many ifs and loops the instruction emitted is in. */
   unsigned branch_depth;

   /* The sampler type of each texture unit the shader samples. */
   uint8_t sampler_type[PIPE_MAX_SAMPLERS];

   /* The temps the expansion of the instruction emitted has taken, see
    * get_internal_temp(). Their channels are in chans_in_use too.
    */
   uint32_t internal_temps;

   /* The constants: c[0] up are the shader's uniforms and then the
    * extra constants the driver adds (svga_get_extra_const_offsets()),
    * and the immediates are DEFs after those. Every load_const gets one
    * c[] slot, imm_slot[], and a swizzle picking its components there.
    */
   unsigned imm_start;
   unsigned max_consts;
   unsigned common_imm;      /* c[] with 0, 1, 0.5 and -1 */
   float (*immediates)[4];
   unsigned *imm_used;       /* channels of the slot that are taken */
   unsigned num_immediates, max_immediates;
   unsigned *imm_slot;
   uint8_t (*imm_swizzle)[4];

   struct {
      struct svga_vgpu9_src depth_fog_in;  /* the VS's depth_fog_out */
      bool depth_fog_declared;

      /* The depth is written to a temp and copied to oDepth at the end. */
      SVGA3dShaderDestToken depth_temp;

      /* gl_FragCoord and gl_FrontFacing, made in temps at the start,
       * see emit_fs_preamble().
       */
      SVGA3dShaderDestToken fragcoord_temp;
      SVGA3dShaderDestToken face_temp;
   } fs;
};


#define INVALID_TEMP ~0u


static bool
dst_is_set(SVGA3dShaderDestToken dst)
{
   return dst.value != 0;
}


/**
 * Take a temp for good. VGPU9 has SVGA3D_TEMPREG_MAX of them.
 */
static SVGA3dShaderDestToken
get_temp(struct svga_ntv_emitter *emit)
{
   if (emit->num_temps >= SVGA3D_TEMPREG_MAX) {
      if (!emit->failed)
         debug_printf("svga_nir_to_vgpu9: out of temps for the inputs "
                      "and outputs\n");
      emit->failed = true;
      return svga_vgpu9_dst(SVGA3DREG_TEMP, SVGA3D_TEMPREG_MAX - 1);
   }

   return svga_vgpu9_dst(SVGA3DREG_TEMP, emit->num_temps++);
}


/**
 * The SM3.0 usage and index of a vertex shader output or fragment
 * shader input, as translate_vs_ps_semantic() has it on the TGSI path:
 * generic varyings and texcoords become texcoords, through the generic
 * remap table that the two shaders share, the texcoords after the
 * generics (see SVGA_TEXCOORD_GENERIC_BASE). Returns false for a varying
 * VGPU9 has no register for.
 */
static bool
translate_varying(struct svga_ntv_emitter *emit, gl_varying_slot location,
                  unsigned *usage, unsigned *index)
{
   switch (location) {
   case VARYING_SLOT_POS:
      *usage = SVGA3D_DECLUSAGE_POSITION;
      *index = 0;
      return true;
   case VARYING_SLOT_COL0:
   case VARYING_SLOT_COL1:
      *usage = SVGA3D_DECLUSAGE_COLOR;
      *index = location - VARYING_SLOT_COL0;
      return true;
   case VARYING_SLOT_BFC0:
   case VARYING_SLOT_BFC1:
      /* sharing with COLOR */
      *usage = SVGA3D_DECLUSAGE_COLOR;
      *index = location - VARYING_SLOT_BFC0 + 2;
      return true;
   case VARYING_SLOT_PSIZ:
      *usage = SVGA3D_DECLUSAGE_PSIZE;
      *index = 0;
      return true;
   case VARYING_SLOT_PNTC:
      /* The device's point sprites replace texcoord 0. */
      *usage = SVGA3D_DECLUSAGE_TEXCOORD;
      *index = 0;
      return true;
   default:
      break;
   }

   if (location >= VARYING_SLOT_TEX0 && location <= VARYING_SLOT_TEX7) {
      *usage = SVGA3D_DECLUSAGE_TEXCOORD;
      *index = svga_remap_generic_index(emit->key.generic_remap_table,
                                        svga_texcoord_generic_index(
                                           location - VARYING_SLOT_TEX0));
      return true;
   }

   if (location >= VARYING_SLOT_VAR0 && location < VARYING_SLOT_PATCH0) {
      *usage = SVGA3D_DECLUSAGE_TEXCOORD;
      *index = svga_remap_generic_index(emit->key.generic_remap_table,
                                        location - VARYING_SLOT_VAR0);
      return true;
   }

   return false;
}


/**
 * Vertex shader inputs are declared by index, with the made up
 * semantics the vertex declarations use.
 */
static bool
emit_vs_inputs(struct svga_ntv_emitter *emit)
{
   nir_foreach_shader_in_variable(var, emit->nir) {
      unsigned len = svga_nir_get_var_len(emit->nir, var);

      for (unsigned j = 0; j < len; j++) {
         unsigned i = var->data.driver_location + j;
         unsigned usage, index;

         if (i >= SVGA3D_INPUTREG_MAX)
            return false;

         svga_generate_vdecl_semantics(i, &usage, &index);
         if (!svga_vgpu9_emit_dcl(emit->module,
                                  svga_vgpu9_dst(SVGA3DREG_INPUT, i),
                                  usage, index))
            return false;

         emit->input_map[i] = svga_vgpu9_src(SVGA3DREG_INPUT, i);
         emit->num_input_regs = MAX2(emit->num_input_regs, i + 1);
      }
   }
   return true;
}


static SVGA3dShaderDestToken
get_vs_output_reg(struct svga_ntv_emitter *emit, unsigned usage,
                  unsigned index)
{
   if (emit->num_output_regs >= SVGA3D_OUTPUTREG_MAX) {
      if (!emit->failed)
         debug_printf("svga_nir_to_vgpu9: too many outputs\n");
      emit->failed = true;
      return svga_vgpu9_dst(SVGA3DREG_OUTPUT, 0);
   }

   SVGA3dShaderDestToken reg =
      svga_vgpu9_dst(SVGA3DREG_OUTPUT, emit->num_output_regs++);

   if (!svga_vgpu9_emit_dcl(emit->module, reg, usage, index))
      emit->failed = true;

   return reg;
}


static SVGA3dShaderDestToken
get_vs_depth_fog_output(struct svga_ntv_emitter *emit)
{
   if (!dst_is_set(emit->vs.depth_fog_out))
      emit->vs.depth_fog_out =
         get_vs_output_reg(emit, SVGA3D_DECLUSAGE_TEXCOORD, 0);

   return emit->vs.depth_fog_out;
}


static bool
emit_vs_outputs(struct svga_ntv_emitter *emit)
{
   nir_foreach_shader_out_variable(var, emit->nir) {
      unsigned len = svga_nir_get_var_len(emit->nir, var);

      for (unsigned j = 0; j < len; j++) {
         const gl_varying_slot location = var->data.location + j;
         const unsigned i = var->data.driver_location + j;
         unsigned usage, index;

         assert(i < ARRAY_SIZE(emit->output_map));

         switch (location) {
         case VARYING_SLOT_POS:
            emit->vs.pos_temp = get_temp(emit);
            emit->vs.pos_out =
               get_vs_output_reg(emit, SVGA3D_DECLUSAGE_POSITION, 0);
            get_vs_depth_fog_output(emit);
            emit->output_map[i] = emit->vs.pos_temp;
            break;
         case VARYING_SLOT_PSIZ:
            emit->vs.psiz_temp = get_temp(emit);
            emit->vs.psiz_out =
               get_vs_output_reg(emit, SVGA3D_DECLUSAGE_PSIZE, 0);
            emit->output_map[i] = emit->vs.psiz_temp;
            break;
         case VARYING_SLOT_FOGC:
            emit->output_map[i] =
               svga_vgpu9_dst_writemask(get_vs_depth_fog_output(emit),
                                        SVGA3DWRITEMASK_0);
            break;
         default:
            if (translate_varying(emit, location, &usage, &index)) {
               emit->output_map[i] = get_vs_output_reg(emit, usage, index);
            } else {
               /* No register for it, e.g. the clip vertex: the writes go
                * to a temp no one reads.
                */
               emit->output_map[i] = get_temp(emit);
            }
            break;
         }
      }
   }

   return !emit->failed;
}


static bool
declare_fs_depth_fog(struct svga_ntv_emitter *emit)
{
   SVGA3dShaderDestToken reg;

   if (emit->fs.depth_fog_declared)
      return true;

   if (emit->num_input_regs >= SVGA3D_INPUTREG_MAX)
      return false;

   reg = svga_vgpu9_dst(SVGA3DREG_INPUT, emit->num_input_regs++);
   if (!svga_vgpu9_emit_dcl(emit->module, reg, SVGA3D_DECLUSAGE_TEXCOORD, 0))
      return false;

   emit->fs.depth_fog_in = svga_vgpu9_src_from_dst(reg);
   emit->fs.depth_fog_declared = true;
   return true;
}


/**
 * The fragment position is put together in a temp: vPos has the window
 * x and y only, so z and w come from the texcoord the vertex shader
 * copies them to.
 */
static bool
declare_fs_fragcoord(struct svga_ntv_emitter *emit)
{
   SVGA3dShaderDestToken reg;

   if (dst_is_set(emit->fs.fragcoord_temp))
      return true;

   reg = svga_vgpu9_dst_writemask(
            svga_vgpu9_dst(SVGA3DREG_MISCTYPE, SVGA3DMISCREG_POSITION),
            SVGA3DWRITEMASK_0 | SVGA3DWRITEMASK_1);
   if (!svga_vgpu9_emit_dcl(emit->module, reg, 0, 0) ||
       !declare_fs_depth_fog(emit))
      return false;

   emit->fs.fragcoord_temp = get_temp(emit);
   return true;
}


static bool
declare_fs_face(struct svga_ntv_emitter *emit)
{
   if (dst_is_set(emit->fs.face_temp))
      return true;

   if (!svga_vgpu9_emit_dcl(emit->module,
                            svga_vgpu9_dst(SVGA3DREG_MISCTYPE,
                                           SVGA3DMISCREG_FACE), 0, 0))
      return false;

   emit->fs.face_temp = get_temp(emit);
   return true;
}


static bool
emit_fs_inputs(struct svga_ntv_emitter *emit)
{

   if (BITSET_TEST(emit->nir->info.system_values_read,
                   SYSTEM_VALUE_FRAG_COORD) &&
       !declare_fs_fragcoord(emit))
      return false;

   if (BITSET_TEST(emit->nir->info.system_values_read,
                   SYSTEM_VALUE_FRONT_FACE) &&
       !declare_fs_face(emit))
      return false;

   nir_foreach_shader_in_variable(var, emit->nir) {
      unsigned len = svga_nir_get_var_len(emit->nir, var);

      for (unsigned j = 0; j < len; j++) {
         const gl_varying_slot location = var->data.location + j;
         const unsigned i = var->data.driver_location + j;
         SVGA3dShaderDestToken reg;
         unsigned usage, index;

         assert(i < ARRAY_SIZE(emit->input_map));

         switch (location) {
         case VARYING_SLOT_POS:
            if (!declare_fs_fragcoord(emit))
               return false;
            emit->input_map[i] =
               svga_vgpu9_src_from_dst(emit->fs.fragcoord_temp);
            continue;
         case VARYING_SLOT_FACE:
            if (!declare_fs_face(emit))
               return false;
            emit->input_map[i] =
               svga_vgpu9_src_scalar(
                  svga_vgpu9_src_from_dst(emit->fs.face_temp), 0);
            continue;
         case VARYING_SLOT_FOGC:
            if (!declare_fs_depth_fog(emit))
               return false;
            emit->input_map[i] =
               svga_vgpu9_src_scalar(emit->fs.depth_fog_in, 0);
            continue;
         default:
            break;
         }

         if (!translate_varying(emit, location, &usage, &index))
            return false;

         if (emit->num_input_regs >= SVGA3D_INPUTREG_MAX)
            return false;

         reg = svga_vgpu9_dst(SVGA3DREG_INPUT, emit->num_input_regs++);
         if (!svga_vgpu9_emit_dcl(emit->module, reg, usage, index))
            return false;

         emit->input_map[i] = svga_vgpu9_src_from_dst(reg);
      }
   }
   return true;
}


/**
 * Fragment shader outputs are not declared: color n is oC[n], and the
 * depth goes through a temp to oDepth.
 */
static bool
emit_fs_outputs(struct svga_ntv_emitter *emit)
{
   nir_foreach_shader_out_variable(var, emit->nir) {
      unsigned len = svga_nir_get_var_len(emit->nir, var);

      for (unsigned j = 0; j < len; j++) {
         const unsigned location = var->data.location + j;
         const unsigned i = var->data.driver_location + j;

         assert(i < ARRAY_SIZE(emit->output_map));

         if (location == FRAG_RESULT_COLOR) {
            emit->output_map[i] = svga_vgpu9_dst(SVGA3DREG_COLOROUT, 0);
         } else if (location >= FRAG_RESULT_DATA0) {
            emit->output_map[i] =
               svga_vgpu9_dst(SVGA3DREG_COLOROUT,
                              location - FRAG_RESULT_DATA0);
         } else if (location == FRAG_RESULT_DEPTH) {
            emit->fs.depth_temp = get_temp(emit);
            emit->output_map[i] = emit->fs.depth_temp;
         } else {
            /* No register for it: the writes go to a temp. */
            emit->output_map[i] = get_temp(emit);
         }
      }
   }

   return !emit->failed;
}


static bool
emit_inputs_outputs(struct svga_ntv_emitter *emit)
{
   if (emit->unit == MESA_SHADER_VERTEX)
      return emit_vs_inputs(emit) && emit_vs_outputs(emit);
   else
      return emit_fs_inputs(emit) && emit_fs_outputs(emit);
}


static bool
emit_mov(struct svga_ntv_emitter *emit, SVGA3dShaderDestToken dst,
         struct svga_vgpu9_src src)
{
   return svga_vgpu9_emit_op(emit->module, svga_vgpu9_inst(SVGA3DOP_MOV),
                             &dst, 1, &src);
}


/**
 * Copy the position, its depth, and the point size from their temps to
 * the output registers.
 */
static bool
emit_vs_postamble(struct svga_ntv_emitter *emit)
{
   if (dst_is_set(emit->vs.psiz_temp)) {
      if (!emit_mov(emit, emit->vs.psiz_out,
                    svga_vgpu9_src_scalar(
                       svga_vgpu9_src_from_dst(emit->vs.psiz_temp), 0)))
         return false;
   }

   if (dst_is_set(emit->vs.pos_temp)) {
      struct svga_vgpu9_src pos = svga_vgpu9_src_from_dst(emit->vs.pos_temp);

      if (!emit_mov(emit, emit->vs.pos_out, pos) ||
          !emit_mov(emit,
                    svga_vgpu9_dst_writemask(emit->vs.depth_fog_out,
                                             SVGA3DWRITEMASK_2 |
                                             SVGA3DWRITEMASK_3),
                    pos))
         return false;
   }
   return true;
}


static bool
emit_fs_postamble(struct svga_ntv_emitter *emit)
{
   if (dst_is_set(emit->fs.depth_temp)) {
      if (!emit_mov(emit, svga_vgpu9_dst(SVGA3DREG_DEPTHOUT, 0),
                    svga_vgpu9_src_scalar(
                       svga_vgpu9_src_from_dst(emit->fs.depth_temp), 0)))
         return false;
   }
   return true;
}


/**
 * Live ranges.
 *
 * VGPU9 has SVGA3D_TEMPREG_MAX temps, far fewer than a NIR shader has
 * values, so temps are reused. Every instruction gets a position, in
 * the order the shader is emitted, and every value that needs a temp
 * (SSA defs, and registers, whose decl_reg is their def) the range of
 * positions it is live over.
 *
 * As in nir_to_tgsi's ntt_live_regs(), the liveness is worked out per
 * block first: what each block reads before writing it (use), what it
 * writes in full (def), and from that, iterated over the CFG to a fixed
 * point, what is live into (live_in) and out of (live_out) each block.
 * A value then is live from the earliest to the latest of its accesses
 * and the starts of the blocks it is live into and the ends of those it
 * is live out of. That takes care of loops: a value read in the next
 * iteration is live out of the end of the loop, through the back edge,
 * while one that is only written in a loop and read after it is not
 * live in the loop before its write.
 */
struct live_block {
   unsigned start_ip, end_ip;
   BITSET_WORD *use, *def, *live_in, *live_out;
};

struct live_state {
   struct svga_ntv_emitter *emit;
   unsigned ip;
   unsigned num_loops;

   nir_block *block;           /* the block being walked */

   /* The components of each register written in the block so far. */
   uint8_t *written;

   struct live_block *blocks;  /* by block index */
   nir_block **block_list;     /* by block index */
   unsigned num_blocks;
   unsigned words;             /* BITSET_WORDS() of the values */
};


static bool
value_folds(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);

   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);

   if (alu->op == nir_op_fneg || alu->op == nir_op_fabs)
      return nir_legacy_float_mod_folds(alu);
   if (alu->op == nir_op_fsat)
      return nir_legacy_fsat_folds(alu);
   return false;
}


static void
extend_range(struct svga_ntv_emitter *emit, unsigned index, unsigned ip)
{
   assert(index < emit->num_values);

   emit->value[index].start = MIN2(emit->value[index].start, ip);
   emit->value[index].end = MAX2(emit->value[index].end, ip);
}


/**
 * An access to a value at the current position: a read, unless def,
 * and then a write that kills the value from there unless partial.
 */
static void
mark_value(struct live_state *state, unsigned index, bool def, bool kills)
{
   struct live_block *blk = &state->blocks[state->block->index];

   extend_range(state->emit, index, state->ip);

   if (def) {
      if (kills)
         BITSET_SET(blk->def, index);
   } else if (!BITSET_TEST(blk->def, index)) {
      BITSET_SET(blk->use, index);
   }
}


/** The value def reads, at the current position. */
static void
mark_use(struct live_state *state, nir_def *def)
{
   struct svga_ntv_emitter *emit = state->emit;
   nir_instr *instr = nir_def_instr(def);

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      if (intr->intrinsic == nir_intrinsic_load_reg ||
          intr->intrinsic == nir_intrinsic_load_reg_indirect) {
         mark_value(state, intr->src[0].ssa->index, false, false);
         if (intr->intrinsic == nir_intrinsic_load_reg_indirect)
            mark_use(state, intr->src[1].ssa);
         return;
      }
   }

   /* An abs or negate that folds is read where its source is. */
   if (value_folds(def) && nir_def_as_alu(def)->op != nir_op_fsat) {
      mark_use(state, nir_def_as_alu(def)->src[0].src.ssa);
      return;
   }

   if (emit->value[def->index].needs_temp)
      mark_value(state, def->index, false, false);
}


static bool
mark_src_use(nir_src *src, void *data)
{
   mark_use(data, src->ssa);
   return true;
}


/**
 * An input load, or a constant load at a constant offset, whose value
 * no register takes is read from the input or constant register at each
 * use, and needs no temp.
 */
static bool
is_direct_load(nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_input:
      if (!nir_src_is_const(intr->src[0]))
         return false;
      break;
   case nir_intrinsic_load_interpolated_input:
      if (!nir_src_is_const(intr->src[1]))
         return false;
      break;
   case nir_intrinsic_load_ubo_vec4:
      if (!nir_src_is_const(intr->src[1]))
         return false;
      break;
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_front_face:
      /* Read from the temps emit_fs_preamble() fills. */
      break;
   default:
      return false;
   }

   return nir_legacy_chase_dest(&intr->def).is_ssa;
}


/**
 * Note where an instruction's result goes: a register, or the value of
 * the def it chases to (for a folded fsat, the fsat's).
 */
static void
mark_def(struct live_state *state, nir_instr *instr)
{
   struct svga_ntv_emitter *emit = state->emit;
   nir_def *def;

   switch (instr->type) {
   case nir_instr_type_alu:
      def = &nir_instr_as_alu(instr)->def;
      if (value_folds(def))
         return;
      break;
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      if (!nir_intrinsic_infos[intr->intrinsic].has_dest ||
          intr->intrinsic == nir_intrinsic_decl_reg ||
          intr->intrinsic == nir_intrinsic_load_reg ||
          intr->intrinsic == nir_intrinsic_load_reg_indirect ||
          intr->intrinsic == nir_intrinsic_load_barycentric_pixel ||
          intr->intrinsic == nir_intrinsic_load_barycentric_centroid ||
          intr->intrinsic == nir_intrinsic_load_barycentric_sample)
         return;
      if (is_direct_load(intr)) {
         emit->value[intr->def.index].direct = true;
         return;
      }
      def = &intr->def;
      break;
   }
   case nir_instr_type_tex:
      def = &nir_instr_as_tex(instr)->def;
      break;
   default:
      return;
   }

   nir_legacy_dest dest;

   if (instr->type == nir_instr_type_alu)
      dest = nir_legacy_chase_alu_dest(def).dest;
   else
      dest = nir_legacy_chase_dest(def);

   if (dest.is_ssa) {
      emit->value[dest.ssa->index].needs_temp = true;
      emit->value[dest.ssa->index].num_chans = dest.ssa->num_components;
      emit->value[dest.ssa->index].chan0 = instr->type == nir_instr_type_tex;
      mark_value(state, dest.ssa->index, true, true);
   } else {
      /* What the register held is dead once all of it is written, in
       * one write or, as nir_lower_vec_to_regs() leaves a vector, one
       * component at a time. A register that never is would be live
       * from the start of the shader.
       */
      nir_intrinsic_instr *decl = nir_reg_get_decl(dest.reg.handle);
      const unsigned index = dest.reg.handle->index;
      unsigned write_mask = instr->type == nir_instr_type_alu ?
         nir_legacy_chase_alu_dest(def).write_mask :
         BITFIELD_MASK(def->num_components);
      bool kills = false;

      if (instr->type == nir_instr_type_tex)
         emit->value[index].chan0 = true;

      if (dest.reg.indirect) {
         mark_use(state, dest.reg.indirect);
      } else {
         state->written[index] |= write_mask;
         kills = state->written[index] ==
                 BITFIELD_MASK(nir_intrinsic_num_components(decl));
      }
      mark_value(state, index, true, kills);
   }
}


static void live_cf_list(struct live_state *state, struct exec_list *list);


/**
 * A store_reg writes the register where the instruction making its value
 * does, see mark_def(), and its sources are not reads: the register it
 * names, in particular, is not.
 */
static bool
is_store_reg(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;

   return op == nir_intrinsic_store_reg ||
          op == nir_intrinsic_store_reg_indirect;
}


static void
live_block(struct live_state *state, nir_block *block)
{
   struct live_block *blk = &state->blocks[block->index];

   state->block = block;
   state->block_list[block->index] = block;
   blk->start_ip = state->ip + 1;
   memset(state->written, 0, state->emit->num_values);

   nir_foreach_instr(instr, block) {
      instr->index = ++state->ip;

      /* The reads come before the write, as r = r + 1 reads r. An
       * abs, negate or saturate that folds is read and written where its
       * neighbour is instead.
       */
      if (!(instr->type == nir_instr_type_alu &&
            value_folds(&nir_instr_as_alu(instr)->def)) &&
          !is_store_reg(instr))
         nir_foreach_src(instr, mark_src_use, state);

      mark_def(state, instr);
   }

   blk->end_ip = MAX2(blk->start_ip, state->ip);
}


static void
live_cf_list(struct live_state *state, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         live_block(state, nir_cf_node_as_block(node));
         break;
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);

         /* The condition is read at the end of the block before. */
         ++state->ip;
         state->blocks[state->block->index].end_ip = state->ip;
         mark_use(state, nif->condition.ssa);
         live_cf_list(state, &nif->then_list);
         ++state->ip;   /* ELSE */
         live_cf_list(state, &nif->else_list);
         ++state->ip;   /* ENDIF */
         break;
      }
      case nir_cf_node_loop:
         ++state->ip;   /* LOOP */
         live_cf_list(state, &nir_cf_node_as_loop(node)->body);
         ++state->ip;   /* ENDLOOP */
         state->num_loops++;
         break;
      default:
         UNREACHABLE("unexpected cf node");
      }
   }
}


/**
 * Work out live_in and live_out of every block, backwards to a fixed
 * point:
 *
 *    live_out(B) = the union of live_in(S) over the successors S of B
 *    live_in(B) = use(B) | (live_out(B) & ~def(B))
 */
static void
propagate_liveness(struct live_state *state)
{
   bool progress;

   do {
      progress = false;

      for (int b = state->num_blocks - 1; b >= 0; b--) {
         nir_block *block = state->block_list[b];
         struct live_block *blk = &state->blocks[b];

         if (!block)
            continue;

         for (unsigned s = 0; s < ARRAY_SIZE(block->successors); s++) {
            nir_block *succ = block->successors[s];

            if (!succ || succ->index >= state->num_blocks)
               continue;
            for (unsigned w = 0; w < state->words; w++)
               blk->live_out[w] |= state->blocks[succ->index].live_in[w];
         }

         for (unsigned w = 0; w < state->words; w++) {
            BITSET_WORD in = blk->use[w] | (blk->live_out[w] & ~blk->def[w]);

            if (in != blk->live_in[w]) {
               blk->live_in[w] = in;
               progress = true;
            }
         }
      }
   } while (progress);
}


static int
compare_start(const void *a, const void *b, void *data)
{
   const struct svga_ntv_emitter *emit = data;
   unsigned ia = *(const unsigned *)a, ib = *(const unsigned *)b;

   return (int)emit->value[ia].start - (int)emit->value[ib].start;
}


static int
compare_end(const void *a, const void *b, void *data)
{
   const struct svga_ntv_emitter *emit = data;
   unsigned ia = *(const unsigned *)a, ib = *(const unsigned *)b;

   return (int)emit->value[ia].end - (int)emit->value[ib].end;
}


static bool
compute_live_ranges(struct svga_ntv_emitter *emit)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(emit->nir);
   struct live_state state = { .emit = emit };

   nir_metadata_require(impl, nir_metadata_block_index);

   emit->num_values = impl->ssa_alloc;
   emit->value = CALLOC(emit->num_values, sizeof(*emit->value));
   emit->by_start = CALLOC(emit->num_values, sizeof(unsigned));
   emit->by_end = CALLOC(emit->num_values, sizeof(unsigned));
   if (!emit->value || !emit->by_start || !emit->by_end)
      return false;

   for (unsigned i = 0; i < emit->num_values; i++) {
      emit->value[i].start = ~0u;
      emit->value[i].temp = INVALID_TEMP;
   }

   /* The end block, which nir_index_blocks() numbers num_blocks, has no
    * instructions and is left out.
    */
   state.num_blocks = impl->num_blocks;
   state.words = BITSET_WORDS(emit->num_values);
   state.blocks = rzalloc_array(NULL, struct live_block, state.num_blocks);
   state.block_list = rzalloc_array(state.blocks, nir_block *,
                                    state.num_blocks);
   state.written = rzalloc_array(state.blocks, uint8_t, emit->num_values);
   if (!state.blocks || !state.block_list || !state.written)
      return false;

   for (unsigned b = 0; b < state.num_blocks; b++) {
      struct live_block *blk = &state.blocks[b];

      blk->use = rzalloc_array(state.blocks, BITSET_WORD, state.words);
      blk->def = rzalloc_array(state.blocks, BITSET_WORD, state.words);
      blk->live_in = rzalloc_array(state.blocks, BITSET_WORD, state.words);
      blk->live_out = rzalloc_array(state.blocks, BITSET_WORD, state.words);
      if (!blk->use || !blk->def || !blk->live_in || !blk->live_out) {
         ralloc_free(state.blocks);
         return false;
      }
   }

   nir_foreach_reg_decl(decl, impl) {
      unsigned i = decl->def.index;

      emit->value[i].is_reg = true;
      emit->value[i].needs_temp = true;
      emit->value[i].num_chans = nir_intrinsic_num_components(decl);

      /* VGPU9 cannot index temps, so arrays should not be left. */
      if (nir_intrinsic_num_array_elems(decl) > 0) {
         debug_printf("svga_nir_to_vgpu9: temp array\n");
         return false;
      }
   }

   live_cf_list(&state, &impl->body);
   emit->has_loops = state.num_loops > 0;

   propagate_liveness(&state);

   /* A value is live from the start of the blocks it is live into to
    * the end of those it is live out of.
    */
   for (unsigned b = 0; b < state.num_blocks; b++) {
      const struct live_block *blk = &state.blocks[b];
      unsigned i;

      if (!state.block_list[b])
         continue;

      BITSET_FOREACH_SET(i, blk->live_in, emit->num_values)
         extend_range(emit, i, blk->start_ip);
      BITSET_FOREACH_SET(i, blk->live_out, emit->num_values)
         extend_range(emit, i, blk->end_ip);
   }
   ralloc_free(state.blocks);

   unsigned num_regs = 0, num_temps = 0;

   for (unsigned i = 0; i < emit->num_values; i++) {
      if (!emit->value[i].needs_temp || emit->value[i].start == ~0u)
         continue;
      if (emit->value[i].is_reg)
         emit->by_start[num_regs++] = i;
      emit->by_end[num_temps++] = i;
   }

   util_qsort_r(emit->by_start, num_regs, sizeof(unsigned), compare_start,
                emit);
   util_qsort_r(emit->by_end, num_temps, sizeof(unsigned), compare_end,
                emit);

   emit->next_start = 0;
   emit->next_end = 0;
   emit->value_count_regs = num_regs;
   emit->value_count_temps = num_temps;

   return true;
}


static void
free_live_ranges(struct svga_ntv_emitter *emit)
{
   FREE(emit->value);
   FREE(emit->by_start);
   FREE(emit->by_end);
}


/** The channels of its temp a value takes. */
static unsigned
value_chans(const struct svga_ntv_emitter *emit, unsigned index)
{
   return BITFIELD_MASK(emit->value[index].num_chans) <<
          emit->value[index].chan;
}


/**
 * Give a value a free run of the channels it needs in a temp, so that
 * values smaller than a vec4 share temps: VGPU9 has few of them. A temp
 * that holds other values already is taken before a free one, which is
 * left for a vec4 or an internal temp.
 */
static void
assign_temp(struct svga_ntv_emitter *emit, unsigned index)
{
   const unsigned n = emit->value[index].num_chans;
   const unsigned last_chan = emit->value[index].chan0 ? 0 : 4 - n;

   assert(emit->value[index].temp == INVALID_TEMP);
   assert(n >= 1 && n <= 4);

   /* First the temps that hold values, then the free ones. */
   for (unsigned pass = 0; pass < 2; pass++) {
      for (unsigned t = 0; t < SVGA3D_TEMPREG_MAX; t++) {
         if (!emit->chans_in_use[t] != (pass == 1))
            continue;

         for (unsigned c = 0; c <= last_chan; c++) {
            const uint8_t mask = BITFIELD_MASK(n) << c;

            if (emit->chans_in_use[t] & mask)
               continue;

            emit->chans_in_use[t] |= mask;
            emit->value[index].temp = t;
            emit->value[index].chan = c;
            return;
         }
      }
   }

   if (!emit->failed)
      debug_printf("svga_nir_to_vgpu9: out of temps\n");
   emit->failed = true;
   emit->value[index].temp = 0;
   emit->value[index].chan = 0;
}


/**
 * Move to the next position: registers whose range starts there get a
 * temp.
 */
static void
begin_ip(struct svga_ntv_emitter *emit, unsigned ip)
{
   emit->ip = ip;

   while (emit->next_start < emit->value_count_regs) {
      unsigned i = emit->by_start[emit->next_start];

      if (emit->value[i].start > ip)
         break;
      assign_temp(emit, i);
      emit->next_start++;
   }
}


/**
 * A temp for the expansion of one instruction, as get_temp() on the TGSI
 * path, but one that holds no live value at the position, so that these
 * share the temps with the values, as nir_to_tgsi's temps do. It is free
 * again after the instruction, see release_internal_temps().
 */
static SVGA3dShaderDestToken
get_internal_temp(struct svga_ntv_emitter *emit)
{
   for (unsigned t = 0; t < SVGA3D_TEMPREG_MAX; t++) {
      if (emit->chans_in_use[t])
         continue;

      emit->chans_in_use[t] = 0xf;
      emit->internal_temps |= 1u << t;
      return svga_vgpu9_dst(SVGA3DREG_TEMP, t);
   }

   if (!emit->failed)
      debug_printf("svga_nir_to_vgpu9: out of temps\n");
   emit->failed = true;
   return svga_vgpu9_dst(SVGA3DREG_TEMP, 0);
}


/**
 * Give back the internal temps taken since there were those in keep, as
 * reset_temp_regs() on the TGSI path does with all of them.
 */
static void
release_internal_temps(struct svga_ntv_emitter *emit, uint32_t keep)
{
   assert((emit->internal_temps & keep) == keep);
   u_foreach_bit(t, emit->internal_temps & ~keep)
      emit->chans_in_use[t] = 0;
   emit->internal_temps = keep;
}


/**
 * Done with a position: the internal temps, and the temps of values that
 * end there, are free.
 */
static void
end_ip(struct svga_ntv_emitter *emit, unsigned ip)
{
   release_internal_temps(emit, 0);

   while (emit->next_end < emit->value_count_temps) {
      unsigned i = emit->by_end[emit->next_end];

      if (emit->value[i].end > ip)
         break;
      if (emit->value[i].temp != INVALID_TEMP)
         emit->chans_in_use[emit->value[i].temp] &= ~value_chans(emit, i);
      emit->next_end++;
   }
}


/**
 * Place values[0..n) in an immediate slot: reuse the channels that
 * already hold a value, and append the others while there is room.
 * Fills in the channel of each value in swz, and returns false if they
 * don't fit.
 */
static bool
place_in_slot(struct svga_ntv_emitter *emit, unsigned slot,
              const float *values, unsigned n, uint8_t swz[4])
{
   float vals[4];
   unsigned used = emit->imm_used[slot];

   memcpy(vals, emit->immediates[slot], sizeof(vals));

   for (unsigned c = 0; c < n; c++) {
      unsigned k;

      for (k = 0; k < used; k++) {
         if (vals[k] == values[c])
            break;
      }
      if (k == used) {
         if (used == 4)
            return false;
         vals[used++] = values[c];
      }
      swz[c] = k;
   }

   memcpy(emit->immediates[slot], vals, sizeof(vals));
   emit->imm_used[slot] = used;
   return true;
}


/**
 * Place a load_const's components in one c[] slot, sharing a slot with
 * other constants where it can.
 */
static bool
add_immediate(struct svga_ntv_emitter *emit, nir_load_const_instr *load)
{
   const unsigned n = load->def.num_components;
   uint8_t *swz = emit->imm_swizzle[load->def.index];
   float values[4];

   assert(load->def.bit_size == 32 && n <= 4);

   for (unsigned c = 0; c < n; c++)
      values[c] = load->value[c].f32;

   for (unsigned slot = 0; slot < emit->num_immediates; slot++) {
      if (place_in_slot(emit, slot, values, n, swz)) {
         emit->imm_slot[load->def.index] = slot;
         return true;
      }
   }

   if (emit->num_immediates == emit->max_immediates) {
      unsigned max = MAX2(16, emit->max_immediates * 2);

      emit->immediates = REALLOC(emit->immediates,
                                 emit->max_immediates *
                                 sizeof(*emit->immediates),
                                 max * sizeof(*emit->immediates));
      emit->imm_used = REALLOC(emit->imm_used,
                               emit->max_immediates *
                               sizeof(*emit->imm_used),
                               max * sizeof(*emit->imm_used));
      if (!emit->immediates || !emit->imm_used)
         return false;
      emit->max_immediates = max;
   }

   const unsigned slot = emit->num_immediates++;

   memset(emit->immediates[slot], 0, sizeof(emit->immediates[slot]));
   emit->imm_used[slot] = 0;
   emit->imm_slot[load->def.index] = slot;

   return place_in_slot(emit, slot, values, n, swz);
}


/**
 * Collect every constant of the shader, then DEF them: VGPU9 has the
 * immediates declared before the instructions.
 */
static bool
emit_immediates(struct svga_ntv_emitter *emit)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(emit->nir);

   emit->imm_slot = CALLOC(impl->ssa_alloc, sizeof(*emit->imm_slot));
   emit->imm_swizzle = CALLOC(impl->ssa_alloc, sizeof(*emit->imm_swizzle));
   if (!emit->imm_slot || !emit->imm_swizzle)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const &&
             !add_immediate(emit, nir_instr_as_load_const(instr)))
            return false;
      }
   }

   /* For undefs, and the 0 and 1 the expansions need. */
   static const float common[4] = { 0.0f, 1.0f, 0.5f, -1.0f };

   emit->common_imm = emit->imm_start + emit->num_immediates;
   if (!svga_vgpu9_emit_def(emit->module, emit->common_imm, common))
      return false;

   for (unsigned i = 0; i < emit->num_immediates; i++) {
      if (!svga_vgpu9_emit_def(emit->module, emit->imm_start + i,
                               emit->immediates[i]))
         return false;
   }

   /* LOOP counts with i0: 255 iterations, from 0, in steps of 1, as the
    * TGSI path's create_loop_const(). NIR loops end with a break.
    */
   if (emit->has_loops) {
      static const int loop_const[4] = { 255, 0, 1, 0 };

      if (!svga_vgpu9_emit_defi(emit->module, 0, loop_const))
         return false;
   }

   if (emit->common_imm + 1 > emit->max_consts) {
      debug_printf("svga_nir_to_vgpu9: too many constants (%u)\n",
                   emit->common_imm + 1);
      return false;
   }

   return true;
}


static void
free_immediates(struct svga_ntv_emitter *emit)
{
   FREE(emit->immediates);
   FREE(emit->imm_used);
   FREE(emit->imm_slot);
   FREE(emit->imm_swizzle);
}


/** One of 0, 1, 0.5 and -1, replicated. */
static struct svga_vgpu9_src
get_common_imm(struct svga_ntv_emitter *emit, float value)
{
   unsigned c;

   if (value == 0.0f)
      c = 0;
   else if (value == 1.0f)
      c = 1;
   else if (value == 0.5f)
      c = 2;
   else {
      assert(value == -1.0f);
      c = 3;
   }

   return svga_vgpu9_src_scalar(svga_vgpu9_src(SVGA3DREG_CONST,
                                               emit->common_imm), c);
}


/**
 * A value's temp, read with component i of the value in channel i, from
 * the channel the value starts at.
 */
static struct svga_vgpu9_src
get_value_src(struct svga_ntv_emitter *emit, unsigned index)
{
   const unsigned c = emit->value[index].chan;
   const unsigned last = emit->value[index].num_chans - 1;

   assert(emit->value[index].temp != INVALID_TEMP);
   return svga_vgpu9_src_swizzle(svga_vgpu9_src(SVGA3DREG_TEMP,
                                                emit->value[index].temp),
                                 c, c + MIN2(1, last), c + MIN2(2, last),
                                 c + MIN2(3, last));
}


/**
 * Move what a source reads for component i to channel chan + i, for an
 * instruction whose destination starts at chan, see get_dst().
 */
static struct svga_vgpu9_src
shift_src(struct svga_vgpu9_src src, unsigned chan)
{
   unsigned swz[4];

   for (unsigned c = 0; c < 4; c++)
      swz[c] = c < chan ? 0 : c - chan;

   return svga_vgpu9_src_swizzle(src, swz[0], swz[1], swz[2], swz[3]);
}


/**
 * The operand holding a value. Takes a chased source: ALU sources come
 * from nir_legacy_chase_alu_src(), which also sees through folded abs
 * and negate.
 */
static struct svga_vgpu9_src
get_src(struct svga_ntv_emitter *emit, const nir_legacy_src *src)
{
   if (src->is_ssa) {
      nir_instr *instr = nir_def_instr(src->ssa);
      unsigned index = src->ssa->index;

      if (instr->type == nir_instr_type_load_const) {
         const uint8_t *swz = emit->imm_swizzle[index];
         struct svga_vgpu9_src imm =
            svga_vgpu9_src(SVGA3DREG_CONST,
                           emit->imm_start + emit->imm_slot[index]);
         const unsigned n = src->ssa->num_components;

         return svga_vgpu9_src_swizzle(imm, swz[0], swz[MIN2(1, n - 1)],
                                       swz[MIN2(2, n - 1)],
                                       swz[MIN2(3, n - 1)]);
      }

      if (instr->type == nir_instr_type_undef)
         return get_common_imm(emit, 0.0f);

      if (emit->value[index].direct)
         return emit->value[index].src;

      return get_value_src(emit, index);
   }

   assert(!src->reg.indirect && src->reg.base_offset == 0);
   return get_value_src(emit, src->reg.handle->index);
}


/**
 * The operand an instruction writes: the temp of the value, which an
 * SSA def takes here, or of the register, for the components in
 * comp_mask. They are the channels from *chan on, where the value
 * starts, so a source read for component i has to be moved to channel
 * *chan + i, see shift_src().
 */
static SVGA3dShaderDestToken
get_dst(struct svga_ntv_emitter *emit, const nir_legacy_dest *dest,
        unsigned comp_mask, unsigned *chan)
{
   unsigned index;

   if (dest->is_ssa) {
      index = dest->ssa->index;
      if (emit->value[index].temp == INVALID_TEMP)
         assign_temp(emit, index);
   } else {
      index = dest->reg.handle->index;
      assert(!dest->reg.indirect && dest->reg.base_offset == 0);
   }

   assert(emit->value[index].temp != INVALID_TEMP);
   *chan = emit->value[index].chan;
   return svga_vgpu9_dst_writemask(
             svga_vgpu9_dst(SVGA3DREG_TEMP, emit->value[index].temp),
             (comp_mask << *chan) & SVGA3DWRITEMASK_ALL);
}


/**
 * Emit an instruction, first moving sources to internal temps where it
 * would read more than one constant or one input register, which VGPU9
 * doesn't take, as submit_op2() and submit_op3() do on the TGSI path.
 * dst is NULL for an instruction without a destination.
 */
static bool
emit_op(struct svga_ntv_emitter *emit, SVGA3dShaderInstToken inst,
        const SVGA3dShaderDestToken *dst, unsigned num_srcs,
        const struct svga_vgpu9_src *in_srcs)
{
   struct svga_vgpu9_src srcs[4];
   int const_num = -1, input_num = -1;
   const uint32_t internal_temps = emit->internal_temps;

   assert(num_srcs <= ARRAY_SIZE(srcs));
   memcpy(srcs, in_srcs, num_srcs * sizeof(*srcs));

   for (unsigned i = 0; i < num_srcs; i++) {
      const SVGA3dShaderRegType type =
         SVGA3dShaderGetRegType(srcs[i].base.value);
      int *num;

      if (type == SVGA3DREG_CONST)
         num = &const_num;
      else if (type == SVGA3DREG_INPUT)
         num = &input_num;
      else
         continue;

      if (*num < 0 || (*num == (int)srcs[i].base.num &&
                       !srcs[i].base.relAddr)) {
         *num = srcs[i].base.num;
         continue;
      }

      /* Copy the whole register, then read it as before. Another source
       * that reads the same register reads the same copy.
       */
      struct svga_vgpu9_src copy;
      unsigned j;

      for (j = 0; j < i; j++) {
         if (!in_srcs[j].base.relAddr && !in_srcs[i].base.relAddr &&
             SVGA3dShaderGetRegType(in_srcs[j].base.value) == type &&
             in_srcs[j].base.num == in_srcs[i].base.num &&
             SVGA3dShaderGetRegType(srcs[j].base.value) ==
                SVGA3DREG_TEMP)
            break;
      }

      if (j < i) {
         copy = srcs[j];
      } else {
         SVGA3dShaderDestToken tmp = get_internal_temp(emit);
         struct svga_vgpu9_src whole = srcs[i];

         whole.base.swizzle = SVGA_VGPU9_SWIZZLE_XYZW;
         whole.base.srcMod = SVGA3DSRCMOD_NONE;
         if (!svga_vgpu9_emit_op(emit->module,
                                 svga_vgpu9_inst(SVGA3DOP_MOV), &tmp, 1,
                                 &whole))
            return false;

         copy = svga_vgpu9_src_from_dst(tmp);
      }

      copy.base.swizzle = srcs[i].base.swizzle;
      copy.base.srcMod = srcs[i].base.srcMod;
      srcs[i] = copy;
   }

   /* The copies are dead after this instruction. */
   release_internal_temps(emit, internal_temps);
   return svga_vgpu9_emit_op(emit->module, inst, dst, num_srcs, srcs);
}


static bool
emit_op1(struct svga_ntv_emitter *emit, SVGA3dShaderOpCodeType op,
         SVGA3dShaderDestToken dst, struct svga_vgpu9_src src0)
{
   return emit_op(emit, svga_vgpu9_inst(op), &dst, 1, &src0);
}


static bool
emit_op2(struct svga_ntv_emitter *emit, SVGA3dShaderOpCodeType op,
         SVGA3dShaderDestToken dst, struct svga_vgpu9_src src0,
         struct svga_vgpu9_src src1)
{
   const struct svga_vgpu9_src srcs[2] = { src0, src1 };

   return emit_op(emit, svga_vgpu9_inst(op), &dst, 2, srcs);
}


static bool
emit_op3(struct svga_ntv_emitter *emit, SVGA3dShaderOpCodeType op,
         SVGA3dShaderDestToken dst, struct svga_vgpu9_src src0,
         struct svga_vgpu9_src src1, struct svga_vgpu9_src src2)
{
   const struct svga_vgpu9_src srcs[3] = { src0, src1, src2 };

   return emit_op(emit, svga_vgpu9_inst(op), &dst, 3, srcs);
}


/**
 * Source i of an ALU instruction, with its swizzle, as legacy NIR has it
 * per destination channel, and any folded abs and negate.
 */
static struct svga_vgpu9_src
get_alu_src(struct svga_ntv_emitter *emit, nir_alu_instr *alu, unsigned i)
{
   nir_legacy_alu_src chased = nir_legacy_chase_alu_src(&alu->src[i], true);
   struct svga_vgpu9_src src = get_src(emit, &chased.src);

   src = svga_vgpu9_src_swizzle(src, chased.swizzle[0], chased.swizzle[1],
                                chased.swizzle[2], chased.swizzle[3]);

   if (chased.fabs)
      src = svga_vgpu9_src_abs(src);
   if (chased.fneg)
      src = svga_vgpu9_src_negate(src);

   return src;
}


/**
 * Whether src, read for the channels in mask, reads any of the channels
 * in written of dst's register. Values share temps, so a source in the
 * register an instruction writes may well be in other channels.
 */
static bool
reads_written(struct svga_vgpu9_src src, SVGA3dShaderDestToken dst,
              unsigned mask, unsigned written)
{
   if (SVGA3dShaderGetRegType(src.base.value) !=
          SVGA3dShaderGetRegType(dst.value) ||
       src.base.num != dst.num)
      return false;

   u_foreach_bit(c, mask) {
      if (written & (1u << ((src.base.swizzle >> (c * 2)) & 0x3)))
         return true;
   }
   return false;
}


/**
 * Whether src is in the register dst writes, in any channel. Values share
 * temps, so a source of an instruction can be in other channels of the
 * register it writes, which some instructions do not allow.
 */
static bool
same_register(struct svga_vgpu9_src src, SVGA3dShaderDestToken dst)
{
   return SVGA3dShaderGetRegType(src.base.value) ==
             SVGA3dShaderGetRegType(dst.value) &&
          src.base.num == dst.num;
}


/**
 * dst = (src0 <comp> src1) ? pass : fail, with the predicate register, as
 * emit_conditional() does on the TGSI path:
 *
 *    SETP_<comp> p0, src0, src1
 *    MOV dst, fail
 *    (p0) MOV dst, pass
 */
static bool
emit_conditional(struct svga_ntv_emitter *emit,
                 SVGA3dShaderOpCodeCompFnType comp,
                 SVGA3dShaderDestToken dst,
                 struct svga_vgpu9_src src0, struct svga_vgpu9_src src1,
                 struct svga_vgpu9_src pass, struct svga_vgpu9_src fail)
{
   const SVGA3dShaderDestToken pred =
      svga_vgpu9_dst_writemask(svga_vgpu9_dst(SVGA3DREG_PREDICATE, 0),
                               dst.mask);
   const struct svga_vgpu9_src setp_srcs[2] = { src0, src1 };
   SVGA3dShaderInstToken mov = svga_vgpu9_inst(SVGA3DOP_MOV);

   /* The first move would overwrite what the second reads. */
   if (reads_written(pass, dst, dst.mask, dst.mask)) {
      SVGA3dShaderDestToken tmp = get_internal_temp(emit);

      if (!emit_op1(emit, SVGA3DOP_MOV, tmp, pass))
         return false;
      pass = svga_vgpu9_src_from_dst(tmp);
   }

   if (!emit_op(emit, svga_vgpu9_inst_comp(SVGA3DOP_SETP, comp), &pred, 2,
                setp_srcs) ||
       !emit_op1(emit, SVGA3DOP_MOV, dst, fail))
      return false;

   /* The predicate comes before the sources of the instruction. */
   const struct svga_vgpu9_src pred_srcs[2] = {
      svga_vgpu9_src(SVGA3DREG_PREDICATE, 0), pass
   };

   mov.predicated = 1;
   return emit_op(emit, mov, &dst, 2, pred_srcs);
}


/**
 * dst = (src0 < 0) ? lt : ge, as emit_cmp() does on the TGSI path: one
 * CMP in the fragment shader, a predicated move in the vertex shader,
 * which has no CMP.
 */
static bool
emit_cmp(struct svga_ntv_emitter *emit, SVGA3dShaderDestToken dst,
         struct svga_vgpu9_src src0, struct svga_vgpu9_src lt,
         struct svga_vgpu9_src ge)
{
   if (emit->unit == MESA_SHADER_FRAGMENT)
      return emit_op3(emit, SVGA3DOP_CMP, dst, src0, ge, lt);

   return emit_conditional(emit, SVGA3DOPCOMP_LT, dst, src0,
                           get_common_imm(emit, 0.0f), lt, ge);
}


/**
 * The comparisons nir_lower_bool_to_float() leaves, which give 1.0 or
 * 0.0. Only the vertex shader has SLT and SGE.
 */
static bool
emit_compare(struct svga_ntv_emitter *emit, nir_op op,
             SVGA3dShaderDestToken dst,
             struct svga_vgpu9_src a, struct svga_vgpu9_src b)
{
   SVGA3dShaderOpCodeCompFnType comp;

   if (emit->unit == MESA_SHADER_VERTEX) {
      if (op == nir_op_slt)
         return emit_op2(emit, SVGA3DOP_SLT, dst, a, b);
      if (op == nir_op_sge)
         return emit_op2(emit, SVGA3DOP_SGE, dst, a, b);
   }

   switch (op) {
   case nir_op_slt: comp = SVGA3DOPCOMP_LT; break;
   case nir_op_sge: comp = SVGA3DOPCOMP_GE; break;
   case nir_op_seq: comp = SVGA3DOPCOMP_EQ; break;
   case nir_op_sne: comp = SVGA3DOPCOMP_NE; break;
   default:
      UNREACHABLE("not a comparison");
   }

   return emit_conditional(emit, comp, dst, a, b,
                           get_common_imm(emit, 1.0f),
                           get_common_imm(emit, 0.0f));
}


/**
 * floor(x) = x - frc(x), and with round, round(x) = floor(x + 0.5).
 * Truncation takes the floor of |x| and puts the sign back.
 */
static bool
emit_floor(struct svga_ntv_emitter *emit, SVGA3dShaderDestToken dst,
           struct svga_vgpu9_src x)
{
   SVGA3dShaderDestToken frc = get_internal_temp(emit);

   frc = svga_vgpu9_dst_writemask(frc, dst.mask);
   return emit_op1(emit, SVGA3DOP_FRC, frc, x) &&
          emit_op2(emit, SVGA3DOP_ADD, dst, x,
                   svga_vgpu9_src_negate(svga_vgpu9_src_from_dst(frc)));
}


static bool
emit_trunc(struct svga_ntv_emitter *emit, SVGA3dShaderDestToken dst,
           struct svga_vgpu9_src x, bool round)
{
   SVGA3dShaderDestToken t = svga_vgpu9_dst_writemask(
                                get_internal_temp(emit), dst.mask);
   struct svga_vgpu9_src abs_x = svga_vgpu9_src_abs(x);

   if (round) {
      if (!emit_op2(emit, SVGA3DOP_ADD, t, abs_x,
                    get_common_imm(emit, 0.5f)))
         return false;
      abs_x = svga_vgpu9_src_from_dst(t);
   }

   if (!emit_floor(emit, t, abs_x))
      return false;

   struct svga_vgpu9_src mag = svga_vgpu9_src_from_dst(t);

   return emit_cmp(emit, dst, x, svga_vgpu9_src_negate(mag), mag);
}


/**
 * sign(x). The vertex shader has SGN, which wants two temps; the
 * fragment shader compares, as emit_ssg() does on the TGSI path.
 */
static bool
emit_sign(struct svga_ntv_emitter *emit, SVGA3dShaderDestToken dst,
          struct svga_vgpu9_src x)
{
   SVGA3dShaderDestToken t0 = get_internal_temp(emit);
   SVGA3dShaderDestToken t1 = get_internal_temp(emit);

   if (emit->unit == MESA_SHADER_VERTEX) {
      return emit_op3(emit, SVGA3DOP_SGN, dst, x,
                      svga_vgpu9_src_from_dst(t0),
                      svga_vgpu9_src_from_dst(t1));
   }

   struct svga_vgpu9_src one = get_common_imm(emit, 1.0f);
   struct svga_vgpu9_src zero = get_common_imm(emit, 0.0f);

   t0 = svga_vgpu9_dst_writemask(t0, dst.mask);
   t1 = svga_vgpu9_dst_writemask(t1, dst.mask);

   /* t0 = x >= 0 ? 1 : 0; t1 = -x >= 0 ? -1 : 0; dst = t0 + t1 */
   return emit_op3(emit, SVGA3DOP_CMP, t0, x, one, zero) &&
          emit_op3(emit, SVGA3DOP_CMP, t1, svga_vgpu9_src_negate(x),
                   svga_vgpu9_src_negate(one), zero) &&
          emit_op2(emit, SVGA3DOP_ADD, dst, svga_vgpu9_src_from_dst(t0),
                   svga_vgpu9_src_from_dst(t1));
}


/**
 * Where an instruction done one channel at a time, from x to w, writes
 * its results. If a channel reads what an earlier one wrote, the results
 * go to an internal temp, which finish_per_channel() moves to the
 * destination.
 */
static SVGA3dShaderDestToken
begin_per_channel(struct svga_ntv_emitter *emit, SVGA3dShaderDestToken dst,
                  unsigned num_srcs, const struct svga_vgpu9_src *srcs)
{
   u_foreach_bit(c, dst.mask) {
      for (unsigned i = 0; i < num_srcs; i++) {
         if (reads_written(srcs[i], dst, 1u << c,
                           dst.mask & BITFIELD_MASK(c)))
            return svga_vgpu9_dst_writemask(get_internal_temp(emit),
                                            dst.mask);
      }
   }
   return dst;
}


static bool
finish_per_channel(struct svga_ntv_emitter *emit, SVGA3dShaderDestToken dst,
                   SVGA3dShaderDestToken out)
{
   if (out.value == dst.value)
      return true;
   return emit_op1(emit, SVGA3DOP_MOV, dst, svga_vgpu9_src_from_dst(out));
}


/**
 * RCP, RSQ, EXP, LOG and POW compute a single value, from one channel of
 * each source, so a vector op takes one of them for each channel.
 */
static bool
emit_scalar_op(struct svga_ntv_emitter *emit, SVGA3dShaderOpCodeType op,
               SVGA3dShaderDestToken dst, unsigned num_srcs,
               const struct svga_vgpu9_src *srcs)
{
   SVGA3dShaderDestToken out = begin_per_channel(emit, dst, num_srcs, srcs);

   for (unsigned c = 0; c < 4; c++) {
      struct svga_vgpu9_src chan_srcs[2];
      SVGA3dShaderDestToken chan_dst;

      if (!(dst.mask & (1u << c)))
         continue;

      assert(num_srcs <= ARRAY_SIZE(chan_srcs));
      for (unsigned i = 0; i < num_srcs; i++)
         chan_srcs[i] = svga_vgpu9_src_scalar(srcs[i], c);

      chan_dst = svga_vgpu9_dst_writemask(out, 1u << c);
      if (!emit_op(emit, svga_vgpu9_inst(op), &chan_dst, num_srcs,
                   chan_srcs))
         return false;
   }

   return finish_per_channel(emit, dst, out);
}


/**
 * SINCOS writes the cosine to .x and the sine to .y of a temp, from one
 * channel of its source, so it takes one for each channel too.
 */
static bool
emit_sincos(struct svga_ntv_emitter *emit, nir_op op,
            SVGA3dShaderDestToken dst, struct svga_vgpu9_src x)
{
   const unsigned chan = op == nir_op_fcos ? 0 : 1;
   SVGA3dShaderDestToken t = get_internal_temp(emit);
   SVGA3dShaderDestToken out = begin_per_channel(emit, dst, 1, &x);

   for (unsigned c = 0; c < 4; c++) {
      if (!(dst.mask & (1u << c)))
         continue;

      if (!emit_op1(emit, SVGA3DOP_SINCOS,
                    svga_vgpu9_dst_writemask(t, 1u << chan),
                    svga_vgpu9_src_scalar(x, c)) ||
          !emit_op1(emit, SVGA3DOP_MOV,
                    svga_vgpu9_dst_writemask(out, 1u << c),
                    svga_vgpu9_src_scalar(svga_vgpu9_src_from_dst(t),
                                          chan)))
         return false;
   }

   return finish_per_channel(emit, dst, out);
}


static bool
emit_alu(struct svga_ntv_emitter *emit, nir_alu_instr *alu)
{
   nir_legacy_alu_dest dest = nir_legacy_chase_alu_dest(&alu->def);
   unsigned chan;
   SVGA3dShaderDestToken dst = get_dst(emit, &dest.dest, dest.write_mask,
                                       &chan);
   struct svga_vgpu9_src src[3];

   if (dest.fsat)
      dst = svga_vgpu9_dst_saturate(dst);

   if (alu->def.bit_size != 32) {
      debug_printf("svga_nir_to_vgpu9: %u-bit %s\n", alu->def.bit_size,
                   nir_op_infos[alu->op].name);
      return false;
   }

   /* Each channel of a per-component op reads that channel of its
    * sources; the dot products read their sources whole.
    */
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      src[i] = get_alu_src(emit, alu, i);
      if (!nir_op_infos[alu->op].input_sizes[i])
         src[i] = shift_src(src[i], chan);
   }

   switch (alu->op) {
   case nir_op_mov:
   case nir_op_fneg:   /* not folded: the negate is on src[0] already */
   case nir_op_fabs:
      if (alu->op == nir_op_fneg)
         src[0] = svga_vgpu9_src_negate(src[0]);
      else if (alu->op == nir_op_fabs)
         src[0] = svga_vgpu9_src_abs(src[0]);
      return emit_op1(emit, SVGA3DOP_MOV, dst, src[0]);
   case nir_op_fsat:
      return emit_op1(emit, SVGA3DOP_MOV, svga_vgpu9_dst_saturate(dst),
                      src[0]);
   case nir_op_fadd:
      return emit_op2(emit, SVGA3DOP_ADD, dst, src[0], src[1]);
   case nir_op_fmul:
      return emit_op2(emit, SVGA3DOP_MUL, dst, src[0], src[1]);
   case nir_op_ffma:
   case nir_op_ffma_weak:
      /* ffma_weak is a multiply-add NIR fused itself, see the
       * float_mul_add32 compiler option. MAD is not fused either.
       */
      return emit_op3(emit, SVGA3DOP_MAD, dst, src[0], src[1], src[2]);
   case nir_op_fmin:
      return emit_op2(emit, SVGA3DOP_MIN, dst, src[0], src[1]);
   case nir_op_fmax:
      return emit_op2(emit, SVGA3DOP_MAX, dst, src[0], src[1]);
   case nir_op_ffract:
      return emit_op1(emit, SVGA3DOP_FRC, dst, src[0]);
   case nir_op_fdot3:
      return emit_op2(emit, SVGA3DOP_DP3, dst, src[0], src[1]);
   case nir_op_fdot4:
      return emit_op2(emit, SVGA3DOP_DP4, dst, src[0], src[1]);
   case nir_op_fdot2: {
      /* No DP2 outside DP2ADD of ps_2_0+, so multiply and add:
       *    tmp.xy = a * b; dst = tmp.x + tmp.y
       */
      SVGA3dShaderDestToken tmp = get_internal_temp(emit);
      struct svga_vgpu9_src t = svga_vgpu9_src_from_dst(tmp);

      return emit_op2(emit, SVGA3DOP_MUL,
                      svga_vgpu9_dst_writemask(tmp, SVGA3DWRITEMASK_0 |
                                                    SVGA3DWRITEMASK_1),
                      src[0], src[1]) &&
             emit_op2(emit, SVGA3DOP_ADD, dst, svga_vgpu9_src_scalar(t, 0),
                      svga_vgpu9_src_scalar(t, 1));
   }
   case nir_op_fdiv: {
      /* No divide: a / b = a * (1 / b), with RCP one channel at a time,
       * as emit_div() does on the TGSI path.
       */
      SVGA3dShaderDestToken rcp = get_internal_temp(emit);

      for (unsigned c = 0; c < 4; c++) {
         if (!(dst.mask & (1u << c)))
            continue;
         if (!emit_op1(emit, SVGA3DOP_RCP,
                       svga_vgpu9_dst_writemask(rcp, 1u << c),
                       svga_vgpu9_src_scalar(src[1], c)))
            return false;
      }
      return emit_op2(emit, SVGA3DOP_MUL, dst, src[0],
                      svga_vgpu9_src_from_dst(rcp));
   }
   case nir_op_frcp:
      return emit_scalar_op(emit, SVGA3DOP_RCP, dst, 1, src);
   case nir_op_frsq:
      return emit_scalar_op(emit, SVGA3DOP_RSQ, dst, 1, src);
   case nir_op_fexp2:
      return emit_scalar_op(emit, SVGA3DOP_EXP, dst, 1, src);
   case nir_op_flog2:
      return emit_scalar_op(emit, SVGA3DOP_LOG, dst, 1, src);
   case nir_op_fpow:
      /* POW's second source may not be in the register it writes, see
       * emit_pow() on the TGSI path. The result goes to an internal temp
       * then, which a move takes to the destination.
       */
      if (same_register(src[1], dst)) {
         SVGA3dShaderDestToken t =
            svga_vgpu9_dst_writemask(get_internal_temp(emit), dst.mask);

         return emit_scalar_op(emit, SVGA3DOP_POW, t, 2, src) &&
                emit_op1(emit, SVGA3DOP_MOV, dst,
                         svga_vgpu9_src_from_dst(t));
      }
      return emit_scalar_op(emit, SVGA3DOP_POW, dst, 2, src);
   case nir_op_fsqrt: {
      /* sqrt(x) = 1 / rsq(x), which also gives 0 for 0. All the RSQs
       * come first, into a temp, so that the RCPs can write any of the
       * source's channels.
       */
      SVGA3dShaderDestToken t =
         svga_vgpu9_dst_writemask(get_internal_temp(emit), dst.mask);
      struct svga_vgpu9_src rsq = svga_vgpu9_src_from_dst(t);

      return emit_scalar_op(emit, SVGA3DOP_RSQ, t, 1, src) &&
             emit_scalar_op(emit, SVGA3DOP_RCP, dst, 1, &rsq);
   }
   case nir_op_ffloor:
      return emit_floor(emit, dst, src[0]);
   case nir_op_fceil: {
      /* ceil(x) = x + frc(-x), as emit_ceil() does on the TGSI path */
      SVGA3dShaderDestToken frc =
         svga_vgpu9_dst_writemask(get_internal_temp(emit), dst.mask);

      return emit_op1(emit, SVGA3DOP_FRC, frc,
                      svga_vgpu9_src_negate(src[0])) &&
             emit_op2(emit, SVGA3DOP_ADD, dst, src[0],
                      svga_vgpu9_src_from_dst(frc));
   }
   case nir_op_ftrunc:
      return emit_trunc(emit, dst, src[0], false);
   case nir_op_fround_even:
      return emit_trunc(emit, dst, src[0], true);
   case nir_op_fsign:
      return emit_sign(emit, dst, src[0]);
   case nir_op_fsin:
   case nir_op_fcos:
      return emit_sincos(emit, alu->op, dst, src[0]);
   case nir_op_flrp:
      /* LRP dst, t, b, a = t * b + (1 - t) * a
       *
       * Its first and third sources may not be in the register it writes,
       * see submit_lrp() on the TGSI path. The result goes to an internal
       * temp then, which a move takes to the destination.
       */
      if (same_register(src[2], dst) || same_register(src[0], dst)) {
         SVGA3dShaderDestToken t =
            svga_vgpu9_dst_writemask(get_internal_temp(emit), dst.mask);

         return emit_op3(emit, SVGA3DOP_LRP, t, src[2], src[1], src[0]) &&
                emit_op1(emit, SVGA3DOP_MOV, dst,
                         svga_vgpu9_src_from_dst(t));
      }
      return emit_op3(emit, SVGA3DOP_LRP, dst, src[2], src[1], src[0]);
   case nir_op_slt:
   case nir_op_sge:
   case nir_op_seq:
   case nir_op_sne:
      return emit_compare(emit, alu->op, dst, src[0], src[1]);
   case nir_op_fcsel:
      /* The condition is a float boolean: anything but 0 is true, and
       * then -|cond| < 0, as nir_to_tgsi has it.
       */
      return emit_cmp(emit, dst,
                      svga_vgpu9_src_negate(svga_vgpu9_src_abs(src[0])),
                      src[1], src[2]);
   default:
      debug_printf("svga_nir_to_vgpu9: unhandled ALU op %s\n",
                   nir_op_infos[alu->op].name);
      return false;
   }
}


/**
 * Read num_components channels of a register from component on, filling
 * the rest of the swizzle with the last one.
 */
static struct svga_vgpu9_src
swizzle_by_component(struct svga_vgpu9_src src, unsigned component,
                     unsigned num_components)
{
   unsigned swz[4];

   for (unsigned c = 0; c < 4; c++)
      swz[c] = component + MIN2(c, num_components - 1);

   return svga_vgpu9_src_swizzle(src, swz[0], swz[1], swz[2], swz[3]);
}


/**
 * Give a load its value: a direct one is just the register it reads,
 * otherwise it is moved to the destination.
 */
static bool
set_load_value(struct svga_ntv_emitter *emit, nir_intrinsic_instr *intr,
               struct svga_vgpu9_src src)
{
   if (emit->value[intr->def.index].direct) {
      emit->value[intr->def.index].src = src;
      return true;
   }

   nir_legacy_dest dest = nir_legacy_chase_dest(&intr->def);
   unsigned chan;
   SVGA3dShaderDestToken dst =
      get_dst(emit, &dest, BITFIELD_MASK(intr->def.num_components), &chan);

   return emit_op1(emit, SVGA3DOP_MOV, dst, shift_src(src, chan));
}


static bool
emit_load_input(struct svga_ntv_emitter *emit, nir_intrinsic_instr *intr)
{
   const nir_src *offset =
      &intr->src[intr->intrinsic == nir_intrinsic_load_input ? 0 : 1];

   /* Indirect input indexing is lowered for VGPU9. */
   if (!nir_src_is_const(*offset))
      return false;

   const unsigned base = nir_intrinsic_base(intr) + nir_src_as_uint(*offset);

   assert(base < ARRAY_SIZE(emit->input_map));

   struct svga_vgpu9_src src =
      swizzle_by_component(emit->input_map[base],
                           nir_intrinsic_component(intr),
                           intr->def.num_components);

   return set_load_value(emit, intr, src);
}


/**
 * The shader's uniforms are constant buffer 0, in c[0] up. A dynamic
 * offset, which only the vertex shader has (see the force_indirect
 * options of svga_screen.c), goes through a0.
 */
static bool
emit_load_ubo_vec4(struct svga_ntv_emitter *emit, nir_intrinsic_instr *intr)
{
   if (!nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0])) {
      debug_printf("svga_nir_to_vgpu9: constant buffer other than 0\n");
      return false;
   }

   if (intr->def.bit_size != 32)
      return false;

   const unsigned component = nir_intrinsic_component(intr);
   const unsigned n = intr->def.num_components;
   struct svga_vgpu9_src src;

   if (nir_src_is_const(intr->src[1])) {
      src = svga_vgpu9_src(SVGA3DREG_CONST, nir_intrinsic_base(intr) +
                           nir_src_as_uint(intr->src[1]));
      return set_load_value(emit, intr,
                            swizzle_by_component(src, component, n));
   }

   if (emit->unit != MESA_SHADER_VERTEX)
      return false;

   nir_legacy_src offset = nir_legacy_chase_src(&intr->src[1]);
   SVGA3dShaderDestToken a0 =
      svga_vgpu9_dst_writemask(svga_vgpu9_dst(SVGA3DREG_ADDR, 0),
                               SVGA3DWRITEMASK_0);

   if (!emit_op1(emit, SVGA3DOP_MOVA, a0,
                 svga_vgpu9_src_scalar(get_src(emit, &offset), 0)))
      return false;

   src = svga_vgpu9_src_indirect(
            svga_vgpu9_src(SVGA3DREG_CONST, nir_intrinsic_base(intr)),
            svga_vgpu9_src(SVGA3DREG_ADDR, 0), 0);

   /* Not direct: a later load could change a0 before it is read. */
   assert(!emit->value[intr->def.index].direct);
   return set_load_value(emit, intr,
                         swizzle_by_component(src, component, n));
}


static bool
emit_store_output(struct svga_ntv_emitter *emit, nir_intrinsic_instr *intr)
{
   if (!nir_src_is_const(intr->src[1]))
      return false;

   const unsigned base = nir_intrinsic_base(intr) +
                         nir_src_as_uint(intr->src[1]);
   const unsigned component = nir_intrinsic_component(intr);
   const unsigned n = intr->src[0].ssa->num_components;

   assert(base < ARRAY_SIZE(emit->output_map));

   SVGA3dShaderDestToken dst = emit->output_map[base];
   const unsigned mask =
      (nir_intrinsic_write_mask(intr) << component) & dst.mask;

   if (!dst_is_set(dst) || !mask)
      return true;

   /* Channel c of the output takes component c - component. */
   nir_legacy_src chased = nir_legacy_chase_src(&intr->src[0]);
   struct svga_vgpu9_src src = get_src(emit, &chased);
   unsigned swz[4];

   for (unsigned c = 0; c < 4; c++)
      swz[c] = c < component ? 0 : MIN2(c - component, n - 1);

   src = svga_vgpu9_src_swizzle(src, swz[0], swz[1], swz[2], swz[3]);

   return emit_op1(emit, SVGA3DOP_MOV, svga_vgpu9_dst_writemask(dst, mask),
                   src);
}


/**
 * TEXKILL kills the fragment if any channel of a register is negative
 * (x, y, z and w from ps_2_0 on, see emit_cond_discard() on the TGSI
 * path), and names the register as a destination. A condition, a float
 * boolean, is negated into a temp for it; an unconditional discard
 * kills on -1.
 */
static bool
emit_discard(struct svga_ntv_emitter *emit, nir_intrinsic_instr *intr)
{
   SVGA3dShaderDestToken tmp = get_internal_temp(emit);
   struct svga_vgpu9_src value;

   if (emit->unit != MESA_SHADER_FRAGMENT)
      return false;

   if (intr->intrinsic == nir_intrinsic_terminate_if) {
      nir_legacy_src cond = nir_legacy_chase_src(&intr->src[0]);

      value = svga_vgpu9_src_negate(
                 svga_vgpu9_src_scalar(get_src(emit, &cond), 0));
   } else {
      value = get_common_imm(emit, -1.0f);
   }

   return emit_op1(emit, SVGA3DOP_MOV, tmp, value) &&
          svga_vgpu9_emit_op(emit->module, svga_vgpu9_inst(SVGA3DOP_TEXKILL),
                             &tmp, 0, NULL);
}


/**
 * VGPU9 has one pair of derivative instructions, which the coarse and
 * fine ones map to, in the fragment shader only.
 */
static bool
emit_deriv(struct svga_ntv_emitter *emit, nir_intrinsic_instr *intr)
{
   SVGA3dShaderOpCodeType op;

   if (emit->unit != MESA_SHADER_FRAGMENT)
      return false;

   switch (intr->intrinsic) {
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
      op = SVGA3DOP_DSX;
      break;
   default:
      op = SVGA3DOP_DSY;
      break;
   }

   nir_legacy_src chased = nir_legacy_chase_src(&intr->src[0]);
   nir_legacy_dest dest = nir_legacy_chase_dest(&intr->def);
   unsigned chan;
   SVGA3dShaderDestToken dst =
      get_dst(emit, &dest, BITFIELD_MASK(intr->def.num_components), &chan);

   return emit_op1(emit, op, dst, shift_src(get_src(emit, &chased), chan));
}


/**
 * Put together gl_FragCoord and gl_FrontFacing, as emit_ps_preamble()
 * and emit_frontface() do on the TGSI path:
 *
 *    fragcoord.xy = vPos.xy
 *    fragcoord.w = 1 / depth_fog.w
 *    fragcoord.z = depth_fog.z * fragcoord.w
 *
 * and the face is 1.0 or 0.0 from the sign of vFace, which is the other
 * way around with a counterclockwise front face.
 */
static bool
emit_fs_preamble(struct svga_ntv_emitter *emit)
{
   if (dst_is_set(emit->fs.fragcoord_temp)) {
      SVGA3dShaderDestToken pos = emit->fs.fragcoord_temp;
      struct svga_vgpu9_src vpos =
         svga_vgpu9_src(SVGA3DREG_MISCTYPE, SVGA3DMISCREG_POSITION);
      struct svga_vgpu9_src df = emit->fs.depth_fog_in;
      struct svga_vgpu9_src w =
         svga_vgpu9_src_scalar(svga_vgpu9_src_from_dst(pos), 3);

      if (!emit_op1(emit, SVGA3DOP_MOV,
                    svga_vgpu9_dst_writemask(pos, SVGA3DWRITEMASK_0 |
                                                  SVGA3DWRITEMASK_1),
                    svga_vgpu9_src_swizzle(vpos, 0, 1, 1, 1)) ||
          !emit_op1(emit, SVGA3DOP_RCP,
                    svga_vgpu9_dst_writemask(pos, SVGA3DWRITEMASK_3),
                    svga_vgpu9_src_scalar(df, 3)) ||
          !emit_op2(emit, SVGA3DOP_MUL,
                    svga_vgpu9_dst_writemask(pos, SVGA3DWRITEMASK_2),
                    svga_vgpu9_src_scalar(df, 2), w))
         return false;
   }

   if (dst_is_set(emit->fs.face_temp)) {
      struct svga_vgpu9_src one = get_common_imm(emit, 1.0f);
      struct svga_vgpu9_src zero = get_common_imm(emit, 0.0f);
      const bool ccw = emit->key.fs.front_ccw;

      if (!emit_conditional(emit, SVGA3DOPCOMP_GT,
                            svga_vgpu9_dst_writemask(emit->fs.face_temp,
                                                     SVGA3DWRITEMASK_0),
                            svga_vgpu9_src(SVGA3DREG_MISCTYPE,
                                           SVGA3DMISCREG_FACE),
                            zero, ccw ? zero : one, ccw ? one : zero))
         return false;
   }

   release_internal_temps(emit, 0);
   return true;
}


static SVGA3dShaderSamplerType
sampler_type(const nir_tex_instr *tex)
{
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_EXTERNAL:
      /* 1D textures are 2D textures of height 1 on VGPU9. */
      return tex->is_shadow ? SVGA3DSAMP_2D_SHADOW : SVGA3DSAMP_2D;
   case GLSL_SAMPLER_DIM_3D:
      return SVGA3DSAMP_VOLUME;
   case GLSL_SAMPLER_DIM_CUBE:
      return SVGA3DSAMP_CUBE;
   default:
      return SVGA3DSAMP_UNKNOWN;
   }
}


/**
 * Declare the sampler of each unit the fragment shader samples, with the
 * type of texture its lookups have.
 */
static bool
emit_samplers(struct svga_ntv_emitter *emit)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(emit->nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_tex)
            continue;

         nir_tex_instr *tex = nir_instr_as_tex(instr);
         SVGA3dShaderSamplerType type = sampler_type(tex);

         if (emit->unit != MESA_SHADER_FRAGMENT ||
             tex->texture_index >= ARRAY_SIZE(emit->sampler_type) ||
             type == SVGA3DSAMP_UNKNOWN)
            return false;

         emit->sampler_type[tex->texture_index] = type;
      }
   }

   for (unsigned i = 0; i < ARRAY_SIZE(emit->sampler_type); i++) {
      if (emit->sampler_type[i] &&
          !svga_vgpu9_emit_sampler_dcl(emit->module, i,
                                       emit->sampler_type[i]))
         return false;
   }
   return true;
}


static struct svga_vgpu9_src
get_tex_src(struct svga_ntv_emitter *emit, nir_tex_instr *tex,
            nir_tex_src_type type)
{
   int i = nir_tex_instr_src_index(tex, type);
   nir_legacy_src chased;

   assert(i >= 0);
   chased = nir_legacy_chase_src(&tex->src[i].src);
   return get_src(emit, &chased);
}


/**
 * VGPU9's texture lookups take a single coordinate operand: the shadow
 * comparison value goes in its z, and the bias or LOD in its w.
 * tex, txb and txl sample with TEX, TEX with the bias control, and
 * TEXLDL; txd with TEXLDD. In an if or a loop, where there are no
 * implicit derivatives, an implicit LOD becomes LOD 0, as emit_tex2()
 * does on the TGSI path.
 */
static bool
emit_tex(struct svga_ntv_emitter *emit, nir_tex_instr *tex)
{
   SVGA3dShaderInstToken inst;
   bool supported = true;

   switch (tex->op) {
   case nir_texop_tex:
      inst = svga_vgpu9_inst(emit->branch_depth ? SVGA3DOP_TEXLDL
                                                : SVGA3DOP_TEX);
      break;
   case nir_texop_txb:
      inst = svga_vgpu9_inst(emit->branch_depth ? SVGA3DOP_TEXLDL
                                                : SVGA3DOP_TEX);
      if (!emit->branch_depth)
         inst.control = SVGA3DOPCONT_BIAS;
      break;
   case nir_texop_txl:
      inst = svga_vgpu9_inst(SVGA3DOP_TEXLDL);
      break;
   case nir_texop_txd:
      inst = svga_vgpu9_inst(SVGA3DOP_TEXLDD);
      break;
   default:
      supported = false;
      break;
   }

   if (!supported || tex->is_array ||
       nir_tex_instr_src_index(tex, nir_tex_src_offset) >= 0) {
      debug_printf("svga_nir_to_vgpu9: unhandled texture lookup %d\n",
                   tex->op);
      return false;
   }

   const unsigned n = tex->coord_components;
   struct svga_vgpu9_src coord = get_tex_src(emit, tex, nir_tex_src_coord);
   int comp_index = nir_tex_instr_src_index(tex, nir_tex_src_comparator);
   nir_tex_src_type w_src = nir_num_tex_src_types;

   if (inst.op == SVGA3DOP_TEXLDL && tex->op == nir_texop_txl)
      w_src = nir_tex_src_lod;
   else if (inst.control == SVGA3DOPCONT_BIAS)
      w_src = nir_tex_src_bias;

   coord = swizzle_by_component(coord, 0, n);

   if (comp_index >= 0 || inst.op == SVGA3DOP_TEXLDL ||
       inst.control == SVGA3DOPCONT_BIAS) {
      SVGA3dShaderDestToken t = get_internal_temp(emit);

      if (!emit_op1(emit, SVGA3DOP_MOV, t, coord))
         return false;

      if (comp_index >= 0 &&
          !emit_op1(emit, SVGA3DOP_MOV,
                    svga_vgpu9_dst_writemask(t, SVGA3DWRITEMASK_2),
                    svga_vgpu9_src_scalar(
                       get_tex_src(emit, tex, nir_tex_src_comparator), 0)))
         return false;

      if (inst.op == SVGA3DOP_TEXLDL || inst.control == SVGA3DOPCONT_BIAS) {
         struct svga_vgpu9_src w = w_src == nir_num_tex_src_types ?
            get_common_imm(emit, 0.0f) : get_tex_src(emit, tex, w_src);

         if (!emit_op1(emit, SVGA3DOP_MOV,
                       svga_vgpu9_dst_writemask(t, SVGA3DWRITEMASK_3),
                       svga_vgpu9_src_scalar(w, 0)))
            return false;
      }

      coord = svga_vgpu9_src_from_dst(t);
   }

   /* The lookup writes the texel's channels to the same channels, so its
    * value starts at channel 0, see chan0.
    */
   nir_legacy_dest dest = nir_legacy_chase_dest(&tex->def);
   unsigned chan;
   SVGA3dShaderDestToken dst =
      get_dst(emit, &dest, BITFIELD_MASK(tex->def.num_components), &chan);

   assert(chan == 0);
   struct svga_vgpu9_src srcs[4] = {
      coord, svga_vgpu9_src(SVGA3DREG_SAMPLER, tex->texture_index),
   };
   unsigned num_srcs = 2;

   if (inst.op == SVGA3DOP_TEXLDD) {
      srcs[2] = get_tex_src(emit, tex, nir_tex_src_ddx);
      srcs[3] = get_tex_src(emit, tex, nir_tex_src_ddy);
      num_srcs = 4;
   }

   if (comp_index < 0 || emit->key.tex[tex->texture_index].compare_mode !=
                         PIPE_TEX_COMPARE_R_TO_TEXTURE)
      return emit_op(emit, inst, &dst, num_srcs, srcs);

   /* The state code leaves the comparison to the shader for the depth
    * formats the device doesn't compare itself, and for the ALWAYS and
    * NEVER functions. As emit_tex() on the TGSI path: sample, then
    *
    *    dst.xyz = (ref <func> texel.y) ? 1 : 0;  dst.w = 1
    */
   SVGA3dShaderDestToken texel = get_internal_temp(emit);
   struct svga_vgpu9_src ref =
      svga_vgpu9_src_scalar(get_tex_src(emit, tex, nir_tex_src_comparator),
                            0);
   struct svga_vgpu9_src one = get_common_imm(emit, 1.0f);
   struct svga_vgpu9_src zero = get_common_imm(emit, 0.0f);
   SVGA3dShaderOpCodeCompFnType comp;

   if (!emit_op(emit, inst, &texel, num_srcs, srcs))
      return false;

   if (dst.mask & SVGA3DWRITEMASK_3 &&
       !emit_op1(emit, SVGA3DOP_MOV,
                 svga_vgpu9_dst_writemask(dst, SVGA3DWRITEMASK_3), one))
      return false;

   if (!(dst.mask & (SVGA3DWRITEMASK_0 | SVGA3DWRITEMASK_1 |
                     SVGA3DWRITEMASK_2)))
      return true;

   dst = svga_vgpu9_dst_writemask(dst, SVGA3DWRITEMASK_0 |
                                       SVGA3DWRITEMASK_1 |
                                       SVGA3DWRITEMASK_2);

   switch (emit->key.tex[tex->texture_index].compare_func) {
   case PIPE_FUNC_NEVER:
      return emit_op1(emit, SVGA3DOP_MOV, dst, zero);
   case PIPE_FUNC_ALWAYS:
      return emit_op1(emit, SVGA3DOP_MOV, dst, one);
   case PIPE_FUNC_LESS:
      comp = SVGA3DOPCOMP_LT;
      break;
   case PIPE_FUNC_EQUAL:
      comp = SVGA3DOPCOMP_EQ;
      break;
   case PIPE_FUNC_LEQUAL:
      comp = SVGA3DOPCOMP_LE;
      break;
   case PIPE_FUNC_GREATER:
      comp = SVGA3DOPCOMP_GT;
      break;
   case PIPE_FUNC_NOTEQUAL:
      comp = SVGA3DOPCOMP_NE;
      break;
   case PIPE_FUNC_GEQUAL:
      comp = SVGA3DOPCOMP_GE;
      break;
   default:
      UNREACHABLE("unexpected compare func");
   }

   return emit_conditional(emit, comp, dst, ref,
                           svga_vgpu9_src_scalar(
                              svga_vgpu9_src_from_dst(texel), 1),
                           one, zero);
}


static bool
emit_intrinsic(struct svga_ntv_emitter *emit, nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_decl_reg:
   case nir_intrinsic_load_reg:
   case nir_intrinsic_store_reg:
      /* Registers are read and written where their value is used or
       * made, see nir_legacy_chase_src() and _dest().
       */
      return true;
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_sample:
      /* VGPU9 interpolates as the input is declared. */
      return true;
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
      return emit_load_input(emit, intr);
   case nir_intrinsic_load_ubo_vec4:
      return emit_load_ubo_vec4(emit, intr);
   case nir_intrinsic_store_output:
      return emit_store_output(emit, intr);
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote:
      return emit_discard(emit, intr);
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      return emit_deriv(emit, intr);
   case nir_intrinsic_load_frag_coord:
      return set_load_value(emit, intr,
                            svga_vgpu9_src_from_dst(emit->fs.fragcoord_temp));
   case nir_intrinsic_load_front_face:
      return set_load_value(emit, intr,
                            svga_vgpu9_src_scalar(
                               svga_vgpu9_src_from_dst(emit->fs.face_temp),
                               0));
   default:
      debug_printf("svga_nir_to_vgpu9: unhandled intrinsic %s\n",
                   nir_intrinsic_infos[intr->intrinsic].name);
      return false;
   }
}


static bool
emit_jump(struct svga_ntv_emitter *emit, nir_jump_instr *jump)
{
   switch (jump->type) {
   case nir_jump_break:
      return svga_vgpu9_emit_op(emit->module,
                                svga_vgpu9_inst(SVGA3DOP_BREAK), NULL, 0,
                                NULL);
   default:
      /* VGPU9 has no continue. */
      debug_printf("svga_nir_to_vgpu9: unhandled jump %d\n", jump->type);
      return false;
   }
}


static bool
emit_instr(struct svga_ntv_emitter *emit, nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_deref:
      /* Nothing to emit: read as operands where they are used. */
      return true;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);

      /* An abs, negate or saturate that folds is an operand or result
       * modifier of its neighbour instead, see get_alu_src() and the
       * destination of emit_alu().
       */
      if (value_folds(&alu->def))
         return true;
      return emit_alu(emit, alu);
   }
   case nir_instr_type_intrinsic:
      return emit_intrinsic(emit, nir_instr_as_intrinsic(instr));
   case nir_instr_type_jump:
      return emit_jump(emit, nir_instr_as_jump(instr));
   case nir_instr_type_tex:
      return emit_tex(emit, nir_instr_as_tex(instr));
   default:
      break;
   }

   debug_printf("svga_nir_to_vgpu9: unhandled instruction\n");
   nir_print_instr(instr, stderr);
   debug_printf("\n");
   return false;
}


static bool emit_cf_list(struct svga_ntv_emitter *emit,
                         struct exec_list *list);


/** Emit a control flow instruction at the next position. */
static bool
emit_cf_op(struct svga_ntv_emitter *emit, SVGA3dShaderInstToken inst,
           unsigned num_srcs, const struct svga_vgpu9_src *srcs)
{
   bool ok;

   begin_ip(emit, emit->ip + 1);
   ok = emit_op(emit, inst, NULL, num_srcs, srcs);
   end_ip(emit, emit->ip);
   return ok;
}


/**
 * The condition is a float boolean, as nir_lower_bool_to_float() makes
 * it: true is anything but 0.
 */
static bool
emit_if(struct svga_ntv_emitter *emit, nir_if *nif)
{
   nir_legacy_src cond = nir_legacy_chase_src(&nif->condition);
   const struct svga_vgpu9_src srcs[2] = {
      svga_vgpu9_src_scalar(get_src(emit, &cond), 0),
      get_common_imm(emit, 0.0f),
   };

   if (!emit_cf_op(emit, svga_vgpu9_inst_comp(SVGA3DOP_IFC,
                                              SVGA3DOPCOMP_NE), 2, srcs))
      return false;

   emit->branch_depth++;
   if (!emit_cf_list(emit, &nif->then_list) ||
       !emit_cf_op(emit, svga_vgpu9_inst(SVGA3DOP_ELSE), 0, NULL) ||
       !emit_cf_list(emit, &nif->else_list))
      return false;
   emit->branch_depth--;

   return emit_cf_op(emit, svga_vgpu9_inst(SVGA3DOP_ENDIF), 0, NULL);
}


static bool
emit_loop(struct svga_ntv_emitter *emit, nir_loop *loop)
{
   const struct svga_vgpu9_src srcs[2] = {
      svga_vgpu9_src(SVGA3DREG_LOOP, 0),
      svga_vgpu9_src(SVGA3DREG_CONSTINT, 0),
   };

   if (!emit_cf_op(emit, svga_vgpu9_inst(SVGA3DOP_LOOP), 2, srcs))
      return false;

   emit->branch_depth++;
   if (!emit_cf_list(emit, &loop->body))
      return false;
   emit->branch_depth--;

   return emit_cf_op(emit, svga_vgpu9_inst(SVGA3DOP_ENDLOOP), 0, NULL);
}


static bool
emit_block(struct svga_ntv_emitter *emit, nir_block *block)
{
   nir_foreach_instr(instr, block) {
      begin_ip(emit, emit->ip + 1);
      assert(instr->index == emit->ip);

      if (!emit_instr(emit, instr))
         return false;

      end_ip(emit, emit->ip);
   }
   return true;
}


static bool
emit_cf_list(struct svga_ntv_emitter *emit, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_block:
         if (!emit_block(emit, nir_cf_node_as_block(node)))
            return false;
         break;
      case nir_cf_node_if:
         if (!emit_if(emit, nir_cf_node_as_if(node)))
            return false;
         break;
      case nir_cf_node_loop:
         if (!emit_loop(emit, nir_cf_node_as_loop(node)))
            return false;
         break;
      default:
         UNREACHABLE("unexpected cf node");
      }
   }
   return !emit->failed;
}


/**
 * Translate the NIR shader's body.
 */
static bool
emit_body(struct svga_ntv_emitter *emit)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(emit->nir);

   /* The temps the inputs and outputs took are taken for good. */
   for (unsigned t = 0; t < emit->num_temps; t++)
      emit->chans_in_use[t] = 0xf;

   if (emit->unit == MESA_SHADER_FRAGMENT && !emit_fs_preamble(emit))
      return false;

   return emit_cf_list(emit, &impl->body);
}


/**
 * Translate the NIR shader's body and mark the module complete.
 */
static bool
emit_module(struct svga_ntv_emitter *emit)
{
   if (!emit_inputs_outputs(emit))
      return false;

   if (!compute_live_ranges(emit))
      return false;

   if (!emit_immediates(emit) || !emit_samplers(emit))
      return false;

   if (!emit_body(emit))
      return false;

   if (emit->unit == MESA_SHADER_VERTEX) {
      if (!emit_vs_postamble(emit))
         return false;
   } else {
      if (!emit_fs_postamble(emit))
         return false;
   }

   svga_vgpu9_module_complete(emit->module);

   return !emit->failed && !svga_vgpu9_module_failed(emit->module);
}


/**
 * Create the shader variant and hand it the token string.
 */
static struct svga_shader_variant *
create_shader_variant(struct svga_ntv_emitter *emit)
{
   struct svga_shader_variant *variant;
   unsigned *tokens;

   variant = svga_new_shader_variant(emit->ctx, emit->unit);
   if (!variant)
      return NULL;

   variant->shader = emit->shader;

   svga_vgpu9_get_tokens(emit->module, &variant->nr_tokens, &tokens);
   variant->tokens = (const unsigned *)tokens;

   memcpy(&variant->key, &emit->key, sizeof(emit->key));
   variant->id = UTIL_BITMASK_INVALID_INDEX;

   return variant;
}


struct svga_shader_variant *
svga_nir_to_vgpu9(struct svga_context *svga,
                  struct nir_shader *nir,
                  const struct svga_shader *shader,
                  const struct svga_shader_info *shader_info,
                  const struct svga_compile_key *key,
                  const struct svga_shader_const_offset *const_offsets)
{
   struct svga_shader_variant *variant = NULL;
   struct svga_ntv_emitter *emit = CALLOC_STRUCT(svga_ntv_emitter);

   if (!emit)
      return NULL;

   assert(nir->info.stage == MESA_SHADER_VERTEX ||
          nir->info.stage == MESA_SHADER_FRAGMENT);

   emit->unit = nir->info.stage;
   emit->ctx = svga;
   emit->nir = nir;
   emit->shader = shader;
   emit->shader_info = shader_info;
   emit->key = *key;
   emit->const_offsets = const_offsets;

   emit->imm_start = shader->info.constbuf0_num_uniforms +
                     const_offsets->const_count;
   emit->max_consts =
      svga->pipe.screen->shader_caps[emit->unit].max_const_buffer0_size /
      sizeof(float[4]);

   /* This also emits the version token. */
   emit->module = svga_vgpu9_module_init(emit->unit);
   if (!emit->module)
      goto out;

   if (!emit_module(emit))
      goto out;

   variant = create_shader_variant(emit);
   if (variant)
      svga_vgpu9_module_release(emit->module);

out:
   if (emit->module)
      svga_vgpu9_module_destroy(emit->module);
   free_live_ranges(emit);
   free_immediates(emit);
   FREE(emit);

   return variant;
}
