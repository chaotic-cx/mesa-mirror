/*
 * Copyright (c) 2026 Broadcom. All Rights Reserved.
 * The term “Broadcom” refers to Broadcom Inc.
 * and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */

#include "svga_nir.h"

#include <assert.h>
#include <string.h>

#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_debug.h"
#include "util/u_qsort.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_legacy.h"

#include "util/u_bitmask.h"

#include "svga_context.h"
#include "svga_nir_passes.h"
#include "svga_debug.h"
#include "svga_shader.h"
#include "svga_link.h"
#include "svga_shader_nir.h"
#include "VGPU10ShaderTokens.h"
#include "svga_ureg.h"
#include "svga_dxbc_emit.h"

#define MAX_INTERNAL_TEMPS 5
#define INVALID_INDEX 99999


struct svga_ntd_emitter {
   struct svga_dxbc_emitter *module;
   mesa_shader_stage unit;
   unsigned version;

   struct svga_context *ctx;
   struct nir_shader *nir;
   const struct svga_shader *shader;
   const struct svga_shader_info *shader_info;  /* IR-neutral shader info */
   struct shader_linkage linkage;      /* input mapping */
   const struct svga_shader_info *prev_info;  /* previous stage, or NULL */
   struct svga_compile_key key;        /* shader compile key */

   unsigned sysval_indices[SYSTEM_VALUE_MAX];

   struct {
      struct {
         unsigned flat;      /* inputs declared with constant interpolation */
         unsigned centroid;  /* inputs declared with centroid interpolation */
      } interp;
      unsigned fragcoord_input_index;  /* register of the position input */
      unsigned fragcoord_tmp_index;    /* temp holding it with 1/w in .w */
      unsigned layer_input_index;      /* register of the layer input, when
                                        * it reads as zero instead */
   } fs;

   struct {
      unsigned num_consts[SVGA_MAX_CONST_BUFS];
      unsigned count;
      unsigned raw_bufs;
      unsigned raw_buf_srv_start_index;
   } constbuf;

   struct {
      uint64_t raw_bufs;               /* buffers bound as raw SRVs */
      unsigned raw_buf_srv_start_index;
   } ssbo;

   struct {
      /* Indexed by texture unit, not by sampler state, so it has to hold
       * PIPE_MAX_SAMPLERS entries like key.tex[]; a shader can use a unit
       * above SVGA3D_DX_MAX_SAMPLERS when sampler_state_mapping is on.
       */
      unsigned len[PIPE_MAX_SAMPLERS];
   } sampler;

   /* uav_index values declared so far, across images/buffers/atomic
    * counter buffers, which may alias the same uav_index -- see
    * emit_image_declarations()/emit_shader_buf_declarations()/
    * emit_atomic_buf_declarations().
    */
   unsigned uav_declared;

   struct {
      bool control_point_phase;      /* emitting the control point phase */
      bool fork_phase_add_signature; /* the fork phase has to declare the
                                      * control point outputs, because the
                                      * control point phase was skipped */
      unsigned control_point_out_index;  /* first control point output */
      unsigned control_point_out_count;  /* control point output count */
      unsigned patch_generic_out_index;  /* first per-patch generic output */
      unsigned patch_generic_out_count;  /* per-patch generic output count */
      struct {
         unsigned out_index;     /* register of the real inner levels */
         unsigned nir_index;     /* NIR driver location of the inner levels */
      } inner;
      struct {
         unsigned out_index;     /* register of the real outer levels */
         unsigned nir_index;     /* NIR driver location of the outer levels */
      } outer;
   } tcs;

   /* A shader that writes clip distances writes them to temps first. At
    * the point the vertex is complete they are copied to the real clip
    * distance registers, for the enabled planes only, and to a shadow
    * copy which carries all of them to the next stage, or to stream out.
    */
   /* The register holding the position as the shader wrote it, before the
    * viewport adjustment, for stream out; INVALID_INDEX if there is none.
    * svga_create_stream_output() looks for it right after the shader's
    * own outputs. The copy is made by svga_nir_lower_position_shadow().
    */
   unsigned pos_so_index;

   struct {
      unsigned count;         /* clip distance registers written, 1 or 2 */
      unsigned out_index[2];  /* the clip distance output registers */
      unsigned so_index;      /* first register of the shadow copy */
      unsigned tmp_index;     /* first of the temps, INVALID_INDEX if none */
   } clip;

   struct {
      enum mesa_prim prim_mode;  /* tessellator domain */
      struct {
         unsigned in_index;      /* first register of the real inner levels */
         unsigned temp_index;    /* temp the levels are gathered into */
      } inner;
      struct {
         unsigned in_index;      /* first register of the real outer levels */
         unsigned temp_index;    /* temp the levels are gathered into */
      } outer;
   } tes;

   struct {
      /* constant slot holding each buffer texture's size */
      unsigned texbuf_size[PIPE_MAX_SAMPLERS];
   } offsets;

   unsigned num_immediate_indices;
   union svga_ureg_immediate_data
      immediates[VGPU10_MAX_IMMEDIATE_CONSTANT_BUFFER_ELEMENT_COUNT];
   unsigned num_immediates;
   bool immediate_overflow;

   struct svga_ureg_dst *ssa_def;
   struct svga_ureg_dst *reg_def;
   unsigned *reg_len;

   nir_variable **var_list;
   struct svga_ureg_dst *var_def;
   unsigned *var_len;
   unsigned var_count;

   unsigned num_temps;
   unsigned num_temp_arrays;
   unsigned internal_temp_start;
   unsigned internal_temp_count;

   /* Live ranges of the NIR values, by SSA index, see
    * compute_live_ranges(). A register is the def of its decl_reg.
    */
   struct {
      unsigned start, end;   /* first and last position it is live at */
      unsigned temp;         /* INVALID_INDEX until it is given one */
      bool is_reg;           /* a register that is not an array */
   } *value;
   unsigned num_values;

   unsigned *by_start;       /* registers, in order of start */
   unsigned *by_end;         /* all live values, in order of end */
   unsigned num_by_start, num_by_end;
   unsigned next_start, next_end;

   /* Temps the values that ended held, to give to the next ones. */
   unsigned *free_temps;
   unsigned num_free_temps;

   unsigned ip;              /* position of the instruction emitted */

   const struct svga_shader_const_offset *const_offsets;
};

/**
 * The following helpers manage the immediate constant buffer.
 *
 * VGPU10 declares all immediates up front, so the pool is filled by a
 * pre-pass over the whole shader (alloc_immediates) and the body later
 * refers to slots by index. Scalars are packed into vec4 slots and
 * deduplicated; a double occupies two consecutive 32-bit slots.
 */

/*
 * The pool is an array of 32-bit slots, so it is only 4-byte aligned --
 * read and write doubles through memcpy rather than casting the array to
 * double *, which would be a misaligned access.
 */
static double
get_immediate_dbl(const struct svga_ntd_emitter *emit, unsigned index)
{
   double d;

   assert(index + 1 < ARRAY_SIZE(emit->immediates));
   memcpy(&d, &emit->immediates[index], sizeof(d));
   return d;
}


static void
set_immediate_dbl(struct svga_ntd_emitter *emit, unsigned index, double d)
{
   assert(index + 1 < ARRAY_SIZE(emit->immediates));
   memcpy(&emit->immediates[index], &d, sizeof(d));
}


/**
 * Add num_components scalars to the pool, keeping them together inside one
 * vec4 slot.
 */
static void
alloc_immediate_n(struct svga_ntd_emitter *emit,
                  unsigned num_components,
                  const union svga_ureg_immediate_data *imm)
{
   unsigned n = emit->num_immediates;
   unsigned m = 4 - n % 4;             /* free components in the last vec4 */

   assert(num_components >= 1 && num_components <= 4);

   if (num_components > m) {
      /* Don't straddle a vec4 boundary: start a fresh slot. */
      n += m;
   }

   if (n + num_components > ARRAY_SIZE(emit->immediates)) {
      /* Out of slots. Record it so emit_immediates() can fail the compile;
       * the original asserted only after the bounds had already been
       * exceeded, so a release build overran the array.
       */
      emit->immediate_overflow = true;
      return;
   }

   for (unsigned i = 0, j = n; i < num_components; i++, j++)
      emit->immediates[j] = imm[i];

   emit->num_immediates = n + num_components;
}


static void
alloc_immediate_float4(struct svga_ntd_emitter *emit,
                       float x, float y, float z, float w)
{
   union svga_ureg_immediate_data imm[4];

   imm[0].Float = x;
   imm[1].Float = y;
   imm[2].Float = z;
   imm[3].Float = w;
   alloc_immediate_n(emit, 4, imm);
}


static void
alloc_immediate_int4(struct svga_ntd_emitter *emit,
                     int x, int y, int z, int w)
{
   union svga_ureg_immediate_data imm[4];

   imm[0].Int = x;
   imm[1].Int = y;
   imm[2].Int = z;
   imm[3].Int = w;
   alloc_immediate_n(emit, 4, imm);
}


/**
 * Add up to two doubles to the pool. Doubles always start a fresh vec4
 * slot, since one slot holds exactly two of them.
 */
static void
alloc_immediate_dbl_n(struct svga_ntd_emitter *emit,
                      unsigned num_components,
                      const double *imm)
{
   unsigned n = align(emit->num_immediates, 4);

   assert(num_components >= 1 && num_components <= 2);

   if (n + 4 > ARRAY_SIZE(emit->immediates)) {
      emit->immediate_overflow = true;
      return;
   }

   for (unsigned i = 0; i < num_components; i++)
      set_immediate_dbl(emit, n + i * 2, imm[i]);

   emit->num_immediates = n + 4;
}


/**
 * Search slots [startIndex, endIndex) for the value 'x' and return its
 * slot index, or -1.
 */
static int
find_immediate(const struct svga_ntd_emitter *emit,
               union svga_ureg_immediate_data x,
               unsigned startIndex,
               unsigned endIndex)
{
   for (unsigned i = startIndex; i < endIndex; i++) {
      if (x.Int == emit->immediates[i].Int)
         return i;
   }
   return -1;
}


/**
 * Look for a vec4 slot that already holds all num_components values (in
 * any channel order swizzles). Returns the index of the
 * start of that slot, or -1.
 */
static int
find_immediate_n(const struct svga_ntd_emitter *emit,
                 unsigned num_components,
                 const union svga_ureg_immediate_data *imm,
                 unsigned startIndex,
                 unsigned endIndex)
{
   for (unsigned i = startIndex; i < endIndex; i += 4) {
      int index = find_immediate(emit, imm[0], i, endIndex);

      /* imm[0] is not in any later slot either, so give up. */
      if (index < 0)
         return -1;

      /* Check the rest of the components live in that same vec4. */
      unsigned vecStartIndex = index / 4 * 4;
      unsigned vecEndIndex = MIN2(vecStartIndex + 4, emit->num_immediates);
      bool fail = false;

      for (unsigned j = 1; j < num_components && !fail; j++)
         fail = find_immediate(emit, imm[j], vecStartIndex, vecEndIndex) < 0;

      if (!fail)
         return vecStartIndex;
   }
   return -1;
}


/**
 * As find_immediate_n(), for doubles.
 */
static int
find_immediate_dbl(const struct svga_ntd_emitter *emit,
                   unsigned num_components,
                   const double *imm)
{
   for (unsigned i = 0; i + 4 <= emit->num_immediates; i += 4) {
      bool fail = false;

      for (unsigned j = 0; j < num_components && !fail; j++) {
         bool found = false;

         for (unsigned k = 0; k < 2 && !found; k++)
            found = get_immediate_dbl(emit, i + k * 2) == imm[j];

         fail = !found;
      }
      if (!fail)
         return i;
   }
   return -1;
}


/**
 * Allocate a pool slot for every constant the shader loads.
 *
 * Reads emit->nir directly. The tessellation-control path compiles two
 * clones of the shader into one module and so has to allocate from both
 * before emitting; that stage is not supported yet.
 */
static void
alloc_immediates(struct svga_ntd_emitter *emit)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(emit->nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_tex &&
             nir_instr_as_tex(instr)->op == nir_texop_texture_samples) {
            /* The sample count emit_texture_samples() returns. */
            union svga_ureg_immediate_data imm;

            imm.Int = MAX2(emit->key.tex[nir_instr_as_tex(instr)->
                                         texture_index].num_samples, 1);
            if (find_immediate_n(emit, 1, &imm, 0, emit->num_immediates) < 0)
               alloc_immediate_n(emit, 1, &imm);
            continue;
         }

         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_load_patch_vertices_in) {
            /* The value emit_load_patch_vertices_in() returns. */
            union svga_ureg_immediate_data imm;

            imm.Int = emit->key.tcs.vertices_per_patch;
            if (find_immediate_n(emit, 1, &imm, 0, emit->num_immediates) < 0)
               alloc_immediate_n(emit, 1, &imm);
            continue;
         }

         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

            if ((intr->intrinsic == nir_intrinsic_load_shared ||
                 intr->intrinsic == nir_intrinsic_store_shared ||
                 intr->intrinsic == nir_intrinsic_shared_atomic ||
                 intr->intrinsic == nir_intrinsic_shared_atomic_swap) &&
                nir_intrinsic_base(intr) != 0) {
               /* The base get_shared_offset() adds to the byte offset. */
               union svga_ureg_immediate_data imm;

               imm.Int = nir_intrinsic_base(intr);
               if (find_immediate_n(emit, 1, &imm, 0,
                                    emit->num_immediates) < 0)
                  alloc_immediate_n(emit, 1, &imm);
               continue;
            }

            if ((intr->intrinsic == nir_intrinsic_load_ubo ||
                 intr->intrinsic == nir_intrinsic_load_ubo_vec4) &&
                nir_src_is_const(intr->src[0]) &&
                (emit->constbuf.raw_bufs &
                 (1 << nir_src_as_uint(intr->src[0])))) {
               /* The byte offset, or the base to add in, that
                * emit_load_ubo() uses for a buffer read as a raw view.
                */
               union svga_ureg_immediate_data imm;
               unsigned base = nir_intrinsic_base(intr);

               if (nir_src_is_const(intr->src[1]))
                  imm.Int = (base + nir_src_as_uint(intr->src[1])) * 16;
               else
                  imm.Int = base;

               if ((imm.Int != 0 || nir_src_is_const(intr->src[1])) &&
                   find_immediate_n(emit, 1, &imm, 0,
                                    emit->num_immediates) < 0)
                  alloc_immediate_n(emit, 1, &imm);
               continue;
            }
         }

         if (instr->type != nir_instr_type_load_const)
            continue;

         nir_load_const_instr *load = nir_instr_as_load_const(instr);
         unsigned num_components = load->def.num_components;

         if (load->def.bit_size == 32) {
            union svga_ureg_immediate_data imm[4];

            assert(num_components <= ARRAY_SIZE(imm));
            for (unsigned i = 0; i < num_components; i++)
               imm[i].Uint = load->value[i].u32;

            if (find_immediate_n(emit, num_components, imm, 0,
                                 emit->num_immediates) < 0)
               alloc_immediate_n(emit, num_components, imm);
         } else if (load->def.bit_size == 64) {
            double imm[2];

            assert(num_components <= ARRAY_SIZE(imm));
            for (unsigned i = 0; i < num_components; i++)
               imm[i] = load->value[i].f64;

            if (find_immediate_dbl(emit, num_components, imm) < 0)
               alloc_immediate_dbl_n(emit, num_components, imm);
         } else {
            /* Not implemented: our lowering chain matches nir_to_tgsi's,
             * which leaves only 32- and 64-bit constants (bools become
             * 32-bit ints, mediump is lowered away).
             */
            debug_printf("svga_nir_to_dxbc: load_const bit size %u not "
                         "implemented\n", load->def.bit_size);
            assert(!"svga_nir_to_dxbc: unexpected load_const bit size");
         }
      }
   }
}


/**
 * Allocate the immediates the translator itself needs, then declare the
 * whole pool.
 *
 * Must run after emit_samplers(), which sets num_immediate_indices.
 */
static bool
emit_immediates(struct svga_ntd_emitter *emit)
{
   SVGA_DBG(DEBUG_NIR, "emit_immediates: %u from load_const\n",
            emit->num_immediates);

   /* Constants the expansions of various NIR opcodes need. */
   alloc_immediate_float4(emit, 0.0f, 1.0f, 0.5f, -1.0f);
   alloc_immediate_float4(emit, 16.0f, -16.0f, 0.0f, 0.0f);
   alloc_immediate_int4(emit, 0, 1, 2, -1);

   /* Used by the bitfield and msb opcodes. */
   alloc_immediate_int4(emit, 31, 32, 0, 4);

   /* Byte offsets of the channels of a raw buffer store. */
   alloc_immediate_int4(emit, 4, 8, 12, 0);

   /* Constants for the VS attribute format fixups. These key fields are
    * zero for other stages.
    */
   if (emit->key.vs.attrib_puint_to_snorm)
      alloc_immediate_float4(emit, -2.0f, 2.0f, 3.0f, -1.66666f);

   if (emit->key.vs.attrib_puint_to_uscaled)
      alloc_immediate_float4(emit, 1023.0f, 3.0f, 0.0f, 0.0f);

   if (emit->key.vs.attrib_puint_to_sscaled) {
      alloc_immediate_int4(emit, 22, 12, 2, 0);
      alloc_immediate_int4(emit, 22, 30, 0, 0);
   }

   /* Indices used to flatten dynamic indexing of sampler arrays into a
    * compare chain, so we need the literals 0..n-1.
    */
   unsigned num_imm_vec = (emit->num_immediate_indices + 3) / 4;
   for (unsigned i = 0, j = 0; i < num_imm_vec; i++, j += 4)
      alloc_immediate_int4(emit, j, j + 1, j + 2, j + 3);

   /* The dispatch grid size (gl_NumWorkGroups) has no VGPU10 input
    * register; mirroring the TGSI path's handling of
    * TGSI_SEMANTIC_GRID_SIZE.
    */
   if (emit->unit == MESA_SHADER_COMPUTE &&
       BITSET_TEST(emit->nir->info.system_values_read,
                   SYSTEM_VALUE_NUM_WORKGROUPS)) {
      alloc_immediate_int4(emit, emit->key.cs.grid_size[0],
                           emit->key.cs.grid_size[1],
                           emit->key.cs.grid_size[2], 0);
   }

   /* atomic_counter_inc/post_dec have no explicit value operand -- GLSL
    * always adds/subtracts exactly 1 -- so emit_atomic_counter() needs
    * the literals +1/-1 already in the pool via get_imm1i(), the same
    * way everything else here does.
    */
   if (emit->nir->info.num_abos > 0)
      alloc_immediate_int4(emit, 1, -1, 0, 0);

   double dbl[2] = { 0.0, 1.0 };
   alloc_immediate_dbl_n(emit, 2, dbl);

   if (emit->immediate_overflow) {
      debug_printf("svga_nir_to_dxbc: shader needs more than %u immediate "
                   "constants\n", (unsigned) ARRAY_SIZE(emit->immediates));
      return false;
   }

   /* The buffer is vec4-indexed, so declare whole vec4s. The pool is
    * zeroed, so padding channels read as 0.
    */
   unsigned count = align(emit->num_immediates, 4);
   assert(count <= ARRAY_SIZE(emit->immediates));

   svga_dxbc_emit_immediate_constbuf(emit->module, count, emit->immediates);

   return true;
}


/* Reset counters so a multi-pass shader does not accumulate. */
static void
init_temp_count(struct svga_ntd_emitter *emit)
{
   emit->num_temps = MAX_INTERNAL_TEMPS;
   emit->num_temp_arrays = 0;
   emit->internal_temp_start = 0;
}


static struct svga_ureg_dst
get_temp_dst(struct svga_ntd_emitter *emit)
{
   struct svga_ureg_dst dst =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP, emit->num_temps);
   emit->num_temps++;
   return dst;
}


static struct svga_ureg_dst
get_indexable_temp_dst(struct svga_ntd_emitter *emit)
{
   struct svga_ureg_dst dst =
      svga_new_ureg_dst_array(VGPU10_OPERAND_TYPE_INDEXABLE_TEMP,
                              emit->num_temp_arrays,
                              emit->num_temp_arrays);
   emit->num_temp_arrays++;
   return dst;
}


/**
 * A temp for a value: one a value that ended held, or a new one. Unlike
 * get_temp_dst()'s, it goes back to free_temps when the value ends, see
 * update_live_temps().
 */
static unsigned
take_value_temp(struct svga_ntd_emitter *emit)
{
   if (emit->num_free_temps > 0)
      return emit->free_temps[--emit->num_free_temps];

   return get_temp_dst(emit).Index;
}


/**
 * Take a temp from the window reserved for scratch values needed inside
 * one instruction's expansion. Everything taken is released again once
 * that instruction has been emitted, in emit_block().
 */
static unsigned
get_internal_temp_index(struct svga_ntd_emitter *emit)
{
   assert(emit->internal_temp_count < MAX_INTERNAL_TEMPS);

   return emit->internal_temp_start + emit->internal_temp_count++;
}


static void
free_internal_temp_index(struct svga_ntd_emitter *emit)
{
   emit->internal_temp_count = 0;
}


/**
 * A double occupies two channels of a register, so a write mask over
 * doubles has to be widened into one over channels: component 0 covers
 * .xy, component 1 covers .zw.
 */
static unsigned
get_64bit_writemask(unsigned write_mask)
{
   assert(write_mask <= 0x3);

   return ((write_mask & 1) ? 0x3 : 0) | ((write_mask & 2) ? 0xc : 0);
}


/**
 * Allocate a temp per NIR register. Modern NIR has no nir_register:
 * registers are decl_reg intrinsics whose def lives in SSA index space.
 */
static unsigned
setup_reg_temp(struct svga_ntd_emitter *emit)
{
   nir_function_impl *entry = nir_shader_get_entrypoint(emit->nir);
   unsigned reg_count = entry->ssa_alloc;

   emit->reg_def = CALLOC(reg_count, sizeof(*emit->reg_def));
   emit->reg_len = CALLOC(reg_count, sizeof(*emit->reg_len));
   if (!emit->reg_def || !emit->reg_len)
      return 0;

   nir_foreach_reg_decl(nir_reg, entry) {
      unsigned index = nir_reg->def.index;
      unsigned num_components = nir_intrinsic_num_components(nir_reg);
      unsigned num_array_elems = nir_intrinsic_num_array_elems(nir_reg);
      struct svga_ureg_dst dst;

      assert(index < reg_count);

      unsigned write_mask = BITFIELD_MASK(num_components);

      /* A register that is not an array gets its temp only where it
       * starts to be live, see update_live_temps().
       */
      dst = num_array_elems == 0 ?
         svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP, INVALID_INDEX) :
         get_indexable_temp_dst(emit);

      /* The components of a 64-bit register are doubles, two channels
       * each, so the mask over them has to cover the channels they
       * occupy; see get_64bit_writemask().
       */
      if (nir_intrinsic_bit_size(nir_reg) == 64)
         write_mask = get_64bit_writemask(write_mask);

      dst = svga_ureg_dst_writemask(dst, write_mask);

      emit->reg_len[index] = num_array_elems;
      emit->reg_def[index] = dst;
   }
   return reg_count;
}


static unsigned
setup_var_temp(struct svga_ntd_emitter *emit)
{
   unsigned var_count =
      svga_nir_get_var_list_count(emit->nir, nir_var_shader_temp);

   emit->var_list = CALLOC(var_count, sizeof(*emit->var_list));
   emit->var_def = CALLOC(var_count, sizeof(*emit->var_def));
   emit->var_len = CALLOC(var_count, sizeof(*emit->var_len));
   if (!emit->var_list || !emit->var_def || !emit->var_len)
      return 0;

   unsigned index = 0;

   nir_foreach_variable_with_modes(var, emit->nir, nir_var_shader_temp) {
      unsigned num_components = glsl_get_vector_elements(var->type);
      unsigned var_len = svga_nir_get_var_len(emit->nir, var);
      struct svga_ureg_dst dst;

      assert(index < var_count);

      unsigned write_mask = BITFIELD_MASK(num_components);

      dst = var_len <= 1 ? get_temp_dst(emit) : get_indexable_temp_dst(emit);

      /* As for registers: a double takes two channels. */
      if (glsl_type_is_64bit(glsl_without_array(var->type)))
         write_mask = get_64bit_writemask(write_mask);

      dst = svga_ureg_dst_writemask(dst, write_mask);

      emit->var_len[index] = var_len;
      emit->var_def[index] = dst;
      emit->var_list[index] = var;

      /* Nothing else in this tree assigns nir_variable::index (the
       * nir_index_vars() its doc comment refers to doesn't exist here),
       * so it defaults to 0 for every variable. Claim it ourselves as a
       * dense per-variable key -- get_var_def() below looks a deref's
       * variable back up through it.
       */
      var->index = index;
      index++;
   }
   return var_count;
}


/**
 * The operand a deref's base variable was allocated -- see
 * setup_var_temp(), which stashes the lookup key in nir_variable::index.
 */
static struct svga_ureg_dst
get_var_def(const struct svga_ntd_emitter *emit, const nir_variable *var)
{
   assert(var->index < emit->var_count);
   assert(emit->var_list[var->index] == var);

   return emit->var_def[var->index];
}


static void
free_temporaries(struct svga_ntd_emitter *emit)
{
   FREE(emit->ssa_def);  emit->ssa_def = NULL;
   FREE(emit->reg_def);  emit->reg_def = NULL;
   FREE(emit->reg_len);  emit->reg_len = NULL;
   FREE(emit->var_list); emit->var_list = NULL;
   FREE(emit->var_def);  emit->var_def = NULL;
   FREE(emit->var_len);  emit->var_len = NULL;
   FREE(emit->value);    emit->value = NULL;
   FREE(emit->by_start); emit->by_start = NULL;
   FREE(emit->by_end);   emit->by_end = NULL;
   FREE(emit->free_temps); emit->free_temps = NULL;
}


/**
 * Live ranges.
 *
 * Every instruction gets a position, in the order the shader is
 * emitted, and every value that may need a temp (SSA defs, and
 * registers, whose decl_reg is their def) the range of positions it is
 * live over, so a temp can be given to another value once the one that
 * held it is dead.
 *
 * As svga_nir_to_vgpu9's compute_live_ranges(), and nir_to_tgsi's
 * ntt_live_regs(), the liveness is worked out per block first: what each
 * block reads before writing it (use), what it writes in full (def),
 * and from that, iterated over the CFG to a fixed point, what is live
 * into (live_in) and out of (live_out) each block. A value then is live
 * from the earliest to the latest of its accesses and the starts of the
 * blocks it is live into and the ends of those it is live out of. That
 * takes care of loops: a value read in the next iteration is live out
 * of the end of the loop, through the back edge.
 *
 * nir_metadata_live_defs would not do: it knows nothing of the
 * registers, nor that a value is read where an instruction that folds
 * into its users is used, see mark_use().
 */
struct live_block {
   unsigned start_ip, end_ip;
   BITSET_WORD *use, *def, *live_in, *live_out;
};

struct live_state {
   struct svga_ntd_emitter *emit;
   unsigned ip;

   nir_block *block;           /* the block being walked */

   /* The components of each register written in the block so far: in
    * the block whose index + 1 is written_in[], else none.
    */
   uint8_t *written;
   unsigned *written_in;

   struct live_block *blocks;  /* by block index */
   nir_block **block_list;     /* by block index */
   unsigned num_blocks;
   unsigned words;             /* BITSET_WORDS() of the values */
};


/** An abs, negate or saturate that the instructions near it take in. */
static bool
alu_folds(nir_alu_instr *alu)
{
   if (alu->op == nir_op_fneg || alu->op == nir_op_fabs)
      return nir_legacy_float_mod_folds(alu);
   if (alu->op == nir_op_fsat)
      return nir_legacy_fsat_folds(alu);
   return false;
}


static void
extend_range(struct svga_ntd_emitter *emit, unsigned index, unsigned ip)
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


static bool mark_src_use(nir_src *src, void *data);


/**
 * The value def reads, at the current position. What emits nothing of
 * its own is read where it is used instead: get_src() reads a register
 * through a load_reg, get_alu_src() the source of an abs or negate that
 * folds, get_deref_offset() the index of a deref, and emit_eval_input()
 * the sample or offset of a barycentric.
 */
static void
mark_use(struct live_state *state, nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);

   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      /* Never in a temp, see get_src(). */
      return;
   case nir_instr_type_deref:
      nir_foreach_src(instr, mark_src_use, state);
      return;
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);

      if (alu->op != nir_op_fsat && alu_folds(alu)) {
         mark_use(state, alu->src[0].src.ssa);
         return;
      }
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      switch (intr->intrinsic) {
      case nir_intrinsic_load_reg:
      case nir_intrinsic_load_reg_indirect:
         mark_value(state, intr->src[0].ssa->index, false, false);
         if (intr->intrinsic == nir_intrinsic_load_reg_indirect)
            mark_use(state, intr->src[1].ssa);
         return;
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_barycentric_sample:
      case nir_intrinsic_load_barycentric_centroid:
      case nir_intrinsic_load_barycentric_at_sample:
      case nir_intrinsic_load_barycentric_at_offset:
         nir_foreach_src(instr, mark_src_use, state);
         return;
      default:
         break;
      }
      break;
   }
   default:
      break;
   }

   mark_value(state, def->index, false, false);
}


static bool
mark_src_use(nir_src *src, void *data)
{
   mark_use(data, src->ssa);
   return true;
}


/**
 * Note where an instruction's result goes: a register, or the value of
 * the def it chases to (for a folded fsat, the fsat's).
 */
static void
mark_def(struct live_state *state, nir_instr *instr)
{
   nir_legacy_dest dest;
   unsigned write_mask;
   nir_def *def;

   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      nir_legacy_alu_dest chased;

      if (alu_folds(alu))
         return;

      chased = nir_legacy_chase_alu_dest(&alu->def);
      dest = chased.dest;
      write_mask = chased.write_mask;
      def = &alu->def;
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      if (!nir_intrinsic_infos[intr->intrinsic].has_dest)
         return;

      switch (intr->intrinsic) {
      case nir_intrinsic_decl_reg:
      case nir_intrinsic_load_reg:
      case nir_intrinsic_load_reg_indirect:
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_barycentric_sample:
      case nir_intrinsic_load_barycentric_centroid:
      case nir_intrinsic_load_barycentric_at_sample:
      case nir_intrinsic_load_barycentric_at_offset:
         return;
      default:
         break;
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

   if (instr->type != nir_instr_type_alu) {
      nir_intrinsic_instr *store = nir_store_reg_for_def(def);

      dest = nir_legacy_chase_dest(def);
      write_mask = store ? nir_intrinsic_write_mask(store) :
                           BITFIELD_MASK(def->num_components);
   }

   if (dest.is_ssa) {
      mark_value(state, dest.ssa->index, true, true);
      return;
   }

   /* What the register held is dead once all of it is written, in one
    * write or, as nir_lower_vec_to_regs() leaves a vector, one component
    * at a time. A register that never is would be live from the start of
    * the shader.
    */
   nir_intrinsic_instr *decl = nir_reg_get_decl(dest.reg.handle);
   const unsigned index = dest.reg.handle->index;
   bool kills = false;

   if (dest.reg.indirect) {
      mark_use(state, dest.reg.indirect);
   } else {
      if (state->written_in[index] != state->block->index + 1) {
         state->written_in[index] = state->block->index + 1;
         state->written[index] = 0;
      }
      state->written[index] |= write_mask;
      kills = state->written[index] ==
              BITFIELD_MASK(nir_intrinsic_num_components(decl));
   }
   mark_value(state, index, true, kills);
}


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


static void live_cf_list(struct live_state *state, struct exec_list *list);


static void
live_block(struct live_state *state, nir_block *block)
{
   struct live_block *blk = &state->blocks[block->index];

   state->block = block;
   state->block_list[block->index] = block;
   blk->start_ip = state->ip + 1;

   nir_foreach_instr(instr, block) {
      instr->index = ++state->ip;

      /* The reads come before the write, as r = r + 1 reads r. An
       * abs, negate or saturate that folds is read and written where its
       * neighbour is instead.
       */
      if (!(instr->type == nir_instr_type_alu &&
            alu_folds(nir_instr_as_alu(instr))) &&
          !is_store_reg(instr))
         nir_foreach_src(instr, mark_src_use, state);

      mark_def(state, instr);
   }

   blk->end_ip = MAX2(blk->start_ip, state->ip);
}


/**
 * Each instruction's position is left in its index, for
 * update_live_temps(). The control flow instructions take positions too,
 * ELSE even when there is no else, so that what is live out of a block
 * ends after it, at the IF, ELSE or ENDLOOP.
 */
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
   const struct svga_ntd_emitter *emit = data;
   unsigned ia = *(const unsigned *)a, ib = *(const unsigned *)b;

   return (int)emit->value[ia].start - (int)emit->value[ib].start;
}


static int
compare_end(const void *a, const void *b, void *data)
{
   const struct svga_ntd_emitter *emit = data;
   unsigned ia = *(const unsigned *)a, ib = *(const unsigned *)b;

   return (int)emit->value[ia].end - (int)emit->value[ib].end;
}


/**
 * Work out the live range of every value, and the orders
 * update_live_temps() goes through them in. Runs after setup_reg_temp(), as
 * the arrays it gave indexable temps keep those for the whole shader.
 */
static bool
compute_live_ranges(struct svga_ntd_emitter *emit)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(emit->nir);
   struct live_state state = { .emit = emit };

   nir_metadata_require(impl, nir_metadata_block_index);

   emit->num_values = impl->ssa_alloc;
   emit->value = CALLOC(emit->num_values, sizeof(*emit->value));
   emit->by_start = CALLOC(emit->num_values, sizeof(unsigned));
   emit->by_end = CALLOC(emit->num_values, sizeof(unsigned));
   emit->free_temps = CALLOC(emit->num_values, sizeof(unsigned));
   if (!emit->value || !emit->by_start || !emit->by_end ||
       !emit->free_temps)
      return false;

   for (unsigned i = 0; i < emit->num_values; i++) {
      emit->value[i].start = ~0u;
      emit->value[i].temp = INVALID_INDEX;
   }

   /* The end block, which nir_index_blocks() numbers num_blocks, has no
    * instructions and is left out.
    */
   state.num_blocks = impl->num_blocks;
   state.words = BITSET_WORDS(emit->num_values);
   state.blocks = rzalloc_array(NULL, struct live_block, state.num_blocks);
   if (!state.blocks)
      return false;
   state.block_list = rzalloc_array(state.blocks, nir_block *,
                                    state.num_blocks);
   state.written = rzalloc_array(state.blocks, uint8_t, emit->num_values);
   state.written_in = rzalloc_array(state.blocks, unsigned,
                                    emit->num_values);
   if (!state.block_list || !state.written || !state.written_in) {
      ralloc_free(state.blocks);
      return false;
   }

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
      if (nir_intrinsic_num_array_elems(decl) == 0)
         emit->value[decl->def.index].is_reg = true;
   }

   live_cf_list(&state, &impl->body);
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

   /* An array keeps its indexable temp, so it is in neither list. */
   unsigned num_regs = 0, num_live = 0;

   for (unsigned i = 0; i < emit->num_values; i++) {
      if (emit->value[i].start == ~0u ||
          (emit->reg_len[i] > 0 && !emit->value[i].is_reg))
         continue;
      if (emit->value[i].is_reg)
         emit->by_start[num_regs++] = i;
      emit->by_end[num_live++] = i;
   }

   util_qsort_r(emit->by_start, num_regs, sizeof(unsigned), compare_start,
                emit);
   util_qsort_r(emit->by_end, num_live, sizeof(unsigned), compare_end,
                emit);

   emit->num_by_start = num_regs;
   emit->num_by_end = num_live;
   emit->next_start = 0;
   emit->next_end = 0;
   emit->num_free_temps = 0;
   emit->ip = 0;

   return true;
}


/**
 * Move on to the instruction at position ip, see live_block(): the temps
 * of the values that ended before it are free, and the registers whose
 * range starts by it get one. A value is not freed at its last read but
 * at the instruction after, so an instruction's result never takes the
 * temp of one of its own sources, which an expansion of more than one
 * VGPU10 instruction could still read after writing the result.
 *
 * The control flow instructions have positions in live_cf_list() but go
 * through none of this: what ends or starts at one is caught up with at
 * the next instruction, before anything reads or writes it.
 */
static void
update_live_temps(struct svga_ntd_emitter *emit, unsigned ip)
{
   assert(ip > emit->ip);
   emit->ip = ip;

   while (emit->next_end < emit->num_by_end) {
      unsigned i = emit->by_end[emit->next_end];

      if (emit->value[i].end >= ip)
         break;

      if (emit->value[i].temp != INVALID_INDEX) {
         assert(emit->num_free_temps < emit->num_values);
         emit->free_temps[emit->num_free_temps++] = emit->value[i].temp;
      }
      emit->next_end++;
   }

   while (emit->next_start < emit->num_by_start) {
      unsigned i = emit->by_start[emit->next_start];

      if (emit->value[i].start > ip)
         break;

      assert(emit->value[i].temp == INVALID_INDEX);
      emit->value[i].temp = take_value_temp(emit);
      emit->reg_def[i].Index = emit->value[i].temp;
      emit->next_start++;
   }
}


static bool
emit_temporaries(struct svga_ntd_emitter *emit)
{
   nir_function_impl *entry = nir_shader_get_entrypoint(emit->nir);
   unsigned ssa_count = entry->ssa_alloc;

   emit->ssa_def = CALLOC(ssa_count, sizeof(*emit->ssa_def));
   if (!emit->ssa_def)
      return false;

   init_temp_count(emit);

   unsigned var_count = setup_var_temp(emit);
   unsigned reg_count = setup_reg_temp(emit);

   if (!compute_live_ranges(emit))
      return false;

   SVGA_DBG(DEBUG_NIR,
            "emit_temporaries ssa=%d var=%d reg=%d num_temps=%d arrays=%d\n",
            ssa_count, var_count, reg_count, emit->num_temps,
            emit->num_temp_arrays);

   /* Placeholder count; patched once the body has been walked. */
   svga_dxbc_emit_temp_declaration(emit->module, MAX_INTERNAL_TEMPS);

   /* Indexable temp declarations follow the plain ones: variables first,
    * then registers.
    */
   for (unsigned i = 0; i < var_count; i++) {
      if (emit->var_len[i] > 1)
         svga_dxbc_emit_indexable_temp_declaration(
            emit->module, emit->var_def[i].DimensionIndex, emit->var_len[i]);
   }
   emit->var_count = var_count;

   for (unsigned i = 0; i < reg_count; i++) {
      if (emit->reg_len[i] > 0)
         svga_dxbc_emit_indexable_temp_declaration(
            emit->module, emit->reg_def[i].DimensionIndex, emit->reg_len[i]);
   }

   return true;
}


static VGPU10_RESOURCE_RETURN_TYPE
convert_sampler_return_type(enum glsl_base_type type)
{
   switch (type) {
   case GLSL_TYPE_UINT:  return VGPU10_RETURN_TYPE_UINT;
   case GLSL_TYPE_INT:   return VGPU10_RETURN_TYPE_SINT;
   case GLSL_TYPE_FLOAT: return VGPU10_RETURN_TYPE_FLOAT;
   default:
      debug_printf("svga_nir_to_dxbc: unsupported sampler return type %d\n",
                   type);
      return VGPU10_RETURN_TYPE_FLOAT;
   }
}


static VGPU10_RESOURCE_DIMENSION
convert_sampler_dim(enum glsl_sampler_dim dim, bool is_array, bool is_uav)
{
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
      return is_array ? VGPU10_RESOURCE_DIMENSION_TEXTURE1DARRAY :
                        VGPU10_RESOURCE_DIMENSION_TEXTURE1D;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_EXTERNAL:
      return is_array ? VGPU10_RESOURCE_DIMENSION_TEXTURE2DARRAY :
                        VGPU10_RESOURCE_DIMENSION_TEXTURE2D;
   case GLSL_SAMPLER_DIM_3D:
      return VGPU10_RESOURCE_DIMENSION_TEXTURE3D;
   case GLSL_SAMPLER_DIM_CUBE:
      if (is_uav)
         return VGPU10_RESOURCE_DIMENSION_TEXTURE2DARRAY;
      return is_array ? VGPU10_RESOURCE_DIMENSION_TEXTURECUBEARRAY :
                        VGPU10_RESOURCE_DIMENSION_TEXTURECUBE;
   case GLSL_SAMPLER_DIM_BUF:
      return VGPU10_RESOURCE_DIMENSION_BUFFER;
   case GLSL_SAMPLER_DIM_MS:
      return is_array ? VGPU10_RESOURCE_DIMENSION_TEXTURE2DMSARRAY :
                        VGPU10_RESOURCE_DIMENSION_TEXTURE2DMS;
   default:
      debug_printf("svga_nir_to_dxbc: unsupported sampler dim %d\n", dim);
      return VGPU10_RESOURCE_DIMENSION_TEXTURE2D;
   }
}


static unsigned
get_sampler_index(const struct svga_ntd_emitter *emit, unsigned index)
{
   return emit->key.sampler_state_mapping ?
             emit->key.tex[index].sampler_index : index;
}


/**
 * Declare constant buffers. constbuf 0 holds the shader's own uniforms plus
 * the driver's extra constants; the rest come from UBO variables. A UBO may
 * instead be bound as a raw SRV, per the compile key.
 */
static void
emit_uniforms(struct svga_ntd_emitter *emit)
{
   nir_foreach_variable_with_modes(var, emit->nir, nir_var_mem_ubo) {
      int index = var->data.driver_location;

      if (index == -1)
         continue;  /* optimized out */

      unsigned size = glsl_get_explicit_size(var->interface_type, false);
      int array_size = 1;

      if (glsl_type_is_interface(glsl_without_array(var->type))) {
         /* interface blocks allow arrays of arrays */
         array_size = MAX2(1, glsl_get_aoa_size(var->type));
      }

      for (int i = 0; i < array_size; i++) {
         /* the explicit size is the whole block, even if several NIR
          * variables share it
          */
         unsigned num_consts = DIV_ROUND_UP(size, 16);
         assert(index + i < (int)ARRAY_SIZE(emit->constbuf.num_consts));
         if (emit->constbuf.num_consts[index + i])
            assert(emit->constbuf.num_consts[index + i] == num_consts);
         emit->constbuf.num_consts[index + i] = num_consts;
      }
   }

   emit->constbuf.num_consts[0] =
      emit->nir->num_uniforms + emit->const_offsets->const_count;

   for (unsigned i = 0; i < ARRAY_SIZE(emit->constbuf.num_consts); i++) {
      if (emit->constbuf.num_consts[i] == 0)
         continue;

      SVGA_DBG(DEBUG_NIR, "constbuf[%d] %d\n", i,
               emit->constbuf.num_consts[i]);

      if (emit->constbuf.raw_bufs & (1 << i)) {
         svga_dxbc_emit_rawbuf_declaration(
            emit->module, i + emit->constbuf.raw_buf_srv_start_index);
      }
      else {
         svga_dxbc_emit_constbuf_declaration(emit->module, i,
                                             emit->constbuf.num_consts[i]);
         emit->constbuf.count++;
      }
   }

   /* immediates are needed for index comparison when dynamic indexing into
    * UBOs is flattened
    */
   emit->num_immediate_indices = MAX2(emit->num_immediate_indices,
                                      emit->constbuf.count);
}


/**
 * Declare samplers.
 */
static void
emit_samplers(struct svga_ntd_emitter *emit)
{
   VGPU10_RESOURCE_RETURN_TYPE sampler_return_type[PIPE_MAX_SAMPLERS] = {0};
   VGPU10_RESOURCE_DIMENSION sampler_dim[PIPE_MAX_SAMPLERS] = {0};
   unsigned sampler_num_samples[PIPE_MAX_SAMPLERS] = {0};
   unsigned sampler_declared = 0;
   unsigned resource_declared = 0;

   nir_foreach_variable_with_modes(var, emit->nir, nir_var_uniform) {
      const struct glsl_type *type = glsl_without_array(var->type);

      if (!glsl_type_is_sampler(type) ||
          glsl_get_sampler_result_type(type) == GLSL_TYPE_VOID)
         continue;

      unsigned count = glsl_type_is_array(var->type) ?
                          glsl_get_aoa_size(var->type) : 1;
      unsigned unit = var->data.binding;

      assert(unit + count <= ARRAY_SIZE(emit->sampler.len));
      emit->sampler.len[unit] = count;

      enum glsl_sampler_dim dim = glsl_get_sampler_dim(type);
      VGPU10_RESOURCE_RETURN_TYPE ret_type =
         convert_sampler_return_type(glsl_get_sampler_result_type(type));

      emit->num_immediate_indices = MAX2(emit->num_immediate_indices, count);

      for (unsigned i = 0; i < count; i++, unit++) {
         assert(unit < PIPE_MAX_SAMPLERS);
         sampler_declared |= 1 << get_sampler_index(emit, unit);
         resource_declared |= 1 << unit;
         sampler_dim[unit] =
            convert_sampler_dim(dim, emit->key.tex[unit].is_array, false);
         sampler_return_type[unit] = ret_type;
         sampler_num_samples[unit] = emit->key.tex[unit].num_samples;
      }
   }

   svga_dxbc_emit_sampler_declaration(emit->module, sampler_declared);
   svga_dxbc_emit_resource_declaration(emit->module, resource_declared,
                                       sampler_dim, sampler_return_type,
                                       sampler_num_samples);
}


/**
 * Declare a UAV for each bound shader image. The compile key's
 * emit->key.images[unit].uav_index/return_type fields are populated
 * generically from the bound pipe_image_views by
 * svga_init_shader_key_common(), independent of TGSI vs NIR, so this only
 * needs to walk the NIR image variables to find which units are used and
 * their declared dimension -- matching TGSI's emit_image_declarations().
 */
static void
emit_image_declarations(struct svga_ntd_emitter *emit)
{
   nir_foreach_image_variable(var, emit->nir) {
      const struct glsl_type *type = glsl_without_array(var->type);
      unsigned count = glsl_type_is_array(var->type) ?
                          glsl_get_aoa_size(var->type) : 1;
      unsigned unit = var->data.binding;
      enum glsl_sampler_dim dim = glsl_get_sampler_dim(type);
      VGPU10_RESOURCE_RETURN_TYPE ret_type =
         convert_sampler_return_type(glsl_get_sampler_result_type(type));

      for (unsigned i = 0; i < count; i++, unit++) {
         unsigned uav_index;

         assert(unit < PIPE_MAX_SHADER_IMAGES);
         uav_index = emit->key.images[unit].uav_index;
         assert(uav_index != SVGA3D_INVALID_ID);

         if (emit->uav_declared & (1u << uav_index))
            continue;  /* shares a uav slot with an already-declared unit */

         VGPU10_RESOURCE_DIMENSION res_dim =
            convert_sampler_dim(dim, emit->key.images[unit].is_array, true);

         /* A non-layered view of a 3D texture is still a 3D resource. */
         if (emit->key.images[unit].is_single_layer &&
             emit->key.images[unit].resource_target == PIPE_TEXTURE_3D)
            res_dim = VGPU10_RESOURCE_DIMENSION_TEXTURE3D;

         svga_dxbc_emit_uav_typed_declaration(
            emit->module, uav_index, res_dim, ret_type,
            emit->nir->info.uses_memory_barrier);

         emit->uav_declared |= 1u << uav_index;
      }
   }
}


/**
 * Declare a UAV for each bound shader storage buffer (SSBO), matching
 * TGSI's emit_shader_buf_declarations(). A buffer the driver bound as a raw
 * SRV is declared as one instead, and has no UAV.
 */
static void
emit_shader_buf_declarations(struct svga_ntd_emitter *emit)
{
   uint64_t raw_declared = 0;

   nir_foreach_variable_with_modes(var, emit->nir, nir_var_mem_ssbo) {
      if (var->data.driver_location == -1)
         continue;  /* optimized out */

      /* An array of blocks occupies one buffer per element. */
      unsigned count =
         glsl_type_is_interface(glsl_without_array(var->type)) ?
            MAX2(1, glsl_get_aoa_size(var->type)) : 1;

      for (unsigned i = 0; i < count; i++) {
         unsigned index = var->data.driver_location + i;
         unsigned uav_index;

         assert(index < PIPE_MAX_SHADER_BUFFERS);

         if (emit->ssbo.raw_bufs & (UINT64_C(1) << index)) {
            /* Bound as a raw SRV instead of a UAV. Several variables can
             * share one buffer.
             */
            if (!(raw_declared & (UINT64_C(1) << index)))
               svga_dxbc_emit_rawbuf_declaration(
                  emit->module, index + emit->ssbo.raw_buf_srv_start_index);
            raw_declared |= UINT64_C(1) << index;
            continue;
         }

         uav_index = emit->key.shader_buf_uav_index[index];
         assert(uav_index != SVGA3D_INVALID_ID);

         if (emit->uav_declared & (1u << uav_index))
            continue;

         svga_dxbc_emit_uav_raw_declaration(
            emit->module, uav_index, VGPU10_RESOURCE_DIMENSION_UNKNOWN,
            emit->nir->info.uses_memory_barrier, false);

         emit->uav_declared |= 1u << uav_index;
      }
   }
}


/**
 * Declare a UAV for each GL atomic counter buffer referenced by the
 * shader. Atomic counters never reach the driver as variables -- Mesa's
 * GL state tracker always lowers them to bare
 * nir_intrinsic_atomic_counter_* intrinsics upstream of this file (see
 * gl_nir_lower_atomics()), carrying the buffer binding as
 * nir_intrinsic_base() -- so the body has to be scanned for them instead
 * of walking variables, unlike images/SSBOs. Matches TGSI's
 * emit_atomic_buf_declarations().
 */
static void
emit_atomic_buf_declarations(struct svga_ntd_emitter *emit)
{
   unsigned atomic_bufs_mask = 0;

   nir_foreach_block(block, nir_shader_get_entrypoint(emit->nir)) {
      nir_foreach_instr(instr, block) {
         nir_intrinsic_instr *intr;

         if (instr->type != nir_instr_type_intrinsic)
            continue;

         intr = nir_instr_as_intrinsic(instr);

         switch (intr->intrinsic) {
         case nir_intrinsic_atomic_counter_read:
         case nir_intrinsic_atomic_counter_inc:
         case nir_intrinsic_atomic_counter_pre_dec:
         case nir_intrinsic_atomic_counter_post_dec:
         case nir_intrinsic_atomic_counter_add:
         case nir_intrinsic_atomic_counter_min:
         case nir_intrinsic_atomic_counter_max:
         case nir_intrinsic_atomic_counter_and:
         case nir_intrinsic_atomic_counter_or:
         case nir_intrinsic_atomic_counter_xor:
         case nir_intrinsic_atomic_counter_exchange:
         case nir_intrinsic_atomic_counter_comp_swap:
            assert(nir_intrinsic_base(intr) < PIPE_MAX_HW_ATOMIC_BUFFERS);
            atomic_bufs_mask |= 1u << nir_intrinsic_base(intr);
            break;
         default:
            break;
         }
      }
   }

   while (atomic_bufs_mask) {
      unsigned buf_index = u_bit_scan(&atomic_bufs_mask);
      unsigned uav_index = emit->key.atomic_buf_uav_index[buf_index];

      assert(uav_index != SVGA3D_INVALID_ID);

      if (emit->uav_declared & (1u << uav_index))
         continue;

      svga_dxbc_emit_uav_raw_declaration(
         emit->module, uav_index, VGPU10_RESOURCE_DIMENSION_BUFFER,
         emit->nir->info.uses_memory_barrier, true);

      emit->uav_declared |= 1u << uav_index;
   }
}


static VGPU10_PRIMITIVE
convert_primitive_name(enum mesa_prim prim)
{
   static const VGPU10_PRIMITIVE primType[] = {
      [MESA_PRIM_POINTS]         = VGPU10_PRIMITIVE_POINT,
      [MESA_PRIM_LINES]          = VGPU10_PRIMITIVE_LINE,
      [MESA_PRIM_LINE_LOOP]      = VGPU10_PRIMITIVE_LINE,
      [MESA_PRIM_LINE_STRIP]     = VGPU10_PRIMITIVE_LINE,
      [MESA_PRIM_TRIANGLES]      = VGPU10_PRIMITIVE_TRIANGLE,
      [MESA_PRIM_TRIANGLE_STRIP] = VGPU10_PRIMITIVE_TRIANGLE,
      [MESA_PRIM_TRIANGLE_FAN]   = VGPU10_PRIMITIVE_TRIANGLE,
      [MESA_PRIM_QUADS]          = VGPU10_PRIMITIVE_UNDEFINED,
      [MESA_PRIM_QUAD_STRIP]     = VGPU10_PRIMITIVE_UNDEFINED,
      [MESA_PRIM_POLYGON]        = VGPU10_PRIMITIVE_UNDEFINED,
      [MESA_PRIM_LINES_ADJACENCY]          = VGPU10_PRIMITIVE_LINE_ADJ,
      [MESA_PRIM_LINE_STRIP_ADJACENCY]     = VGPU10_PRIMITIVE_LINE_ADJ,
      [MESA_PRIM_TRIANGLES_ADJACENCY]      = VGPU10_PRIMITIVE_TRIANGLE_ADJ,
      [MESA_PRIM_TRIANGLE_STRIP_ADJACENCY] = VGPU10_PRIMITIVE_TRIANGLE_ADJ,
   };

   if (prim >= ARRAY_SIZE(primType)) {
      debug_printf("svga_nir_to_dxbc: unsupported GS input primitive %d\n",
                   prim);
      return VGPU10_PRIMITIVE_UNDEFINED;
   }
   return primType[prim];
}


/**
 * Shader-global properties: GS input primitive/vertex-count/instance-count,
 * the compute shader thread group size, or the fragment shader's early
 * depth and stencil test.
 */
static void
emit_properties(struct svga_ntd_emitter *emit)
{
   if (emit->unit == MESA_SHADER_TESS_EVAL) {
      emit->tes.prim_mode = emit->shader_info->tes.prim_mode;
      svga_dxbc_emit_domain_shader_declarations(
         emit->module, emit->key.tes.vertices_per_patch, emit->tes.prim_mode);
      return;
   }

   struct nir_shader *nir = emit->nir;

   if (emit->unit == MESA_SHADER_GEOMETRY) {
      VGPU10_PRIMITIVE prim =
         convert_primitive_name(nir->info.gs.input_primitive);

      svga_dxbc_emit_gs_property(emit->module, prim,
                                 nir->info.gs.vertices_out,
                                 nir->info.gs.invocations);
   } else if (emit->unit == MESA_SHADER_FRAGMENT) {
      if (nir->info.fs.early_fragment_tests)
         svga_dxbc_set_force_early_depth_stencil(emit->module);
   } else if (emit->unit == MESA_SHADER_COMPUTE) {
      svga_dxbc_emit_cs_thread_group_decl(
         emit->module,
         MAX2(nir->info.workgroup_size[0], 1),
         MAX2(nir->info.workgroup_size[1], 1),
         MAX2(nir->info.workgroup_size[2], 1));
   }
}


/*
 * --------------------------------------------------------------------------
 * Input declarations
 * --------------------------------------------------------------------------
 */

/* defined with the output declarations below */
static SVGA3dDXSignatureSemanticName
map_semantic_name_to_sgn_name(VGPU10_SYSTEM_NAME semantic_name);
static VGPU10_SYSTEM_NAME
convert_varying_semantic_name(gl_varying_slot name);
static void
emit_gs_sysval_declarations(struct svga_ntd_emitter *emit);

static void
emit_tcs_sysval_declarations(struct svga_ntd_emitter *emit);

static void
emit_tes_sysval_declarations(struct svga_ntd_emitter *emit);

static void
emit_cs_sysval_declarations(struct svga_ntd_emitter *emit);


struct input_sysval_map {
   gl_system_value value;
   VGPU10_OPERAND_TYPE type;
   VGPU10_OPCODE_TYPE opcodeType;
   VGPU10_SYSTEM_NAME name;
};


/**
 * Declare the system-value inputs the shader reads. These occupy input
 * registers after the mapped varyings, so they start at input_map_max.
 */
static void
emit_sysval_declarations(struct svga_ntd_emitter *emit)
{
   struct nir_shader *nir = emit->nir;
   unsigned index = emit->linkage.input_map_max;

   static const struct input_sysval_map input_sysval[] = {
      {SYSTEM_VALUE_VERTEX_ID_ZERO_BASE, VGPU10_OPERAND_TYPE_INPUT,
       VGPU10_OPCODE_DCL_INPUT_SIV, VGPU10_NAME_VERTEX_ID},
      {SYSTEM_VALUE_INSTANCE_ID, VGPU10_OPERAND_TYPE_INPUT,
       VGPU10_OPCODE_DCL_INPUT_SIV, VGPU10_NAME_INSTANCE_ID},
      {SYSTEM_VALUE_SAMPLE_ID, VGPU10_OPERAND_TYPE_INPUT,
       VGPU10_OPCODE_DCL_INPUT_PS_SIV, VGPU10_NAME_SAMPLE_INDEX},
      {SYSTEM_VALUE_SAMPLE_MASK_IN, VGPU10_OPERAND_TYPE_INPUT_COVERAGE_MASK,
       VGPU10_OPCODE_DCL_INPUT, VGPU10_NAME_UNDEFINED},
   };

   for (unsigned i = 0; i < ARRAY_SIZE(input_sysval); i++) {
      gl_system_value sv = input_sysval[i].value;
      VGPU10_SYSTEM_NAME sv_name = input_sysval[i].name;

      if (!BITSET_TEST(nir->info.system_values_read, sv))
         continue;

      assert(sv < ARRAY_SIZE(emit->sysval_indices));
      emit->sysval_indices[sv] = index++;

      if (sv == SYSTEM_VALUE_SAMPLE_MASK_IN) {
         /* Coverage mask is not register-mapped: 0D, single component. */
         svga_dxbc_emit_input_declaration(
            emit->module,
            input_sysval[i].opcodeType,
            VGPU10_OPERAND_TYPE_INPUT_COVERAGE_MASK,
            VGPU10_OPERAND_INDEX_0D,
            emit->sysval_indices[sv], 1,
            sv_name,
            VGPU10_OPERAND_1_COMPONENT,
            VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
            0, VGPU10_INTERPOLATION_CONSTANT,
            1, false, true,
            SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED);
      }
      else {
         svga_dxbc_emit_input_declaration(
            emit->module,
            input_sysval[i].opcodeType,
            VGPU10_OPERAND_TYPE_INPUT,
            VGPU10_OPERAND_INDEX_1D,
            emit->sysval_indices[sv], 1,
            sv_name,
            VGPU10_OPERAND_4_COMPONENT,
            VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
            VGPU10_OPERAND_4_COMPONENT_MASK_X,
            VGPU10_INTERPOLATION_CONSTANT,
            1, false, true,
            map_semantic_name_to_sgn_name(sv_name));
      }
   }

   if (emit->unit == MESA_SHADER_GEOMETRY)
      emit_gs_sysval_declarations(emit);
   else if (emit->unit == MESA_SHADER_TESS_CTRL)
      emit_tcs_sysval_declarations(emit);
   else if (emit->unit == MESA_SHADER_TESS_EVAL)
      emit_tes_sysval_declarations(emit);
   else if (emit->unit == MESA_SHADER_COMPUTE)
      emit_cs_sysval_declarations(emit);
}


static void
emit_vs_input_declarations(struct svga_ntd_emitter *emit)
{
   const struct svga_shader_info *shader_info = emit->shader_info;
   struct shader_linkage *linkage = &emit->linkage;
   const SVGA3dDXSignatureSemanticName undefined =
      SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED;

   nir_foreach_shader_in_variable(var, emit->nir) {
      unsigned index = var->data.driver_location;

      if (shader_info->input_usage_mask[index] == 0)
         continue;  /* input not actually used */

      unsigned var_len = svga_nir_get_var_len(emit->nir, var);
      bool need_index_range =
         emit->nir->info.inputs_read_indirectly && (var_len > 1);

      svga_dxbc_emit_input_declaration(emit->module,
                                       VGPU10_OPCODE_DCL_INPUT,
                                       VGPU10_OPERAND_TYPE_INPUT,
                                       VGPU10_OPERAND_INDEX_1D,
                                       linkage->input_map[index], 1,
                                       VGPU10_NAME_UNDEFINED,
                                       VGPU10_OPERAND_4_COMPONENT,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
                                       VGPU10_INTERPOLATION_UNDEFINED,
                                       var_len, need_index_range, true,
                                       undefined);
   }
}


/**
 * Map a NIR interpolation qualifier to the VGPU10 interpolation mode.
 */
static VGPU10_INTERPOLATION_MODE
translate_interpolation(const struct svga_ntd_emitter *emit,
                        nir_variable *var)
{
   enum glsl_interp_mode interp = var->data.interpolation;

   /* Colors default to the rasterizer's flatshade state. */
   if (interp == INTERP_MODE_NONE &&
       (var->data.location == VARYING_SLOT_COL0 ||
        var->data.location == VARYING_SLOT_COL1 ||
        var->data.location == VARYING_SLOT_BFC0 ||
        var->data.location == VARYING_SLOT_BFC1)) {
      interp = emit->key.fs.flatshade ? INTERP_MODE_FLAT : INTERP_MODE_SMOOTH;
   }

   if (var->data.location == VARYING_SLOT_POS)
      interp = INTERP_MODE_NOPERSPECTIVE;

   switch (interp) {
   case INTERP_MODE_FLAT:
      return VGPU10_INTERPOLATION_CONSTANT;
   case INTERP_MODE_NOPERSPECTIVE:
      if (var->data.centroid)
         return VGPU10_INTERPOLATION_LINEAR_NOPERSPECTIVE_CENTROID;
      if (var->data.sample && emit->version >= 41)
         return VGPU10_INTERPOLATION_LINEAR_NOPERSPECTIVE_SAMPLE;
      return VGPU10_INTERPOLATION_LINEAR_NOPERSPECTIVE;
   case INTERP_MODE_NONE:
   case INTERP_MODE_SMOOTH:
      if (var->data.centroid)
         return VGPU10_INTERPOLATION_LINEAR_CENTROID;
      if (var->data.sample && emit->version >= 41)
         return VGPU10_INTERPOLATION_LINEAR_SAMPLE;
      return VGPU10_INTERPOLATION_LINEAR;
   default:
      assert(!"Unexpected interpolation mode");
      return VGPU10_INTERPOLATION_CONSTANT;
   }
}


static void
emit_fs_input_declarations(struct svga_ntd_emitter *emit)
{
   const struct svga_shader_info *shader_info = emit->shader_info;
   struct shader_linkage *linkage = &emit->linkage;
   unsigned input_mask = 0;

   nir_foreach_shader_in_variable(var, emit->nir) {
      unsigned index = var->data.driver_location;
      unsigned var_len = svga_nir_get_var_len(emit->nir, var);

      if (shader_info->input_usage_mask[index] == 0) {
         continue;  /* input not actually used */
      }

      /* Inputs may share a register when their location_frac differ; the
       * combined mask is already in shader_info, so declare once.
       */
      if (input_mask & (1 << index)) {
         continue;
      }
      input_mask |= (1 << index);

      VGPU10_OPCODE_TYPE type;
      VGPU10_INTERPOLATION_MODE interpolationMode;
      unsigned mask = VGPU10_OPERAND_4_COMPONENT_MASK_ALL;
      VGPU10_SYSTEM_NAME semantic_name = convert_varying_semantic_name(
         shader_info->input_semantic_name[index]);

      switch (semantic_name) {
      case VGPU10_NAME_POSITION:
         type = VGPU10_OPCODE_DCL_INPUT_PS_SGV;
         interpolationMode = VGPU10_INTERPOLATION_LINEAR;
         /* The device gives w, but GLSL wants 1/w. Reads of the register
          * are redirected to a temp, see emit_fragcoord_setup().
          */
         if (shader_info->input_usage_mask[index] &
             VGPU10_OPERAND_4_COMPONENT_MASK_W)
            emit->fs.fragcoord_input_index = linkage->input_map[index];
         break;
      case VGPU10_NAME_IS_FRONT_FACE:
      case VGPU10_NAME_PRIMITIVE_ID:
      case VGPU10_NAME_SAMPLE_INDEX:
         type = VGPU10_OPCODE_DCL_INPUT_PS_SGV;
         interpolationMode = VGPU10_INTERPOLATION_CONSTANT;
         break;
      case VGPU10_NAME_RENDER_TARGET_ARRAY_INDEX:
         if (emit->key.fs.layer_to_zero) {
            /* The previous stage does not write the layer, so reading it
             * gives 0 rather than whatever the device has in the register.
             * Nothing to declare; reads are replaced, see
             * substitute_fs_input().
             */
            emit->fs.layer_input_index = linkage->input_map[index];
            continue;
         }
         FALLTHROUGH;
      case VGPU10_NAME_VIEWPORT_ARRAY_INDEX:
         type = VGPU10_OPCODE_DCL_INPUT_PS_SGV;
         interpolationMode = VGPU10_INTERPOLATION_CONSTANT;
         mask = VGPU10_OPERAND_4_COMPONENT_MASK_X;
         break;
      default:
         type = VGPU10_OPCODE_DCL_INPUT_PS;
         semantic_name = VGPU10_NAME_UNDEFINED;
         interpolationMode = translate_interpolation(emit, var);

         mask = shader_info->input_usage_mask[index];

         /* Keyed by input register, which is what reads of the input
          * see after set_ureg_src_index(), not by driver_location.
          */
         for (unsigned j = 0; j < var_len; j++) {
            unsigned reg = 1u << linkage->input_map[index + j];

            switch (interpolationMode) {
            case VGPU10_INTERPOLATION_CONSTANT:
               emit->fs.interp.flat |= reg;
               break;
            case VGPU10_INTERPOLATION_LINEAR_NOPERSPECTIVE_CENTROID:
            case VGPU10_INTERPOLATION_LINEAR_CENTROID:
               emit->fs.interp.centroid |= reg;
               break;
            default:
               break;
            }
         }
         break;
      }

      bool need_index_range =
         emit->nir->info.inputs_read_indirectly && (var_len > 1);
      const SVGA3dDXSignatureSemanticName sgn_name =
         map_semantic_name_to_sgn_name(semantic_name);

      svga_dxbc_emit_input_declaration(emit->module, type,
                                       VGPU10_OPERAND_TYPE_INPUT,
                                       VGPU10_OPERAND_INDEX_1D,
                                       linkage->input_map[index], 1,
                                       semantic_name,
                                       VGPU10_OPERAND_4_COMPONENT,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
                                       mask, interpolationMode,
                                       var_len, need_index_range, true,
                                       sgn_name);
   }
}


static void
emit_gs_sysval_declarations(struct svga_ntd_emitter *emit)
{
   struct nir_shader *nir = emit->nir;
   const SVGA3dDXSignatureSemanticName undefined =
      SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED;

   static const struct input_sysval_map gs_input_sysval[] = {
      { .value = SYSTEM_VALUE_INVOCATION_ID,
        .type = VGPU10_OPERAND_TYPE_INPUT_GS_INSTANCE_ID,
        .opcodeType = VGPU10_OPCODE_DCL_INPUT,
        .name = VGPU10_NAME_UNDEFINED },
      { .value = SYSTEM_VALUE_PRIMITIVE_ID,
        .type = VGPU10_OPERAND_TYPE_INPUT_PRIMITIVEID,
        .opcodeType = VGPU10_OPCODE_DCL_INPUT,
        .name = VGPU10_NAME_UNDEFINED },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(gs_input_sysval); i++) {
      gl_system_value sv = gs_input_sysval[i].value;

      if (!BITSET_TEST(nir->info.system_values_read, sv))
         continue;

      assert(sv < ARRAY_SIZE(emit->sysval_indices));
      emit->sysval_indices[sv] = 0;

      svga_dxbc_emit_input_declaration(emit->module,
                                       gs_input_sysval[i].opcodeType,
                                       gs_input_sysval[i].type,
                                       VGPU10_OPERAND_INDEX_0D,
                                       emit->sysval_indices[sv], 1,
                                       gs_input_sysval[i].name,
                                       VGPU10_OPERAND_0_COMPONENT,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
                                       0, VGPU10_INTERPOLATION_CONSTANT,
                                       1, false, true, undefined);
   }
}


/**
 * Declare the primitive id input of a hull or domain shader.
 */
static void
emit_primitive_id_declaration(struct svga_ntd_emitter *emit)
{
   emit->sysval_indices[SYSTEM_VALUE_PRIMITIVE_ID] = 0;
   svga_dxbc_emit_input_declaration(emit->module, VGPU10_OPCODE_DCL_INPUT,
                                    VGPU10_OPERAND_TYPE_INPUT_PRIMITIVEID,
                                    VGPU10_OPERAND_INDEX_0D,
                                    0, 1, VGPU10_NAME_UNDEFINED,
                                    VGPU10_OPERAND_0_COMPONENT,
                                    VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
                                    0, VGPU10_INTERPOLATION_UNDEFINED,
                                    1, false, true,
                                    map_semantic_name_to_sgn_name(
                                       VGPU10_NAME_PRIMITIVE_ID));
}


static void
emit_tcs_sysval_declarations(struct svga_ntd_emitter *emit)
{
   struct nir_shader *nir = emit->nir;
   const SVGA3dDXSignatureSemanticName undefined =
      SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED;

   /* Only the control point phase runs per control point, so only it has
    * an invocation id. The fork phase reads a constant 0 instead, see
    * emit_load_sysval().
    */
   if (emit->tcs.control_point_phase) {
      VGPU10_OPERAND_TYPE cp_id = VGPU10_OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID;

      assert(emit->version >= 50);

      emit->sysval_indices[SYSTEM_VALUE_INVOCATION_ID] = 0;
      svga_dxbc_emit_input_declaration(emit->module, VGPU10_OPCODE_DCL_INPUT,
                                       cp_id, VGPU10_OPERAND_INDEX_0D,
                                       0, 1, VGPU10_NAME_UNDEFINED,
                                       VGPU10_OPERAND_0_COMPONENT,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
                                       0, VGPU10_INTERPOLATION_CONSTANT,
                                       1, false, true, undefined);
   }

   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID))
      emit_primitive_id_declaration(emit);
}


/**
 * Domain shader system values: the point in the tessellator's domain
 * being evaluated, and the patch's primitive id.
 */
static void
emit_tes_sysval_declarations(struct svga_ntd_emitter *emit)
{
   struct nir_shader *nir = emit->nir;

   assert(emit->version >= 50);

   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_TESS_COORD)) {
      /* Triangles use all of x, y and z (barycentric), quads and isolines
       * only x and y.
       */
      unsigned usage_mask = emit->tes.prim_mode == MESA_PRIM_TRIANGLES
         ? VGPU10_OPERAND_4_COMPONENT_MASK_XYZ
         : VGPU10_OPERAND_4_COMPONENT_MASK_XY;

      emit->sysval_indices[SYSTEM_VALUE_TESS_COORD] = 0;
      svga_dxbc_emit_input_declaration(emit->module, VGPU10_OPCODE_DCL_INPUT,
         VGPU10_OPERAND_TYPE_INPUT_DOMAIN_POINT, VGPU10_OPERAND_INDEX_0D,
         0, 1, VGPU10_NAME_UNDEFINED, VGPU10_OPERAND_4_COMPONENT,
         VGPU10_OPERAND_4_COMPONENT_MASK_MODE, usage_mask,
         VGPU10_INTERPOLATION_UNDEFINED, 1, false, true,
         SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED);
   }

   if (BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID))
      emit_primitive_id_declaration(emit);
}


/**
 * Compute shader thread/group id declarations. These are fixed-function
 * registers with no backing index (VGPU10_OPERAND_INDEX_0D), matching
 * TGSI_SEMANTIC_THREAD_ID/BLOCK_ID in svga_tgsi_vgpu10.c.
 * To Verify: flattened index (gl_LocalInvocationIndex)?
 */
static void
emit_cs_sysval_declarations(struct svga_ntd_emitter *emit)
{
   struct nir_shader *nir = emit->nir;
   const SVGA3dDXSignatureSemanticName undefined =
      SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED;
   const VGPU10_OPERAND_TYPE thread_id_in_group =
      VGPU10_OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP;
   const VGPU10_OPERAND_TYPE thread_group_id =
      VGPU10_OPERAND_TYPE_INPUT_THREAD_GROUP_ID;

   if (BITSET_TEST(nir->info.system_values_read,
                   SYSTEM_VALUE_LOCAL_INVOCATION_ID)) {
      emit->sysval_indices[SYSTEM_VALUE_LOCAL_INVOCATION_ID] = 0;
      svga_dxbc_emit_input_declaration(emit->module, VGPU10_OPCODE_DCL_INPUT,
                                       thread_id_in_group,
                                       VGPU10_OPERAND_INDEX_0D,
                                       0, 1, VGPU10_NAME_UNDEFINED,
                                       VGPU10_OPERAND_4_COMPONENT,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
                                       VGPU10_INTERPOLATION_UNDEFINED,
                                       1, false, true, undefined);
   }

   if (BITSET_TEST(nir->info.system_values_read,
                   SYSTEM_VALUE_WORKGROUP_ID)) {
      emit->sysval_indices[SYSTEM_VALUE_WORKGROUP_ID] = 0;
      svga_dxbc_emit_input_declaration(emit->module, VGPU10_OPCODE_DCL_INPUT,
                                       thread_group_id,
                                       VGPU10_OPERAND_INDEX_0D,
                                       0, 1, VGPU10_NAME_UNDEFINED,
                                       VGPU10_OPERAND_4_COMPONENT,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
                                       VGPU10_INTERPOLATION_UNDEFINED,
                                       1, false, true, undefined);
   }

   if (BITSET_TEST(nir->info.system_values_read,
                   SYSTEM_VALUE_LOCAL_INVOCATION_INDEX)) {
      emit->sysval_indices[SYSTEM_VALUE_LOCAL_INVOCATION_INDEX] = 0;
      svga_dxbc_emit_input_declaration(
         emit->module, VGPU10_OPCODE_DCL_INPUT,
         VGPU10_OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP_FLATTENED,
         VGPU10_OPERAND_INDEX_0D,
         0, 1, VGPU10_NAME_UNDEFINED,
         VGPU10_OPERAND_1_COMPONENT,
         VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
         0, VGPU10_INTERPOLATION_CONSTANT,
         1, false, true, undefined);
   }
}


/**
 * GS input declarations
 */
static void
emit_gs_input_declarations(struct svga_ntd_emitter *emit)
{
   const struct svga_shader_info *shader_info = emit->shader_info;
   struct shader_linkage *linkage = &emit->linkage;
   unsigned input_size = emit->nir->info.gs.vertices_in;
   unsigned input_mask = 0;

   nir_foreach_shader_in_variable(var, emit->nir) {
      unsigned index = var->data.driver_location;

      if (shader_info->input_usage_mask[index] == 0)
         continue;  /* input not actually used */

      if (input_mask & (1 << index))
         continue;  /* register already declared */
      input_mask |= (1 << index);

      VGPU10_OPCODE_TYPE opcodeType = VGPU10_OPCODE_DCL_INPUT;
      VGPU10_OPERAND_TYPE operandType = VGPU10_OPERAND_TYPE_INPUT;
      VGPU10_OPERAND_NUM_COMPONENTS numComp = VGPU10_OPERAND_4_COMPONENT;
      VGPU10_OPERAND_INDEX_DIMENSION dim = VGPU10_OPERAND_INDEX_2D;

      VGPU10_SYSTEM_NAME semantic_name = convert_varying_semantic_name(
         shader_info->input_semantic_name[index]);

      if (semantic_name == VGPU10_NAME_POSITION) {
         opcodeType = VGPU10_OPCODE_DCL_INPUT_SIV;
      }
      else if (semantic_name == VGPU10_NAME_PRIMITIVE_ID) {
         /* PrimitiveID reaches us as a system value, not an input
          * variable, so this should be unreachable.
          */
         debug_printf("svga_nir_to_dxbc: unexpected PrimitiveID GS input\n");
         continue;
      }
      else if (semantic_name == VGPU10_NAME_CLIP_DISTANCE) {
         semantic_name = VGPU10_NAME_UNDEFINED;
      }

      unsigned var_len = svga_nir_get_var_len(emit->nir, var);
      bool need_index_range =
         emit->nir->info.inputs_read_indirectly && (var_len > 1);
      const SVGA3dDXSignatureSemanticName sgn_name =
         map_semantic_name_to_sgn_name(semantic_name);

      svga_dxbc_emit_input_declaration(emit->module, opcodeType, operandType,
                                       dim,
                                       linkage->input_map[index],
                                       input_size,
                                       semantic_name,
                                       numComp,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
                                       VGPU10_INTERPOLATION_UNDEFINED,
                                       var_len, need_index_range, true,
                                       sgn_name);
   }
}


/**
 * Control point inputs of a hull shader. They are two dimensional, the
 * outer index being the control point and the size the patch vertex count.
 * The control point phase reads them from the v registers; in the fork
 * phase they are only reachable through the vicp registers instead.
 */
static void
emit_tcs_input_declarations(struct svga_ntd_emitter *emit)
{
   const struct svga_shader_info *shader_info = emit->shader_info;
   unsigned size = emit->key.tcs.vertices_per_patch;
   unsigned input_mask = 0;

   /* The signature is declared once: by the control point phase, unless
    * that was skipped, when the fork phase does it.
    */
   bool add_signature = emit->tcs.control_point_phase ||
                        emit->tcs.fork_phase_add_signature;

   VGPU10_OPERAND_TYPE operand_type = emit->tcs.control_point_phase
      ? VGPU10_OPERAND_TYPE_INPUT : VGPU10_OPERAND_TYPE_INPUT_CONTROL_POINT;

   nir_foreach_shader_in_variable(var, emit->nir) {
      unsigned i = var->data.driver_location;
      unsigned usage_mask = shader_info->input_usage_mask[i];
      unsigned index = emit->linkage.input_map[i];
      VGPU10_SYSTEM_NAME semantic_name =
         convert_varying_semantic_name(shader_info->input_semantic_name[i]);
      SVGA3dDXSignatureSemanticName sgn_name =
         map_semantic_name_to_sgn_name(semantic_name);

      /* Several input variables may share a driver_location as long as
       * their location_frac do not overlap; the combined usage mask is
       * already computed by svga_nir_scan_shader(). So only declare the
       * register once.
       */
      if (input_mask & (1 << i))
         continue;
      input_mask |= (1 << i);

      if (usage_mask == 0)
         continue;  /* register is not actually used */

      if (semantic_name == VGPU10_NAME_CLIP_DISTANCE) {
         /* The shadow copy is what gets read, so the signature entry is
          * left undefined.
          */
         sgn_name = SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED;
      }

      unsigned var_len = svga_nir_get_var_len(emit->nir, var);
      bool need_index_range =
         emit->nir->info.inputs_read_indirectly && (var_len > 1);

      svga_dxbc_emit_input_declaration(emit->module, VGPU10_OPCODE_DCL_INPUT,
                                       operand_type,
                                       VGPU10_OPERAND_INDEX_2D,
                                       index, size, VGPU10_NAME_UNDEFINED,
                                       VGPU10_OPERAND_4_COMPONENT,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
                                       VGPU10_INTERPOLATION_UNDEFINED,
                                       var_len, need_index_range,
                                       add_signature, sgn_name);
   }
}


/**
 * Declare one tess factor input of a domain shader. As on the hull shader
 * side the device names them by their role, and passes each in the .x of
 * a patch constant register of its own.
 */
static void
emit_tes_tessfactor_declaration(struct svga_ntd_emitter *emit, unsigned index,
                                VGPU10_SYSTEM_NAME name,
                                SVGA3dDXSignatureSemanticName sgn_name)
{
   assert(emit->version >= 50);
   assert(name >= VGPU10_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR &&
          name <= VGPU10_NAME_FINAL_LINE_DENSITY_TESSFACTOR);

   svga_dxbc_emit_input_declaration(emit->module,
                                    VGPU10_OPCODE_DCL_INPUT_SIV,
                                    VGPU10_OPERAND_TYPE_INPUT_PATCH_CONSTANT,
                                    VGPU10_OPERAND_INDEX_1D,
                                    index, 1, name,
                                    VGPU10_OPERAND_4_COMPONENT,
                                    VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
                                    VGPU10_OPERAND_4_COMPONENT_MASK_X,
                                    VGPU10_INTERPOLATION_UNDEFINED,
                                    1, false, true, sgn_name);
}


/**
 * Declare the tess factors the hull shader passes on. They follow its
 * other outputs, starting at the register the compile key records, the
 * outer levels first and then the inner ones. The domain says how many of
 * each there are, and records where they start for
 * emit_tes_tessfactor_setup().
 */
static void
emit_tes_tessfactor_input_declarations(struct svga_ntd_emitter *emit)
{
   unsigned index = emit->key.tes.tessfactor_index;
   unsigned outer_count, inner_count;
   VGPU10_SYSTEM_NAME outer_name, inner_name;
   SVGA3dDXSignatureSemanticName outer_sgn, inner_sgn;

   switch (emit->tes.prim_mode) {
   case MESA_PRIM_QUADS:
      outer_count = 4;
      outer_name = VGPU10_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR;
      outer_sgn =
         SVGADX_SIGNATURE_SEMANTIC_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR;
      inner_count = 2;
      inner_name = VGPU10_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR;
      inner_sgn =
         SVGADX_SIGNATURE_SEMANTIC_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR;
      break;
   case MESA_PRIM_TRIANGLES:
      outer_count = 3;
      outer_name = VGPU10_NAME_FINAL_TRI_U_EQ_0_EDGE_TESSFACTOR;
      outer_sgn =
         SVGADX_SIGNATURE_SEMANTIC_NAME_FINAL_TRI_U_EQ_0_EDGE_TESSFACTOR;
      inner_count = 1;
      inner_name = VGPU10_NAME_FINAL_TRI_INSIDE_TESSFACTOR;
      inner_sgn = SVGADX_SIGNATURE_SEMANTIC_NAME_FINAL_TRI_INSIDE_TESSFACTOR;
      break;
   case MESA_PRIM_LINES:
      /* Isolines have no inner levels. */
      outer_count = 2;
      outer_name = VGPU10_NAME_FINAL_LINE_DETAIL_TESSFACTOR;
      outer_sgn = SVGADX_SIGNATURE_SEMANTIC_NAME_FINAL_LINE_DETAIL_TESSFACTOR;
      inner_count = 0;
      inner_name = VGPU10_NAME_UNDEFINED;
      inner_sgn = SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED;
      break;
   default:
      debug_printf("svga_nir_to_dxbc: unsupported tessellation primitive "
                   "%d\n", emit->tes.prim_mode);
      return;
   }

   if (emit->key.tes.need_tessouter) {
      emit->tes.outer.in_index = index;
      for (unsigned i = 0; i < outer_count; i++)
         emit_tes_tessfactor_declaration(emit, index++, outer_name + i,
                                         outer_sgn + i);
   }

   if (emit->key.tes.need_tessinner) {
      emit->tes.inner.in_index = index;
      for (unsigned i = 0; i < inner_count; i++)
         emit_tes_tessfactor_declaration(emit, index++, inner_name + i,
                                         inner_sgn + i);
   }
}


/**
 * Declare the domain shader's inputs. The control point inputs are 2D,
 * one per input control point, and the per-patch ones 1D. The tess levels
 * are not variables of their own as far as the device is concerned, see
 * emit_tes_tessfactor_input_declarations().
 */
static void
emit_tes_input_declarations(struct svga_ntd_emitter *emit)
{
   const struct svga_shader_info *shader_info = emit->shader_info;
   const struct svga_shader_info *prev_info = emit->prev_info;
   unsigned size = emit->key.tes.vertices_per_patch;
   uint64_t input_mask = 0;

   nir_foreach_shader_in_variable(var, emit->nir) {
      unsigned i = var->data.driver_location;
      unsigned slot = shader_info->input_semantic_name[i];
      unsigned usage_mask = shader_info->input_usage_mask[i];
      unsigned index = emit->linkage.input_map[i];

      if (slot == VARYING_SLOT_TESS_LEVEL_OUTER ||
          slot == VARYING_SLOT_TESS_LEVEL_INNER)
         continue;

      /* Several input variables may share a driver_location as long as
       * their location_frac do not overlap; the combined usage mask is
       * already computed by svga_nir_scan_shader(). So only declare the
       * register once.
       */
      if (input_mask & BITFIELD64_BIT(i))
         continue;
      input_mask |= BITFIELD64_BIT(i);

      if (usage_mask == 0)
         continue;  /* register is not actually used */

      unsigned var_len = svga_nir_get_var_len(emit->nir, var);
      bool indirect = var->data.patch
         ? emit->nir->info.patch_inputs_read_indirectly
         : emit->nir->info.inputs_read_indirectly;
      bool need_index_range = indirect && (var_len > 1);

      svga_dxbc_emit_input_declaration(emit->module, VGPU10_OPCODE_DCL_INPUT,
         var->data.patch ? VGPU10_OPERAND_TYPE_INPUT_PATCH_CONSTANT
                         : VGPU10_OPERAND_TYPE_INPUT_CONTROL_POINT,
         var->data.patch ? VGPU10_OPERAND_INDEX_1D : VGPU10_OPERAND_INDEX_2D,
         index, var->data.patch ? 1 : size, VGPU10_NAME_UNDEFINED,
         VGPU10_OPERAND_4_COMPONENT,
         VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
         VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
         VGPU10_INTERPOLATION_UNDEFINED,
         var_len, need_index_range, true,
         SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED);
   }

   emit_tes_tessfactor_input_declarations(emit);

   /* The DX spec requires the domain shader's control point and patch
    * constant signatures to match the hull shader's outputs exactly, so
    * add the inputs the shader does not read.
    */
   if (!prev_info || emit->linkage.num_inputs >=
                     emit->linkage.prevShader.num_outputs)
      return;

   for (unsigned i = 0; i < emit->linkage.prevShader.num_outputs; i++) {
      unsigned slot = prev_info->output_semantic_name[i];

      /* A hull output with no matching input. */
      if (emit->linkage.prevShader.output_map[i] <=
          emit->linkage.input_map_max)
         continue;

      /* The tess factors are taken care of above. */
      if (slot == VARYING_SLOT_TESS_LEVEL_OUTER ||
          slot == VARYING_SLOT_TESS_LEVEL_INNER)
         continue;

      bool patch = slot >= VARYING_SLOT_PATCH0 &&
                   slot <= VARYING_SLOT_PATCH31;

      svga_dxbc_emit_input_declaration(emit->module, VGPU10_OPCODE_DCL_INPUT,
         patch ? VGPU10_OPERAND_TYPE_INPUT_PATCH_CONSTANT
               : VGPU10_OPERAND_TYPE_INPUT_CONTROL_POINT,
         patch ? VGPU10_OPERAND_INDEX_1D : VGPU10_OPERAND_INDEX_2D,
         i, patch ? 1 : size, VGPU10_NAME_UNDEFINED,
         VGPU10_OPERAND_4_COMPONENT,
         VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
         VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
         VGPU10_INTERPOLATION_UNDEFINED,
         1, false, true,
         SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED);
   }
}


static void
emit_input_declarations(struct svga_ntd_emitter *emit)
{
   switch (emit->unit) {
   case MESA_SHADER_VERTEX:
      emit_vs_input_declarations(emit);
      break;
   case MESA_SHADER_FRAGMENT:
      emit_fs_input_declarations(emit);
      break;
   case MESA_SHADER_GEOMETRY:
      emit_gs_input_declarations(emit);
      break;
   case MESA_SHADER_TESS_CTRL:
      emit_tcs_input_declarations(emit);
      break;
   case MESA_SHADER_TESS_EVAL:
      emit_tes_input_declarations(emit);
      break;
   case MESA_SHADER_COMPUTE:
      break;
   default:
      debug_printf("svga_nir_to_dxbc: input declarations for stage %d "
                   "not implemented yet\n", emit->unit);
      break;
   }
}


/**
 * Build the input remap table from the previous stage's outputs, then
 * declare system values and inputs.
 */
static void
emit_inputs(struct svga_ntd_emitter *emit)
{
   struct svga_shader *prevShader =
      svga_get_previous_stage_shader(emit->ctx, emit->unit);
   struct svga_shader_info *prevShader_info =
      prevShader ? &prevShader->info : NULL;

   emit->prev_info = prevShader_info;

   /* svga_link_shaders() only reads the info structs, but is not declared
    * const; cast rather than change its shared signature.
    */
   svga_link_shaders(prevShader_info,
                     (struct svga_shader_info *)emit->shader_info,
                     &emit->linkage);

   emit_sysval_declarations(emit);
   emit_input_declarations(emit);
}


/*
 * --------------------------------------------------------------------------
 * Output declarations
 * --------------------------------------------------------------------------
 */

/**
 * Map a GL varying slot to the VGPU10 system name it declares as, if any.
 */
static VGPU10_SYSTEM_NAME
convert_varying_semantic_name(gl_varying_slot name)
{
   switch (name) {
   case VARYING_SLOT_POS:
      return VGPU10_NAME_POSITION;
   case VARYING_SLOT_FACE:
      return VGPU10_NAME_IS_FRONT_FACE;
   case VARYING_SLOT_PRIMITIVE_ID:
      return VGPU10_NAME_PRIMITIVE_ID;
   case VARYING_SLOT_LAYER:
      return VGPU10_NAME_RENDER_TARGET_ARRAY_INDEX;
   case VARYING_SLOT_VIEWPORT:
      return VGPU10_NAME_VIEWPORT_ARRAY_INDEX;
   case VARYING_SLOT_CLIP_DIST0:
   case VARYING_SLOT_CLIP_DIST1:
      return VGPU10_NAME_CLIP_DISTANCE;
   default:
      return VGPU10_NAME_UNDEFINED;
   }
}


static const SVGA3dDXSignatureSemanticName
VGPU10_semantic_to_sgn_name[VGPU10_NAME_MAX] = {
   [VGPU10_NAME_UNDEFINED]  = SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED,
   [VGPU10_NAME_POSITION]   = SVGADX_SIGNATURE_SEMANTIC_NAME_POSITION,
   [VGPU10_NAME_CLIP_DISTANCE] =
      SVGADX_SIGNATURE_SEMANTIC_NAME_CLIP_DISTANCE,
   [VGPU10_NAME_RENDER_TARGET_ARRAY_INDEX] =
      SVGADX_SIGNATURE_SEMANTIC_NAME_RENDER_TARGET_ARRAY_INDEX,
   [VGPU10_NAME_VIEWPORT_ARRAY_INDEX] =
      SVGADX_SIGNATURE_SEMANTIC_NAME_VIEWPORT_ARRAY_INDEX,
   [VGPU10_NAME_VERTEX_ID]    = SVGADX_SIGNATURE_SEMANTIC_NAME_VERTEX_ID,
   [VGPU10_NAME_PRIMITIVE_ID] = SVGADX_SIGNATURE_SEMANTIC_NAME_PRIMITIVE_ID,
   [VGPU10_NAME_INSTANCE_ID]  = SVGADX_SIGNATURE_SEMANTIC_NAME_INSTANCE_ID,
   [VGPU10_NAME_IS_FRONT_FACE] =
      SVGADX_SIGNATURE_SEMANTIC_NAME_IS_FRONT_FACE,
   [VGPU10_NAME_SAMPLE_INDEX] = SVGADX_SIGNATURE_SEMANTIC_NAME_SAMPLE_INDEX,
};


static SVGA3dDXSignatureSemanticName
map_semantic_name_to_sgn_name(VGPU10_SYSTEM_NAME semantic_name)
{
   assert(semantic_name < VGPU10_NAME_MAX);

   /* Spot-check the mapping */
   assert(VGPU10_semantic_to_sgn_name[VGPU10_NAME_CLIP_DISTANCE] ==
          SVGADX_SIGNATURE_SEMANTIC_NAME_CLIP_DISTANCE);
   assert(VGPU10_semantic_to_sgn_name[VGPU10_NAME_PRIMITIVE_ID] ==
          SVGADX_SIGNATURE_SEMANTIC_NAME_PRIMITIVE_ID);
   assert(VGPU10_semantic_to_sgn_name[VGPU10_NAME_INSTANCE_ID] ==
          SVGADX_SIGNATURE_SEMANTIC_NAME_INSTANCE_ID);

   return VGPU10_semantic_to_sgn_name[semantic_name];
}


/**
 * A clip distance register is declared, and written, only for the clip
 * planes that are really enabled. A shader may write more than that: see
 * piglit's spec/glsl-1.30/execution/clipping/vs-clip-distance-enables.
 *
 * "writemask" is the declaration usage mask or the store's write mask, and
 * "clip_reg_index" which of the two clip distance registers it is for, each
 * having four planes. Returns the part of it that is enabled.
 */
static unsigned
apply_clip_plane_mask(const struct svga_ntd_emitter *emit,
                      unsigned writemask, unsigned clip_reg_index)
{
   assert(clip_reg_index < 2);

   return writemask & ((emit->key.clip_plane_enable >> (clip_reg_index * 4)) &
                       0xf);
}


static void
emit_vertex_output_declaration(struct svga_ntd_emitter *emit,
                               unsigned index, unsigned len,
                               unsigned writemask,
                               bool need_index_range, bool addSignature)
{
   const struct svga_shader_info *shader_info = emit->shader_info;
   unsigned opcodeType;

   assert(emit->unit != MESA_SHADER_FRAGMENT &&
          emit->unit != MESA_SHADER_COMPUTE);

   VGPU10_SYSTEM_NAME semantic_name =
      convert_varying_semantic_name(shader_info->output_semantic_name[index]);

   switch (semantic_name) {
   case VGPU10_NAME_CLIP_DISTANCE:
      writemask = apply_clip_plane_mask(
         emit, writemask, shader_info->output_semantic_index[index]);
      if (writemask == 0)
         return;  /* discard this do-nothing declaration */
      FALLTHROUGH;
   case VGPU10_NAME_POSITION:
      /* A hull shader's position output is just a control point value
       * for the domain shader, which takes it as a generic input. Name
       * it as the domain shader does, or the stages do not link.
       */
      if (emit->unit == MESA_SHADER_TESS_CTRL) {
         semantic_name = VGPU10_NAME_UNDEFINED;
         opcodeType = VGPU10_OPCODE_DCL_OUTPUT;
      } else {
         opcodeType = VGPU10_OPCODE_DCL_OUTPUT_SIV;
      }
      break;
   default:
      /* generic output */
      opcodeType = VGPU10_OPCODE_DCL_OUTPUT;
      break;
   }

   const SVGA3dDXSignatureSemanticName sgn_name =
      map_semantic_name_to_sgn_name(semantic_name);

   svga_dxbc_emit_output_declaration(emit->module, opcodeType, index,
                                     semantic_name, writemask, len,
                                     need_index_range, addSignature,
                                     sgn_name);
}


static void
emit_vs_output_declarations(struct svga_ntd_emitter *emit)
{
   const struct svga_shader_info *shader_info = emit->shader_info;
   unsigned output_mask = 0;

   nir_foreach_shader_out_variable(var, emit->nir) {
      unsigned i = var->data.driver_location;

      /* Several output variables may share a driver_location as long as
       * their location_frac do not overlap; the combined usage mask is
       * already computed by svga_nir_scan_shader(). So only declare the
       * register once.
       */
      if (output_mask & (1 << i))
         continue;
      output_mask |= (1 << i);

      unsigned var_len = svga_nir_get_var_len(emit->nir, var);

      bool outputs_indirect = (emit->nir->info.outputs_written_indirectly |
                               emit->nir->info.outputs_read_indirectly) != 0;
      bool need_index_range = outputs_indirect && (var_len > 1);

      emit_vertex_output_declaration(emit, i, var_len,
                                     shader_info->output_usage_mask[i],
                                     need_index_range, true);
   }
}


/**
 * FS output declaration
 */
static void
emit_fs_output_declarations(struct svga_ntd_emitter *emit)
{
   const struct svga_shader_info *shader_info = emit->shader_info;

   for (unsigned i = 0; i < shader_info->num_outputs; i++) {
      gl_frag_result semantic_name = shader_info->output_semantic_name[i];
      const unsigned semantic_index = shader_info->output_semantic_index[i];

      switch (semantic_name) {
      case FRAG_RESULT_COLOR:
         /* semantic index is the colour buffer index */
         svga_dxbc_emit_output_declaration(
            emit->module, VGPU10_OPCODE_DCL_OUTPUT, semantic_index,
            VGPU10_NAME_UNDEFINED, VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
            1, false, true, SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED);

         if (semantic_index == 0 &&
             emit->key.fs.write_color0_to_n_cbufs > 1) {
            for (unsigned j = 1; j < emit->key.fs.write_color0_to_n_cbufs;
                 j++) {
               svga_dxbc_emit_output_declaration(
                  emit->module, VGPU10_OPCODE_DCL_OUTPUT, j,
                  VGPU10_NAME_UNDEFINED,
                  VGPU10_OPERAND_4_COMPONENT_MASK_ALL, 1, false, true,
                  SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED);
            }
         }
         break;

      case FRAG_RESULT_DEPTH:
         svga_dxbc_emit_fragdepth_output_declaration(emit->module);
         break;

      case FRAG_RESULT_SAMPLE_MASK:
         svga_dxbc_emit_samplemask_output_declaration(emit->module);
         break;

      default:
         debug_printf("svga_nir_to_dxbc: unhandled fragment result %d\n",
                      semantic_name);
         break;
      }
   }
}


/**
 * Emit the shader's output declarations.
 *
 */


static unsigned
get_gs_output_writemask(nir_variable *var, unsigned stream,
                        unsigned usage_mask)
{
   unsigned writemask = 0;

   if (var->data.stream & NIR_STREAM_PACKED) {
      unsigned out_streams = var->data.stream & ~NIR_STREAM_PACKED;
      for (unsigned i = 0; i < 4; i++) {
         if ((out_streams & 3) == stream)
            writemask |= 1 << i;
         out_streams >>= 2;
      }
   }
   else if (var->data.stream == stream) {
      writemask = usage_mask;
   }

   return writemask & usage_mask;
}


/**
 * Whether anything is written to the given vertex stream. A stream
 * without outputs is neither declared nor emitted to, as in
 * svga_tgsi_vgpu10.c where num_stream_output_components[] is zero for it.
 */
static bool
gs_stream_has_outputs(struct svga_ntd_emitter *emit, unsigned stream)
{
   nir_foreach_shader_out_variable(var, emit->nir) {
      unsigned index = var->data.driver_location;
      unsigned usage = emit->shader_info->output_usage_mask[index];

      if (get_gs_output_writemask(var, stream, usage))
         return true;
   }

   return false;
}


static VGPU10_PRIMITIVE_TOPOLOGY
convert_primitive_topology_name(enum mesa_prim prim)
{
   static const VGPU10_PRIMITIVE_TOPOLOGY primTopology[] = {
      [MESA_PRIM_POINTS]        = VGPU10_PRIMITIVE_TOPOLOGY_POINTLIST,
      [MESA_PRIM_LINES]         = VGPU10_PRIMITIVE_TOPOLOGY_LINELIST,
      [MESA_PRIM_LINE_LOOP]     = VGPU10_PRIMITIVE_TOPOLOGY_LINELIST,
      [MESA_PRIM_LINE_STRIP]    = VGPU10_PRIMITIVE_TOPOLOGY_LINESTRIP,
      [MESA_PRIM_TRIANGLES]     = VGPU10_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
      [MESA_PRIM_TRIANGLE_STRIP]= VGPU10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
      [MESA_PRIM_TRIANGLE_FAN]  = VGPU10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
      [MESA_PRIM_QUADS]         = VGPU10_PRIMITIVE_TOPOLOGY_UNDEFINED,
      [MESA_PRIM_QUAD_STRIP]    = VGPU10_PRIMITIVE_TOPOLOGY_UNDEFINED,
      [MESA_PRIM_POLYGON]       = VGPU10_PRIMITIVE_TOPOLOGY_UNDEFINED,
      [MESA_PRIM_LINES_ADJACENCY] =
         VGPU10_PRIMITIVE_TOPOLOGY_LINELIST_ADJ,
      [MESA_PRIM_LINE_STRIP_ADJACENCY] =
         VGPU10_PRIMITIVE_TOPOLOGY_LINELIST_ADJ,
      [MESA_PRIM_TRIANGLES_ADJACENCY] =
         VGPU10_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ,
      [MESA_PRIM_TRIANGLE_STRIP_ADJACENCY] =
         VGPU10_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ,
   };

   if (prim >= ARRAY_SIZE(primTopology)) {
      debug_printf("svga_nir_to_dxbc: unsupported GS output primitive %d\n",
                   prim);
      return VGPU10_PRIMITIVE_TOPOLOGY_UNDEFINED;
   }
   return primTopology[prim];
}


/**
 * GS output declarations
 */
static void
emit_gs_output_declarations(struct svga_ntd_emitter *emit)
{
   const struct svga_shader_info *shader_info = emit->shader_info;
   struct nir_shader *nir = emit->nir;
   unsigned numStreamsSupported = emit->version >= 50 ? 4 : 1;

   /* Emit the last stream first so we finish on stream 0, which is where
    * any auxiliary declarations should land.
    */
   for (int stream = numStreamsSupported - 1; stream >= 0; stream--) {
      if (!(nir->info.gs.active_stream_mask & (1 << stream)) ||
          !gs_stream_has_outputs(emit, stream))
         continue;

      if (emit->version >= 50)
         svga_dxbc_emit_stream_declaration(emit->module, stream);

      svga_dxbc_emit_gs_prim_topology_property(emit->module,
         convert_primitive_topology_name(nir->info.gs.output_primitive));

      nir_foreach_shader_out_variable(var, emit->nir) {
         unsigned index = var->data.driver_location;
         unsigned usagemask =
            get_gs_output_writemask(var, stream,
                                    shader_info->output_usage_mask[index]);
         if (usagemask == 0)
            continue;

         VGPU10_SYSTEM_NAME semantic_name = convert_varying_semantic_name(
            shader_info->output_semantic_name[index]);

         switch (semantic_name) {
         case VGPU10_NAME_PRIMITIVE_ID:
            svga_dxbc_emit_output_declaration(
               emit->module, VGPU10_OPCODE_DCL_OUTPUT_SGV,
               index, semantic_name,
               VGPU10_OPERAND_4_COMPONENT_MASK_X, 1, false, false, 0);
            break;
         case VGPU10_NAME_RENDER_TARGET_ARRAY_INDEX:
         case VGPU10_NAME_VIEWPORT_ARRAY_INDEX:
            svga_dxbc_emit_output_declaration(
               emit->module, VGPU10_OPCODE_DCL_OUTPUT_SIV,
               index, semantic_name,
               VGPU10_OPERAND_4_COMPONENT_MASK_X, 1, false, false, 0);
            break;
         default: {
            bool is_64 =
               glsl_base_type_is_64bit(glsl_get_base_type(var->type));
            unsigned writemask = is_64 ? 0xf : usagemask;
            unsigned var_len = svga_nir_get_var_len(emit->nir, var);
            bool outputs_indirect =
               (emit->nir->info.outputs_written_indirectly |
                emit->nir->info.outputs_read_indirectly) != 0;
            bool need_index_range = outputs_indirect && (var_len > 1);

            emit_vertex_output_declaration(emit, index, var_len, writemask,
                                           need_index_range, false);
            break;
         }
         }
      }
   }

   /* Signature entries, once per register. */
   for (unsigned i = 0; i < shader_info->num_outputs; i++) {
      unsigned usage_mask = shader_info->output_usage_mask[i];
      if (usage_mask == 0)
         continue;

      VGPU10_SYSTEM_NAME semantic_name =
         convert_varying_semantic_name(shader_info->output_semantic_name[i]);

      svga_dxbc_add_shader_output_signature(
         emit->module, i, usage_mask,
         map_semantic_name_to_sgn_name(semantic_name));
   }
}


/**
 * Declare one tess factor output. The device names them by their role
 * (which edge, inside level...) instead of taking a generic output.
 */
static void
emit_tessfactor_declaration(struct svga_ntd_emitter *emit, unsigned index,
                            VGPU10_SYSTEM_NAME name,
                            SVGA3dDXSignatureSemanticName sgn_name)
{
   assert(emit->version >= 50);
   assert(name >= VGPU10_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR &&
          name <= VGPU10_NAME_FINAL_LINE_DENSITY_TESSFACTOR);

   svga_dxbc_emit_output_declaration(emit->module,
                                     VGPU10_OPCODE_DCL_OUTPUT_SIV, index,
                                     name,
                                     VGPU10_OPERAND_4_COMPONENT_MASK_X,
                                     1, false, false, sgn_name);
   svga_dxbc_add_patch_constant_signature(emit->module, index,
                                          VGPU10_OPERAND_4_COMPONENT_MASK_X,
                                          sgn_name);
}


/**
 * Declare the outer tess factors the tessellator domain has, from
 * register "index" up. Returns the number of registers used.
 */
static unsigned
emit_tessfactor_outer_declarations(struct svga_ntd_emitter *emit,
                                   unsigned index)
{
   unsigned count;
   VGPU10_SYSTEM_NAME name;
   SVGA3dDXSignatureSemanticName sgn_name;

   switch (emit->key.tcs.prim_mode) {
   case MESA_PRIM_QUADS:
      count = 4;
      name = VGPU10_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR;
      sgn_name =
         SVGADX_SIGNATURE_SEMANTIC_NAME_FINAL_QUAD_U_EQ_0_EDGE_TESSFACTOR;
      break;
   case MESA_PRIM_TRIANGLES:
      count = 3;
      name = VGPU10_NAME_FINAL_TRI_U_EQ_0_EDGE_TESSFACTOR;
      sgn_name =
         SVGADX_SIGNATURE_SEMANTIC_NAME_FINAL_TRI_U_EQ_0_EDGE_TESSFACTOR;
      break;
   case MESA_PRIM_LINES:
      count = 2;
      name = VGPU10_NAME_FINAL_LINE_DETAIL_TESSFACTOR;
      sgn_name =
         SVGADX_SIGNATURE_SEMANTIC_NAME_FINAL_LINE_DETAIL_TESSFACTOR;
      break;
   default:
      debug_printf("svga_nir_to_dxbc: unsupported tessellation primitive "
                   "%d\n", emit->key.tcs.prim_mode);
      return 0;
   }

   for (unsigned i = 0; i < count; i++)
      emit_tessfactor_declaration(emit, index + i, name + i, sgn_name + i);

   return count;
}


/**
 * As emit_tessfactor_outer_declarations(), for the inner tess factors.
 * Isolines have none.
 */
static unsigned
emit_tessfactor_inner_declarations(struct svga_ntd_emitter *emit,
                                   unsigned index)
{
   switch (emit->key.tcs.prim_mode) {
   case MESA_PRIM_QUADS:
      emit_tessfactor_declaration(emit, index,
         VGPU10_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR,
         SVGADX_SIGNATURE_SEMANTIC_NAME_FINAL_QUAD_U_INSIDE_TESSFACTOR);
      emit_tessfactor_declaration(emit, index + 1,
         VGPU10_NAME_FINAL_QUAD_V_INSIDE_TESSFACTOR,
         SVGADX_SIGNATURE_SEMANTIC_NAME_FINAL_QUAD_V_INSIDE_TESSFACTOR);
      return 2;
   case MESA_PRIM_TRIANGLES:
      emit_tessfactor_declaration(emit, index,
         VGPU10_NAME_FINAL_TRI_INSIDE_TESSFACTOR,
         SVGADX_SIGNATURE_SEMANTIC_NAME_FINAL_TRI_INSIDE_TESSFACTOR);
      return 1;
   case MESA_PRIM_LINES:
      return 0;
   default:
      debug_printf("svga_nir_to_dxbc: unsupported tessellation primitive "
                   "%d\n", emit->key.tcs.prim_mode);
      return 0;
   }
}


/**
 * Whether the fork phase reads back a control point output. Looked for
 * in the instructions rather than nir_shader_info::outputs_read, which
 * is not kept in step with the passes that rewrite output reads.
 */
static bool
tcs_reads_control_point_output(struct svga_ntd_emitter *emit,
                               unsigned location)
{
   nir_function_impl *entry = nir_shader_get_entrypoint(emit->nir);

   nir_foreach_block(block, entry) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

         if (intr->intrinsic == nir_intrinsic_load_per_vertex_output &&
             nir_intrinsic_io_semantics(intr).location == location)
            return true;
      }
   }
   return false;
}


/**
 * Output declarations of a hull shader. The control point phase declares
 * the per-control-point outputs, the fork phase the tess factors and the
 * per-patch outputs, so each skips the other's.
 */
static void
emit_tcs_output_declarations(struct svga_ntd_emitter *emit)
{
   const struct svga_shader_info *shader_info = emit->shader_info;
   unsigned output_index = shader_info->num_outputs;
   unsigned output_mask = 0;

   bool outputs_indirect =
      (emit->nir->info.outputs_written_indirectly |
       emit->nir->info.outputs_read_indirectly |
       emit->nir->info.patch_outputs_written_indirectly |
       emit->nir->info.patch_outputs_read_indirectly) != 0;

   nir_foreach_shader_out_variable(var, emit->nir) {
      unsigned i = var->data.driver_location;

      /* Several output variables may share a driver_location as long as
       * their location_frac do not overlap, so only declare the register
       * once.
       */
      if (output_mask & (1 << i))
         continue;
      output_mask |= (1 << i);

      gl_varying_slot semantic_name = shader_info->output_semantic_name[i];

      if (semantic_name == VARYING_SLOT_TESS_LEVEL_INNER) {
         emit->tcs.inner.nir_index = i;
      } else if (semantic_name == VARYING_SLOT_TESS_LEVEL_OUTER) {
         emit->tcs.outer.nir_index = i;
      } else if (semantic_name == VARYING_SLOT_PATCH0) {
         if (emit->tcs.patch_generic_out_index == INVALID_INDEX)
            emit->tcs.patch_generic_out_index = i;

         if (emit->tcs.control_point_phase)
            continue;

         unsigned var_len = svga_nir_get_var_len(emit->nir, var);
         bool need_index_range = outputs_indirect && (var_len > 1);

         emit->tcs.patch_generic_out_count += var_len;

         svga_dxbc_emit_output_declaration(
            emit->module, VGPU10_OPCODE_DCL_OUTPUT, i, VGPU10_NAME_UNDEFINED,
            VGPU10_OPERAND_4_COMPONENT_MASK_ALL, var_len, need_index_range,
            false, SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED);

         for (unsigned j = 0; j < var_len; j++) {
            svga_dxbc_add_patch_constant_signature(
               emit->module, i + j, VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
               SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED);
         }
      } else {
         /* Remember where the control point outputs start. */
         if (emit->tcs.control_point_out_index == INVALID_INDEX)
            emit->tcs.control_point_out_index = i;

         unsigned var_len = svga_nir_get_var_len(emit->nir, var);
         bool need_index_range = outputs_indirect && (var_len > 1);

         if (emit->tcs.control_point_phase) {
            emit->tcs.control_point_out_count += var_len;
            emit_vertex_output_declaration(emit, i, var_len,
                                           shader_info->output_usage_mask[i],
                                           need_index_range, true);
         } else if (tcs_reads_control_point_output(emit,
                                                   var->data.location)) {
            /* A control point output the fork phase reads back is
             * visible to it as an input, the vocp register.
             */
            svga_dxbc_emit_input_declaration(
               emit->module, VGPU10_OPCODE_DCL_INPUT,
               VGPU10_OPERAND_TYPE_OUTPUT_CONTROL_POINT,
               VGPU10_OPERAND_INDEX_2D, i, emit->key.tcs.vertices_per_patch,
               VGPU10_NAME_UNDEFINED, VGPU10_OPERAND_4_COMPONENT,
               VGPU10_OPERAND_4_COMPONENT_MASK_MODE,
               VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
               VGPU10_INTERPOLATION_UNDEFINED,
               var_len, need_index_range, false,
               SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED);
         }
      }
   }

   if (emit->tcs.control_point_phase) {
      /* The hardware needs at least one control point output, so declare
       * a position after the tess factor registers if the shader has none.
       */
      if (emit->tcs.control_point_out_index == INVALID_INDEX) {
         switch (emit->key.tcs.prim_mode) {
         case MESA_PRIM_QUADS:
            emit->tcs.control_point_out_index = output_index + 6;
            break;
         case MESA_PRIM_TRIANGLES:
            emit->tcs.control_point_out_index = output_index + 4;
            break;
         default:
            emit->tcs.control_point_out_index = output_index + 2;
            break;
         }
         emit->tcs.control_point_out_count++;
         svga_dxbc_emit_output_declaration(
            emit->module, VGPU10_OPCODE_DCL_OUTPUT_SIV,
            emit->tcs.control_point_out_index, VGPU10_NAME_POSITION,
            VGPU10_OPERAND_4_COMPONENT_MASK_ALL, 1, false, true,
            SVGADX_SIGNATURE_SEMANTIC_NAME_POSITION);
      }
   } else {
      /* The tess factors have to be declared even if the shader never
       * wrote them, since the tessellator reads them. The outer ones
       * come first whatever the order of the variables is, as the domain
       * shader expects them, see emit_tes_tessfactor_input_declarations().
       */
      emit->tcs.outer.out_index = output_index;
      output_index += emit_tessfactor_outer_declarations(emit,
                                                         output_index);

      emit->tcs.inner.out_index = output_index;
      output_index += emit_tessfactor_inner_declarations(emit,
                                                         output_index);
   }
}


static void
emit_clip_dist_copy(struct svga_ntd_emitter *emit);


/**
 * Whether the stage writes clip distances through the temps and shadow
 * copy. A hull shader does not: its outputs are not clipped, and the
 * domain shader that follows is what writes the final clip distances.
 */
static bool
stage_has_clip_dist_shadow(const struct svga_ntd_emitter *emit)
{
   return emit->clip.count != 0;
}


/**
 * Declare the shadow copy of the clip distances. All of the channels are
 * written, whichever planes are enabled, as the next stage can read any.
 */
static void
emit_clip_dist_shadow_declarations(struct svga_ntd_emitter *emit)
{
   if (!stage_has_clip_dist_shadow(emit))
      return;

   for (unsigned i = 0; i < emit->clip.count; i++) {
      svga_dxbc_emit_output_declaration(emit->module,
         VGPU10_OPCODE_DCL_OUTPUT, emit->clip.so_index + i,
         VGPU10_NAME_UNDEFINED, VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
         1, false, true, SVGADX_SIGNATURE_SEMANTIC_NAME_UNDEFINED);
   }
}


static void
emit_outputs(struct svga_ntd_emitter *emit)
{
   switch (emit->unit) {
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_TESS_EVAL:
      emit_vs_output_declarations(emit);
      break;
   case MESA_SHADER_FRAGMENT:
      emit_fs_output_declarations(emit);
      break;
   case MESA_SHADER_GEOMETRY:
      emit_gs_output_declarations(emit);
      break;
   case MESA_SHADER_TESS_CTRL:
      emit_tcs_output_declarations(emit);
      break;
   case MESA_SHADER_COMPUTE:
      //XXX emit_cs_output_declarations(emit);
      break;
   default:
      debug_printf("svga_nir_to_dxbc: output declarations for stage %d "
                   "not implemented yet\n", emit->unit);
      break;
   }

   emit_clip_dist_shadow_declarations(emit);

   if (emit->pos_so_index != INVALID_INDEX) {
      svga_dxbc_emit_output_declaration(emit->module,
         VGPU10_OPCODE_DCL_OUTPUT, emit->pos_so_index,
         VGPU10_NAME_UNDEFINED, VGPU10_OPERAND_4_COMPONENT_MASK_ALL,
         1, false, true, SVGADX_SIGNATURE_SEMANTIC_NAME_POSITION);
   }
}


/**
 * The following functions are the operand layer: turning a nir_src into
 * the svga_ureg_src the emitter encodes. Model: ntt_get_src /
 * ntt_get_chased_src in nir_to_tgsi.c. Modern NIR has no nir_register --
 * nir_legacy_chase_src() reconstructs the old is-this-SSA-or-a-register
 * distinction from the decl_reg intrinsics our lowering chain produces.
 *
 * Only the read side lands here. The write side (get_dst/store_ssa_def,
 * i.e. deciding whether a value needs a temp or can be read directly from
 * wherever it was produced) has no caller until the ALU slice writes the
 * first one, so adding it now would be dead code.
 */

/**
 * Which of the 4 channels of the vec4 immediate slot starting at "index"
 * holds the scalar "imm", lets a load swizzle straight to it instead of
 * assuming it landed in channel 0.
 */
static int
find_imm_in_vec4(const struct svga_ntd_emitter *emit, unsigned index,
                 union svga_ureg_immediate_data imm)
{
   for (unsigned i = 0; i < 4; i++) {
      if (imm.Int == emit->immediates[index + i].Int)
         return i;
   }
   return -1;
}


/**
 * Returns an operand for the specified 32-bit immediates. They must
 * already be in the pool. alloc_immediates() scans the whole shader for
 * constants before the body is emitted.
 */
static struct svga_ureg_src
get_imm_n(const struct svga_ntd_emitter *emit, unsigned num_components,
         const union svga_ureg_immediate_data *imm)
{
   int index = find_immediate_n(emit, num_components, imm, 0,
                                emit->num_immediates);
   int channel[4] = { 0, 0, 0, 0 };

   assert(index >= 0);

   struct svga_ureg_src src =
      svga_new_ureg_src(VGPU10_OPERAND_TYPE_IMMEDIATE_CONSTANT_BUFFER,
                        index / 4);

   for (unsigned i = 0; i < num_components; i++) {
      channel[i] = find_imm_in_vec4(emit, index, imm[i]);
      assert(channel[i] >= 0);
   }
   /* A scalar source reads the same channel four times. */
   for (unsigned i = num_components; i < 4; i++)
      channel[i] = channel[num_components - 1];

   return svga_ureg_src_swizzle(src, channel[0], channel[1],
                                channel[2], channel[3]);
}


/**
 * Returns an operand for a single immediate integer, replicated to every
 * channel. emit_immediates() preallocates the handful of values the
 * translator itself needs.
 */
static struct svga_ureg_src
get_imm1i(const struct svga_ntd_emitter *emit, int value)
{
   union svga_ureg_immediate_data imm;

   imm.Int = value;

   return get_imm_n(emit, 1, &imm);
}


/**
 * As get_imm1i(), for a float.
 */
static struct svga_ureg_src
get_imm1f(const struct svga_ntd_emitter *emit, float value)
{
   union svga_ureg_immediate_data imm;

   imm.Float = value;

   return get_imm_n(emit, 1, &imm);
}


static struct svga_ureg_src
get_imm4f(struct svga_ntd_emitter *emit,
          float x, float y, float z, float w)
{
   union svga_ureg_immediate_data imm[4];

   imm[0].Float = x;
   imm[1].Float = y;
   imm[2].Float = z;
   imm[3].Float = w;
   return get_imm_n(emit, 4, imm);
}


static struct svga_ureg_src
get_imm4i(struct svga_ntd_emitter *emit,
          int x, int y, int z, int w)
{
   union svga_ureg_immediate_data imm[4];

   imm[0].Int = x;
   imm[1].Int = y;
   imm[2].Int = z;
   imm[3].Int = w;
   return get_imm_n(emit, 4, imm);
}


/**
 * As get_imm_n(), for up to two doubles. Each double is read through the
 * pair of channels it occupies in its vec4 slot.
 */
static struct svga_ureg_src
get_imm_dbl(const struct svga_ntd_emitter *emit, unsigned num_components,
            const double *imm)
{
   int index = find_immediate_dbl(emit, num_components, imm);
   unsigned channel[4] = { 0, 1, 0, 1 };

   assert(index >= 0);
   assert(num_components >= 1 && num_components <= 2);

   struct svga_ureg_src src =
      svga_new_ureg_src(VGPU10_OPERAND_TYPE_IMMEDIATE_CONSTANT_BUFFER,
                        index / 4);

   for (unsigned i = 0; i < num_components; i++) {
      for (unsigned k = 0; k < 2; k++) {
         if (get_immediate_dbl(emit, index + k * 2) == imm[i]) {
            channel[i * 2] = k * 2;
            channel[i * 2 + 1] = k * 2 + 1;
            break;
         }
      }
   }
   /* A scalar double source reads the same pair for both components. */
   if (num_components == 1) {
      channel[2] = channel[0];
      channel[3] = channel[1];
   }

   return svga_ureg_src_swizzle(src, channel[0], channel[1],
                                channel[2], channel[3]);
}


static struct svga_ureg_src
get_load_const_src(struct svga_ntd_emitter *emit, nir_load_const_instr *instr)
{
   unsigned num_components = instr->def.num_components;

   if (instr->def.bit_size == 32) {
      union svga_ureg_immediate_data imm[4];

      assert(num_components <= ARRAY_SIZE(imm));
      for (unsigned i = 0; i < num_components; i++)
         imm[i].Uint = instr->value[i].u32;

      return get_imm_n(emit, num_components, imm);
   } else if (instr->def.bit_size == 64) {
      /* A double takes two channels of a register, so a constant holds at
       * most two of them; svga_nir_lower_64bit_to_vec2() has already split
       * anything wider. alloc_immediates() put them in the pool.
       */
      double imm[2];

      assert(num_components <= ARRAY_SIZE(imm));
      for (unsigned i = 0; i < num_components; i++)
         imm[i] = instr->value[i].f64;

      return get_imm_dbl(emit, num_components, imm);
   }

   /* alloc_immediates() rejects any other size up front. */
   UNREACHABLE("svga_nir_to_dxbc: unexpected load_const bit size");
}


static struct svga_ureg_src
get_addr_src(struct svga_ntd_emitter *emit, nir_src src);


/**
 * Resolve a source into the operand that holds its value.
 *
 * Takes an already-chased source rather than a raw nir_src: ALU sources
 * arrive pre-chased from nir_legacy_chase_alu_src() (which also resolves
 * folded abs/negate modifiers), so chasing here would be wrong for them.
 * Callers holding a raw nir_src run it through nir_legacy_chase_src()
 * first
 */
static struct svga_ureg_src
get_src(struct svga_ntd_emitter *emit, const nir_legacy_src *src)
{
   if (src->is_ssa) {
      if (nir_def_is_const(src->ssa))
         return get_load_const_src(emit, nir_def_as_load_const(src->ssa));
      return svga_ureg_src(emit->ssa_def[src->ssa->index]);
   }

   struct svga_ureg_dst reg = emit->reg_def[src->reg.handle->index];

   if (reg.Dimension)
      reg.Index = src->reg.base_offset;
   else
      reg.Index += src->reg.base_offset;

   struct svga_ureg_src reg_src = svga_ureg_src(reg);

   if (src->reg.indirect) {
      /* The relative-addressing register emitted for an indirect index
       * must itself be a TEMP (emit_indirect_register() hardcodes that
       * operand type), so an index that lives in a constant buffer or an
       * input -- a uniform subscript -- has to be copied into one first.
       */
      nir_src indirect = nir_src_for_ssa(src->reg.indirect);

      reg_src = svga_ureg_src_indirect(reg_src,
                                       get_addr_src(emit, indirect));
   }

   return reg_src;
}


/**
 * The swizzle reading a double-precision source. NIR numbers the
 * components in doubles, the operand numbers them in channels, so each
 * one selected becomes the channel pair it occupies.
 */
static struct svga_ureg_src
swizzle_64bit_src(struct svga_ureg_src src, const uint8_t swizzle[4])
{
   assert(swizzle[0] <= 1 && swizzle[1] <= 1);

   return svga_ureg_src_swizzle(src, swizzle[0] * 2, swizzle[0] * 2 + 1,
                                swizzle[1] * 2, swizzle[1] * 2 + 1);
}


/**
 * Give an SSA definition's value a temp and record it in ssa_def[], where
 * get_src() looks for it when the value is read. The temp is free again
 * once the value is dead, see update_live_temps(). A value that no
 * instruction reads and compute_live_ranges() did not see written keeps
 * it.
 */
static struct svga_ureg_dst
get_ssa_def(struct svga_ntd_emitter *emit, nir_def *ssa)
{
   unsigned write_mask = BITFIELD_MASK(ssa->num_components);

   assert(emit->value[ssa->index].start == ~0u ||
          (emit->value[ssa->index].start <= emit->ip &&
           emit->ip <= emit->value[ssa->index].end));

   if (emit->value[ssa->index].temp == INVALID_INDEX)
      emit->value[ssa->index].temp = take_value_temp(emit);

   struct svga_ureg_dst dst =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        emit->value[ssa->index].temp);

   if (ssa->bit_size == 64)
      write_mask = get_64bit_writemask(write_mask);

   emit->ssa_def[ssa->index] = svga_ureg_dst_writemask(dst, write_mask);

   return emit->ssa_def[ssa->index];
}


/**
 * Resolve a destination into the operand an instruction writes to: a
 * temp for an SSA definition, see get_ssa_def(), or the register's,
 * see setup_reg_temp() and update_live_temps().
 *
 * Like get_src(), this takes an already-chased destination. ALU results
 * must be chased with nir_legacy_chase_alu_dest(), which can hand back a
 * *different* definition than the one asked about. it folds a
 * saturating consumer, so the instruction writes the fsat's destination
 * directly with the saturate modifier set.
 */
static struct svga_ureg_dst
get_dst(struct svga_ntd_emitter *emit, const nir_legacy_dest *dest)
{
   if (dest->is_ssa)
      return get_ssa_def(emit, dest->ssa);

   struct svga_ureg_dst reg = emit->reg_def[dest->reg.handle->index];

   if (reg.Dimension)
      reg.Index = dest->reg.base_offset;
   else
      reg.Index += dest->reg.base_offset;

   if (dest->reg.indirect) {
      nir_src indirect = nir_src_for_ssa(dest->reg.indirect);

      reg = svga_ureg_dst_indirect(reg, get_addr_src(emit, indirect));
   }

   return reg;
}


/**
 * Returns operand i of an ALU instruction, with its swizzle and any
 * folded-in abs/negate source modifier applied.
 *
 * nir_legacy_chase_alu_src() sees through a modifier-only producer: given
 * fadd(a, fneg(b)) it hands back "b" with fneg set, so the fneg itself
 * never has to be emitted. emit_block() skips it, so this is the only
 * place that negate is applied.
 */
static struct svga_ureg_src
get_alu_src(struct svga_ntd_emitter *emit, nir_alu_instr *instr, unsigned i)
{
   nir_legacy_alu_src chased = nir_legacy_chase_alu_src(&instr->src[i], true);
   struct svga_ureg_src src = get_src(emit, &chased.src);

   if (nir_src_bit_size(instr->src[i].src) == 64) {
      /* NIR leaves the swizzle slots past the components the instruction
       * reads at identity, so a scalar double op can carry a slot naming a
       * component that doesn't exist (e.g. .xdzw). Only the components
       * actually read are meaningful; repeat the last of those for the
       * rest, like the 32-bit case below.
       */
      unsigned num_read;

      if (nir_op_infos[instr->op].input_sizes[i]) {
         num_read = nir_op_infos[instr->op].input_sizes[i];
      } else {
         nir_legacy_alu_dest dest = nir_legacy_chase_alu_dest(&instr->def);

         num_read = dest.dest.is_ssa ? instr->def.num_components :
                    util_bitcount(dest.write_mask);
      }

      for (unsigned c = num_read; c < 4; c++)
         chased.swizzle[c] = chased.swizzle[num_read - 1];

      src = swizzle_64bit_src(src, chased.swizzle);
   } else {
      /* The swizzle slots of channels the instruction doesn't read still
       * name a component (NIR leaves them at identity). The device
       * rejects a reference to an input component that isn't declared,
       * and inputs are declared with their usage mask, so point those
       * slots at a channel that is read, as the TGSI path does (.xyyy).
       */
      unsigned read_mask;

      if (nir_op_infos[instr->op].input_sizes[i]) {
         read_mask = BITFIELD_MASK(nir_op_infos[instr->op].input_sizes[i]);
      } else {
         nir_legacy_alu_dest dest = nir_legacy_chase_alu_dest(&instr->def);

         read_mask = dest.dest.is_ssa ?
            BITFIELD_MASK(instr->def.num_components) : dest.write_mask;
      }

      if (instr->def.bit_size != 64 && read_mask && read_mask != 0xf) {
         unsigned last = chased.swizzle[util_last_bit(read_mask) - 1];

         for (unsigned c = 0; c < 4; c++) {
            if (!(read_mask & (1u << c)))
               chased.swizzle[c] = last;
         }
      }

      src = svga_ureg_src_swizzle(src, chased.swizzle[0], chased.swizzle[1],
                                  chased.swizzle[2], chased.swizzle[3]);
   }

   if (chased.fabs)
      src = svga_ureg_src_abs(src);
   if (chased.fneg)
      src = svga_ureg_src_negate(src);

   /* The instance id input is declared .x only. Match on the operand type
    * too: a temp or constant buffer entry can share its index.
    */
   if (src.Type == VGPU10_OPERAND_TYPE_INPUT &&
       src.Index == emit->sysval_indices[SYSTEM_VALUE_INSTANCE_ID]) {
      src = svga_ureg_src_scalar(src, 0);
   }

   return src;
}


/**
 * mix(): flrp(a, b, c) is a + c * (b - a). VGPU10 has no lerp, and the
 * same two-instruction form is what the TGSI backend emits for LRP.
 */
static bool
emit_alu_lrp(struct svga_ntd_emitter *emit, nir_alu_instr *instr)
{
   struct svga_ureg_src src[3];
   struct svga_ureg_dst tmp =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));

   struct svga_ureg_src a = get_alu_src(emit, instr, 0);
   struct svga_ureg_src b = get_alu_src(emit, instr, 1);
   struct svga_ureg_src c = get_alu_src(emit, instr, 2);

   nir_legacy_alu_dest chased = nir_legacy_chase_alu_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased.dest);

   if (!chased.dest.is_ssa)
      dst = svga_ureg_dst_writemask(dst, chased.write_mask);
   if (chased.fsat)
      dst = svga_ureg_dst_saturate(dst);

   /* tmp = b - a */
   src[0] = b;
   src[1] = svga_ureg_src_negate(a);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ADD,
                                  1, &tmp, 2, src);

   /* dst = c * tmp + a */
   src[0] = c;
   src[1] = svga_ureg_src(tmp);
   src[2] = a;
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MAD,
                                  1, &dst, 3, src);
   return true;
}


static bool
emit_rcp(struct svga_ntd_emitter *emit, nir_alu_instr *instr)
{
   struct svga_ureg_src src[2];
   struct svga_ureg_src alu_src = get_alu_src(emit, instr, 0);
   nir_legacy_alu_dest chased = nir_legacy_chase_alu_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased.dest);

   /* Unlike TGSI_OPCODE_RCP (dst.xyzw = 1.0 / src.xxxx), nir_op_frcp is
    * component-wise, so each channel takes the reciprocal of its own
    * source channel -- e.g. 1 / textureSize() for a rect texture.
    */
   if (!chased.dest.is_ssa)
      dst = svga_ureg_dst_writemask(dst, chased.write_mask);
   if (chased.fsat)
      dst = svga_ureg_dst_saturate(dst);

   if (emit->version >= 50) {
      src[0] = alu_src;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_RCP,
                                     1, &dst, 1, src);
   }
   else {
      /* DIV dst, 1.0, s0 */
      src[0] = get_imm1f(emit, 1.0f);
      src[1] = alu_src;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_DIV,
                                     1, &dst, 2, src);
   }
   return true;
}


/**
 * sign(). VGPU10 has no equivalent, so compare against zero from both
 * sides and select -- the same expansion the TGSI backend uses for
 * SSG and ISSG.
 */
static bool
emit_alu_sign(struct svga_ntd_emitter *emit, nir_alu_instr *instr)
{
   bool is_float = instr->op == nir_op_fsign;
   struct svga_ureg_src src[3];

   struct svga_ureg_dst tmp1 =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));
   struct svga_ureg_dst tmp2 =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));

   struct svga_ureg_src value = get_alu_src(emit, instr, 0);
   struct svga_ureg_src zero = is_float ? get_imm1f(emit, 0.0f)
                                        : get_imm1i(emit, 0);

   nir_legacy_alu_dest chased = nir_legacy_chase_alu_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased.dest);

   if (!chased.dest.is_ssa)
      dst = svga_ureg_dst_writemask(dst, chased.write_mask);
   if (chased.fsat)
      dst = svga_ureg_dst_saturate(dst);

   if (is_float) {
      /* tmp2 = value < 0 ? -1.0 : 0.0, then
       * dst  = 0 < value ?  1.0 : tmp2
       */
      src[0] = value;
      src[1] = zero;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_LT,
                                     1, &tmp1, 2, src);

      src[0] = svga_ureg_src(tmp1);
      src[1] = get_imm1f(emit, -1.0f);
      src[2] = zero;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOVC,
                                     1, &tmp2, 3, src);

      src[0] = zero;
      src[1] = value;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_LT,
                                     1, &tmp1, 2, src);

      src[0] = svga_ureg_src(tmp1);
      src[1] = get_imm1f(emit, 1.0f);
      src[2] = svga_ureg_src(tmp2);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOVC,
                                     1, &dst, 3, src);
   }
   else {
      /* An integer compare yields 0 or ~0, which is 0 or -1, so
       * (value < 0) - (0 < value) is the sign already.
       */
      src[0] = value;
      src[1] = zero;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ILT,
                                     1, &tmp1, 2, src);

      src[0] = zero;
      src[1] = value;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ILT,
                                     1, &tmp2, 2, src);

      src[0] = svga_ureg_src(tmp1);
      src[1] = svga_ureg_src_negate(svga_ureg_src(tmp2));
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_IADD,
                                     1, &dst, 2, src);
   }

   return true;
}


/**
 * The set-on-compare ops (seq/sge/slt/sne), which nir_opt_algebraic
 * produces when the target has no lower_scmp. VGPU10's compares leave a
 * NIR-style boolean (0 or ~0) behind, so a select turns that into the
 * 1.0/0.0 these ops are defined to return.
 */
static bool
emit_alu_set(struct svga_ntd_emitter *emit, nir_alu_instr *instr,
             VGPU10_OPCODE_TYPE opcode)
{
   struct svga_ureg_src src[3];

   src[0] = get_alu_src(emit, instr, 0);
   src[1] = get_alu_src(emit, instr, 1);

   nir_legacy_alu_dest chased = nir_legacy_chase_alu_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased.dest);

   if (!chased.dest.is_ssa)
      dst = svga_ureg_dst_writemask(dst, chased.write_mask);

   svga_dxbc_emit_instruction_opn(emit->module, opcode, 1, &dst, 2, src);

   src[0] = svga_ureg_src(dst);
   src[1] = get_imm1f(emit, 1.0f);
   src[2] = get_imm1f(emit, 0.0f);

   if (chased.fsat)
      dst = svga_ureg_dst_saturate(dst);

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOVC,
                                  1, &dst, 3, src);
   return true;
}


/**
 * findMSB(): nir_op_ufind_msb and nir_op_ifind_msb.
 *
 * GLSL (and NIR) number the bit from the LSB, but FIRSTBIT_HI/SHI return
 * the index counted from the MSB, and -1 when there is no such bit. So the
 * result is 31 - index, except that -1 has to stay -1:
 *
 *    idx  = FIRSTBIT_[S]HI(value)
 *    cond = (idx == -1)
 *    idx  = 31 - idx
 *    dst  = cond ? -1 : idx
 *
 * emit_msb() in svga_tgsi_vgpu10.c does the same fix-up with an IF; this
 * is branch free, which also works per channel.
 */
static bool
emit_msb(struct svga_ntd_emitter *emit, nir_alu_instr *instr)
{
   VGPU10_OPCODE_TYPE opcode = instr->op == nir_op_ufind_msb
      ? VGPU10_OPCODE_FIRSTBIT_HI : VGPU10_OPCODE_FIRSTBIT_SHI;
   struct svga_ureg_src src[3];

   if (instr->def.bit_size != 32 ||
       nir_src_bit_size(instr->src[0].src) != 32) {
      debug_printf("svga_nir_to_dxbc: 64-bit findMSB not implemented\n");
      return false;
   }

   struct svga_ureg_src value = get_alu_src(emit, instr, 0);

   nir_legacy_alu_dest chased = nir_legacy_chase_alu_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased.dest);

   if (!chased.dest.is_ssa)
      dst = svga_ureg_dst_writemask(dst, chased.write_mask);

   /* The temps are written in the same channels as the destination: a
    * source swizzle is indexed by the channel written.
    */
   struct svga_ureg_dst idx =
      svga_ureg_dst_writemask(
         svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                           get_internal_temp_index(emit)), dst.WriteMask);
   struct svga_ureg_dst cond =
      svga_ureg_dst_writemask(
         svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                           get_internal_temp_index(emit)), dst.WriteMask);

   /* idx = index from the MSB, or -1 */
   svga_dxbc_emit_instruction_opn(emit->module, opcode, 1, &idx, 1, &value);

   /* cond = idx == -1 */
   src[0] = svga_ureg_src(idx);
   src[1] = get_imm1i(emit, -1);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_IEQ,
                                  1, &cond, 2, src);

   /* idx = 31 - idx */
   src[0] = get_imm1i(emit, 31);
   src[1] = svga_ureg_src_negate(svga_ureg_src(idx));
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_IADD,
                                  1, &idx, 2, src);

   /* dst = cond ? -1 : idx */
   src[0] = svga_ureg_src(cond);
   src[1] = get_imm1i(emit, -1);
   src[2] = svga_ureg_src(idx);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOVC,
                                  1, &dst, 3, src);

   return true;
}


/**
 * bitfieldInsert() and bitfieldExtract().
 *
 * BFI/UBFE/IBFE take the width and offset as their first two operands,
 * and return 0 when the width is 32 and the offset 0 -- where GLSL wants
 * the value passed through untouched. Neither operand has to be a
 * constant, so the two cases are chosen between at runtime.
 */
static bool
emit_alu_bitfield(struct svga_ntd_emitter *emit, nir_alu_instr *instr)
{
   unsigned width_index, offset_index, value_index, num_srcs;
   VGPU10_OPCODE_TYPE opcode;
   struct svga_ureg_src src[4];

   if (instr->op == nir_op_bitfield_insert) {
      /* bitfield_insert(base, insert, offset, bits) */
      value_index = 1;
      offset_index = 2;
      width_index = 3;
      opcode = VGPU10_OPCODE_BFI;
      num_srcs = 4;
   }
   else {
      /* [ui]bitfield_extract(value, offset, bits) */
      value_index = 0;
      offset_index = 1;
      width_index = 2;
      opcode = instr->op == nir_op_ubitfield_extract ? VGPU10_OPCODE_UBFE
                                                     : VGPU10_OPCODE_IBFE;
      num_srcs = 3;
   }

   struct svga_ureg_dst cond =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));
   struct svga_ureg_dst tmp =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));

   /* cond = width == 32 && offset == 0 */
   src[0] = get_alu_src(emit, instr, width_index);
   src[1] = get_imm1i(emit, 32);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_IEQ,
                                  1, &cond, 2, src);

   src[0] = get_alu_src(emit, instr, offset_index);
   src[1] = get_imm1i(emit, 0);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_IEQ,
                                  1, &tmp, 2, src);

   src[0] = svga_ureg_src(cond);
   src[1] = svga_ureg_src(tmp);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_AND,
                                  1, &cond, 2, src);

   /* One destination written from both arms: VGPU10 control flow is
    * structured, so exactly one of them runs.
    */
   nir_legacy_alu_dest chased = nir_legacy_chase_alu_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased.dest);

   if (!chased.dest.is_ssa)
      dst = svga_ureg_dst_writemask(dst, chased.write_mask);
   if (chased.fsat)
      dst = svga_ureg_dst_saturate(dst);

   struct svga_ureg_src cond_src =
      svga_ureg_src_scalar(svga_ureg_src(cond), 0);

   svga_dxbc_emit_if_instruction(emit->module, &cond_src);

   src[0] = get_alu_src(emit, instr, value_index);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                  1, &dst, 1, src);

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ELSE,
                                  0, NULL, 0, NULL);

   src[0] = get_alu_src(emit, instr, width_index);
   src[1] = get_alu_src(emit, instr, offset_index);
   src[2] = get_alu_src(emit, instr, value_index);
   if (num_srcs == 4)
      src[3] = get_alu_src(emit, instr, 0);   /* the base inserted into */

   svga_dxbc_emit_instruction_opn(emit->module, opcode, 1, &dst,
                                  num_srcs, src);

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ENDIF,
                                  0, NULL, 0, NULL);
   return true;
}


/**
 * imod(). NIR's result takes the sign of the divisor, while the remainder
 * IDIV writes takes the sign of the dividend, so when the remainder is
 * nonzero and the signs differ the divisor is added back:
 *
 *    r = a % b;  dst = r + ((r ^ b) < 0 && r != 0 ? b : 0)
 */
static bool
emit_alu_imod(struct svga_ntd_emitter *emit, nir_alu_instr *instr)
{
   struct svga_ureg_src src[2];
   struct svga_ureg_dst dst2[2];

   struct svga_ureg_dst rem =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));
   struct svga_ureg_dst mask =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));
   struct svga_ureg_dst nonzero =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));

   struct svga_ureg_src a = get_alu_src(emit, instr, 0);
   struct svga_ureg_src b = get_alu_src(emit, instr, 1);
   struct svga_ureg_src zero = get_imm1i(emit, 0);

   nir_legacy_alu_dest chased = nir_legacy_chase_alu_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased.dest);

   if (!chased.dest.is_ssa)
      dst = svga_ureg_dst_writemask(dst, chased.write_mask);

   /* rem = a % b, with the quotient going to the null register */
   dst2[0] = svga_ureg_null_dst();
   dst2[1] = rem;
   src[0] = a;
   src[1] = b;
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_VMWARE,
                                  2, dst2, 2, src);

   /* mask = (rem ^ b) < 0 */
   src[0] = svga_ureg_src(rem);
   src[1] = b;
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_XOR,
                                  1, &mask, 2, src);
   src[0] = svga_ureg_src(mask);
   src[1] = zero;
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ILT,
                                  1, &mask, 2, src);

   /* mask &= rem != 0, then mask &= b */
   src[0] = svga_ureg_src(rem);
   src[1] = zero;
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_INE,
                                  1, &nonzero, 2, src);
   src[0] = svga_ureg_src(mask);
   src[1] = svga_ureg_src(nonzero);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_AND,
                                  1, &mask, 2, src);
   src[0] = svga_ureg_src(mask);
   src[1] = b;
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_AND,
                                  1, &mask, 2, src);

   /* dst = rem + mask */
   src[0] = svga_ureg_src(rem);
   src[1] = svga_ureg_src(mask);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_IADD,
                                  1, &dst, 2, src);
   return true;
}


/**
 * Double precision square root. There is no SM5 opcode for it, so, as in
 * svga_tgsi_vgpu10.c's emit_dsqrt(), it is built on the SVGA DRSQ
 * extension: sqrt(x) = x * DRSQ(x == 0 ? 1 : x). The reciprocal square
 * root of zero is infinite, so zero is swapped for one going in, and the
 * multiply by the original zero brings it back out as zero.
 *
 * A destination can hold two doubles; each is done on its own, with
 * the pair of channels it occupies selected into .xy of the operands.
 */
static bool
emit_dsqrt(struct svga_ntd_emitter *emit, nir_alu_instr *instr)
{
   const double zero_d = 0.0, one_d = 1.0;
   struct svga_ureg_src src = get_alu_src(emit, instr, 0);
   struct svga_ureg_src zero = get_imm_dbl(emit, 1, &zero_d);
   struct svga_ureg_src one = get_imm_dbl(emit, 1, &one_d);
   struct svga_ureg_dst tmp =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));
   struct svga_ureg_dst cond =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));
   struct svga_ureg_dst cond_xy =
      svga_ureg_dst_writemask(cond, VGPU10_OPERAND_4_COMPONENT_MASK_XY);
   struct svga_ureg_dst tmp_xy =
      svga_ureg_dst_writemask(tmp, VGPU10_OPERAND_4_COMPONENT_MASK_XY);
   struct svga_ureg_src cond_src =
      svga_ureg_src_swizzle(svga_ureg_src(cond), 0, 1, 0, 1);
   struct svga_ureg_src tmp_src =
      svga_ureg_src_swizzle(svga_ureg_src(tmp), 0, 1, 0, 1);

   nir_legacy_alu_dest chased = nir_legacy_chase_alu_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased.dest);

   if (!chased.dest.is_ssa)
      dst = svga_ureg_dst_writemask(dst,
                                    get_64bit_writemask(chased.write_mask));

   for (unsigned c = 0; c < instr->def.num_components; c++) {
      /* The pair of channels this double occupies, repeated so that it
       * lands in whichever half of the destination is being written.
       */
      struct svga_ureg_src s =
         svga_ureg_src_swizzle(src, c * 2, c * 2 + 1, c * 2, c * 2 + 1);
      struct svga_ureg_dst d =
         svga_ureg_dst_writemask(dst, dst.WriteMask & (0x3 << (c * 2)));
      struct svga_ureg_src srcs[3];

      if (!d.WriteMask)
         continue;

      /* cond = (0 == src) */
      srcs[0] = zero;
      srcs[1] = s;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_DEQ,
                                     1, &cond_xy, 2, srcs);

      /* tmp = cond ? 1 : src */
      srcs[0] = cond_src;
      srcs[1] = one;
      srcs[2] = s;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_DMOVC,
                                     1, &tmp_xy, 3, srcs);

      /* tmp = DRSQ(tmp), an SVGA extension opcode */
      svga_dxbc_emit_vmware_double_instruction(emit->module,
                                            VGPU10_VMWARE_OPCODE_DRSQ,
                                            &tmp_xy, &tmp_src);

      /* dst = tmp * src */
      srcs[0] = tmp_src;
      srcs[1] = s;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_DMUL,
                                     1, &d, 2, srcs);
   }

   return true;
}


/**
 * A double precision op that is one of the SVGA extension opcodes, as in
 * svga_tgsi_vgpu10.c where TGSI_OPCODE_DFRAC and TGSI_OPCODE_DRSQ map
 * straight onto DFRC and DRSQ. The op is scalarized
 * (svga_nir_scalarize_cb()), so there is one double, in .xy.
 */
static bool
emit_vmware_double_alu(struct svga_ntd_emitter *emit, nir_alu_instr *instr,
                       unsigned vmware_opcode)
{
   struct svga_ureg_src src = get_alu_src(emit, instr, 0);

   assert(instr->def.num_components == 1);

   nir_legacy_alu_dest chased = nir_legacy_chase_alu_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased.dest);

   if (!chased.dest.is_ssa)
      dst = svga_ureg_dst_writemask(dst,
                                    get_64bit_writemask(chased.write_mask));

   svga_dxbc_emit_vmware_double_instruction(emit->module, vmware_opcode,
                                            &dst, &src);
   return true;
}


/**
 * Join pairs of 32-bit words into doubles: the low word goes to the first
 * channel of the pair a double occupies, the high word to the second.
 * Like nir_to_tgsi, that is two MOVs however many doubles are written: the
 * low words to the even channels (.xz), the high words to the odd ones
 * (.yw), the destination mask narrowing each to the doubles in use.
 *
 * The destination usually holds one double, but ops created after the
 * scalarization pass (e.g. by nir_lower_frexp) can write two, and a write
 * into a register can be to the second double alone.
 */
static bool
emit_pack_64_2x32_split(struct svga_ntd_emitter *emit, nir_alu_instr *instr)
{
   struct svga_ureg_src lo = get_alu_src(emit, instr, 0);
   struct svga_ureg_src hi = get_alu_src(emit, instr, 1);

   nir_legacy_alu_dest chased = nir_legacy_chase_alu_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased.dest);

   /* Bit k: double k of the destination, in channels 2k and 2k + 1. */
   unsigned dst_mask = chased.dest.is_ssa ?
      BITFIELD_MASK(instr->def.num_components) : chased.write_mask;
   unsigned comp[4] = { 0, 0, 0, 0 };
   unsigned c = 0;

   /* The pair of channels of each double written reads the op component
    * that produces it. For the usual one or two doubles from component 0
    * onwards this is (X, X, Y, Y), as in nir_to_tgsi.
    */
   u_foreach_bit(k, dst_mask) {
      comp[k * 2] = comp[k * 2 + 1] = c++;
   }

   lo = svga_ureg_src_swizzle(lo, comp[0], comp[1], comp[2], comp[3]);
   hi = svga_ureg_src_swizzle(hi, comp[0], comp[1], comp[2], comp[3]);

   if (!chased.dest.is_ssa)
      dst = svga_ureg_dst_writemask(dst, get_64bit_writemask(dst_mask));

   struct svga_ureg_dst dst_lo =
      svga_ureg_dst_writemask(dst, dst.WriteMask &
                                   VGPU10_OPERAND_4_COMPONENT_MASK_XZ);
   struct svga_ureg_dst dst_hi =
      svga_ureg_dst_writemask(dst, dst.WriteMask &
                                   VGPU10_OPERAND_4_COMPONENT_MASK_YW);

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                  1, &dst_lo, 1, &lo);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                  1, &dst_hi, 1, &hi);
   return true;
}


/**
 * Translate one NIR ALU instruction.
 */
static bool
emit_alu(struct svga_ntd_emitter *emit, nir_alu_instr *instr)
{
   unsigned num_srcs = nir_op_infos[instr->op].num_inputs;
   VGPU10_OPCODE_TYPE opcode;
   struct svga_ureg_src src[4];
   struct svga_ureg_dst dst[2];
   unsigned num_dsts = 1;

   /* Almost everything here is 32-bit only, and the check after the
    * switch rejects the rest. The few ops that take or produce a double
    * set this to opt out of it.
    */
   bool allow_64bit = false;

   /* Whether the op works on doubles: for most that is what it produces,
    * and for the comparisons and conversions out of a double what it
    * reads.
    */
   bool dst_64 = instr->def.bit_size == 64;
   bool src_64 = num_srcs > 0 && nir_src_bit_size(instr->src[0].src) == 64;

   /* Ops that map onto one VGPU10 instruction with the same operand count
    * and order, plus the few needing a second destination or an extra
    * operand, which are handled below. Ops needing several instructions
    * (bitfield_insert/extract, ...) get their own case as they are
    * implemented, and until then fall to the default below.
    */
   switch (instr->op) {
   case nir_op_mov:
      opcode = dst_64 ? VGPU10_OPCODE_DMOV : VGPU10_OPCODE_MOV;
      allow_64bit = dst_64;
      break;
   case nir_op_b32csel:
      opcode = VGPU10_OPCODE_MOVC;
      break;

   case nir_op_fadd:
   case nir_op_fadd_rtne:
      /* VGPU10 rounds to nearest even already, so the explicitly
       * rounded form is the same instruction.
       */
      opcode = dst_64 ? VGPU10_OPCODE_DADD : VGPU10_OPCODE_ADD;
      allow_64bit = dst_64;
      break;
   case nir_op_fmul:
      opcode = dst_64 ? VGPU10_OPCODE_DMUL : VGPU10_OPCODE_MUL;
      allow_64bit = dst_64;
      break;
   case nir_op_fdiv:
      opcode = dst_64 ? VGPU10_OPCODE_DDIV : VGPU10_OPCODE_DIV;
      allow_64bit = dst_64;
      break;
   case nir_op_fmax:
      opcode = dst_64 ? VGPU10_OPCODE_DMAX : VGPU10_OPCODE_MAX;
      allow_64bit = dst_64;
      break;
   case nir_op_fmin:
      opcode = dst_64 ? VGPU10_OPCODE_DMIN : VGPU10_OPCODE_MIN;
      allow_64bit = dst_64;
      break;
   case nir_op_ffma:
   case nir_op_ffma_weak:
   case nir_op_fmad:
      /* MAD is the weak form: the device is free to fuse it or not.
       * svga asks for ffma_weak to survive lowering
       * (float_mul_add32 = nir_float_muladd_support_keep_weak_ffma), so
       * it is the one that actually turns up here. The double form is
       * always fused.
       */
      opcode = dst_64 ? VGPU10_OPCODE_DFMA : VGPU10_OPCODE_MAD;
      allow_64bit = dst_64;
      break;
   case nir_op_fsqrt:
      if (dst_64)
         return emit_dsqrt(emit, instr);
      opcode = VGPU10_OPCODE_SQRT;
      break;
   case nir_op_frsq:
      if (dst_64)
         return emit_vmware_double_alu(emit, instr,
                                       VGPU10_VMWARE_OPCODE_DRSQ);
      opcode = VGPU10_OPCODE_RSQ;
      break;
   case nir_op_frcp:
      if (dst_64) {
         /* Unlike RCP, DRCP is not replicated across the channels. */
         opcode = VGPU10_OPCODE_DRCP;
         allow_64bit = true;
         break;
      }
      return emit_rcp(emit, instr);
   case nir_op_fexp2:
      opcode = VGPU10_OPCODE_EXP;
      break;
   case nir_op_flog2:
      opcode = VGPU10_OPCODE_LOG;
      break;
   case nir_op_ffloor:
      opcode = VGPU10_OPCODE_ROUND_NI;
      break;
   case nir_op_fceil:
      opcode = VGPU10_OPCODE_ROUND_PI;
      break;
   case nir_op_ftrunc:
      opcode = VGPU10_OPCODE_ROUND_Z;
      break;
   case nir_op_fround_even:
      opcode = VGPU10_OPCODE_ROUND_NE;
      break;
   case nir_op_ffract:
      if (dst_64)
         return emit_vmware_double_alu(emit, instr,
                                       VGPU10_VMWARE_OPCODE_DFRC);
      opcode = VGPU10_OPCODE_FRC;
      break;
   case nir_op_fdot2:
   case nir_op_fdot2_replicated:
      /* DP* writes its scalar result to every channel the destination
       * mask enables, so the replicating form needs no extra work.
       */
      opcode = VGPU10_OPCODE_DP2;
      break;
   case nir_op_fdot3:
   case nir_op_fdot3_replicated:
      opcode = VGPU10_OPCODE_DP3;
      break;
   case nir_op_fdot4:
   case nir_op_fdot4_replicated:
      opcode = VGPU10_OPCODE_DP4;
      break;

   case nir_op_flt32:
      opcode = src_64 ? VGPU10_OPCODE_DLT : VGPU10_OPCODE_LT;
      allow_64bit = src_64;
      break;
   case nir_op_fge32:
      opcode = src_64 ? VGPU10_OPCODE_DGE : VGPU10_OPCODE_GE;
      allow_64bit = src_64;
      break;
   case nir_op_feq32:
      opcode = src_64 ? VGPU10_OPCODE_DEQ : VGPU10_OPCODE_EQ;
      allow_64bit = src_64;
      break;
   case nir_op_fneu32:
      opcode = src_64 ? VGPU10_OPCODE_DNE : VGPU10_OPCODE_NE;
      allow_64bit = src_64;
      break;

   case nir_op_f2i32:
      opcode = src_64 ? VGPU10_OPCODE_DTOI : VGPU10_OPCODE_FTOI;
      allow_64bit = src_64;
      break;
   case nir_op_f2u32:
      opcode = src_64 ? VGPU10_OPCODE_DTOU : VGPU10_OPCODE_FTOU;
      allow_64bit = src_64;
      break;
   case nir_op_i2f32:
      opcode = VGPU10_OPCODE_ITOF;
      break;
   case nir_op_u2f32:
      opcode = VGPU10_OPCODE_UTOF;
      break;

   case nir_op_iadd:
      opcode = VGPU10_OPCODE_IADD;
      break;
   case nir_op_ineg:
      opcode = VGPU10_OPCODE_INEG;
      break;
   case nir_op_imax:
      opcode = VGPU10_OPCODE_IMAX;
      break;
   case nir_op_imin:
      opcode = VGPU10_OPCODE_IMIN;
      break;
   case nir_op_umax:
      opcode = VGPU10_OPCODE_UMAX;
      break;
   case nir_op_umin:
      opcode = VGPU10_OPCODE_UMIN;
      break;
   case nir_op_iand:
      opcode = VGPU10_OPCODE_AND;
      break;
   case nir_op_ior:
      opcode = VGPU10_OPCODE_OR;
      break;
   case nir_op_ixor:
      opcode = VGPU10_OPCODE_XOR;
      break;
   case nir_op_inot:
      opcode = VGPU10_OPCODE_NOT;
      break;
   case nir_op_ishl:
      opcode = VGPU10_OPCODE_ISHL;
      break;
   case nir_op_ishr:
      opcode = VGPU10_OPCODE_ISHR;
      break;
   case nir_op_ushr:
      opcode = VGPU10_OPCODE_USHR;
      break;

   case nir_op_ilt32:
      opcode = VGPU10_OPCODE_ILT;
      break;
   case nir_op_ige32:
      opcode = VGPU10_OPCODE_IGE;
      break;
   case nir_op_ieq32:
      opcode = VGPU10_OPCODE_IEQ;
      break;
   case nir_op_ine32:
      opcode = VGPU10_OPCODE_INE;
      break;

   case nir_op_bit_count:
      opcode = VGPU10_OPCODE_COUNTBITS;
      break;
   case nir_op_find_lsb:
      opcode = VGPU10_OPCODE_FIRSTBIT_LO;
      break;
   case nir_op_ufind_msb:
   case nir_op_ifind_msb:
      return emit_msb(emit, instr);
   case nir_op_bitfield_reverse:
      opcode = VGPU10_OPCODE_BFREV;
      break;

   case nir_op_uge32:
      opcode = VGPU10_OPCODE_UGE;
      break;
   case nir_op_ult32:
      opcode = VGPU10_OPCODE_ULT;
      break;
   case nir_op_iabs:
      /* VGPU10 has no integer abs: max(x, -x). The negated operand is
       * appended below.
       */
      opcode = VGPU10_OPCODE_IMAX;
      break;

   case nir_op_fsign:
   case nir_op_isign:
      return emit_alu_sign(emit, instr);

   case nir_op_flrp:
      return emit_alu_lrp(emit, instr);

   case nir_op_fabs:
   case nir_op_fneg:
   case nir_op_fsat:
      opcode = instr->def.bit_size == 64 ? VGPU10_OPCODE_DMOV
                                         : VGPU10_OPCODE_MOV;
      allow_64bit = true;
      break;

   case nir_op_f2f32:
      /* double -> float */
      opcode = VGPU10_OPCODE_DTOF;
      allow_64bit = true;
      break;
   case nir_op_f2f64:
      opcode = VGPU10_OPCODE_FTOD;
      allow_64bit = true;
      break;
   case nir_op_i2f64:
      opcode = VGPU10_OPCODE_ITOD;
      allow_64bit = true;
      break;
   case nir_op_u2f64:
      opcode = VGPU10_OPCODE_UTOD;
      allow_64bit = true;
      break;

   case nir_op_b2f64:
      /* Selects between 1.0 and 0.0 on the boolean, which is read once
       * per double. The immediates are appended below.
       */
      opcode = VGPU10_OPCODE_DMOVC;
      allow_64bit = true;
      break;

   case nir_op_unpack_64_2x32_split_x:
   case nir_op_unpack_64_2x32_split_y:
      /* The low or high word of each double, picked out by the swizzle
       * applied below.
       */
      opcode = VGPU10_OPCODE_MOV;
      allow_64bit = true;
      break;

   case nir_op_imod:
      return emit_alu_imod(emit, instr);

   case nir_op_b2i64:
   case nir_op_f2i64:
   case nir_op_f2u64:
   case nir_op_i2i64:
   case nir_op_u2u64:
      /* Not implementable: VGPU10 has no 64-bit integer type at all --
       * the D-prefixed opcodes are all double-precision float, and the
       * only conversions out of a double are DTOI and DTOU, which
       * produce 32-bit integers.
       *
       * svga_nir_compile_shader() runs nir_lower_int64() with every
       * category enabled (SVGA_LOWER_INT64_OPTIONS), which rewrites
       * these ops as 32-bit arithmetic on the two halves of the value,
       * joined and split by pack_64_2x32_split/unpack_64_2x32_split_x/y.
       * So reaching here means a pass created one after the lowering,
       * and the compile fails rather than emitting a wrong shader.
       */
      debug_printf("svga_nir_to_dxbc: 64-bit integers are not supported "
                   "by VGPU10 ('%s')\n", nir_op_infos[instr->op].name);
      return false;

   case nir_op_seq:
      return emit_alu_set(emit, instr, VGPU10_OPCODE_EQ);
   case nir_op_sge:
      return emit_alu_set(emit, instr, VGPU10_OPCODE_GE);
   case nir_op_slt:
      return emit_alu_set(emit, instr, VGPU10_OPCODE_LT);
   case nir_op_sne:
      return emit_alu_set(emit, instr, VGPU10_OPCODE_NE);

   case nir_op_bitfield_insert:
   case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract:
      return emit_alu_bitfield(emit, instr);

   case nir_op_udiv:
   case nir_op_umod:
      /* UDIV writes the quotient and the remainder; the half this op
       * does not want goes to the null register.
       */
      opcode = VGPU10_OPCODE_UDIV;
      num_dsts = 2;
      break;
   case nir_op_irem:
      /* The remainder IDIV writes takes the sign of the dividend, which
       * is what irem is defined to return.
       */
      opcode = VGPU10_OPCODE_VMWARE;
      num_dsts = 2;
      break;
   case nir_op_idiv:
      /* Signed division is an SVGA extension rather than a core opcode.
       * IDIV is VMWARE sub-opcode 0, which a zeroed opcode token already
       * selects, and it writes a quotient/remainder pair like UDIV.
       */
      opcode = VGPU10_OPCODE_VMWARE;
      num_dsts = 2;
      break;

   case nir_op_imul:
   case nir_op_umul_high:
   case nir_op_imul_high:
      /* UMUL and IMUL produce a {high, low} pair, so the half this op
       * does not want is written to the null register. The low half is
       * the same either way, which is why a plain imul can use UMUL.
       */
      opcode = (instr->op == nir_op_imul_high) ? VGPU10_OPCODE_IMUL
                                              : VGPU10_OPCODE_UMUL;
      num_dsts = 2;
      break;

   case nir_op_fsin:
   case nir_op_fcos:
      /* SINCOS produces both at once, into two destinations. */
      opcode = VGPU10_OPCODE_SINCOS;
      num_dsts = 2;
      break;

   case nir_op_b2f32:
   case nir_op_b2i32:
      /* A NIR boolean is 0 or ~0, so masking it against the bit pattern
       * of 1.0f -- or against the integer 1 -- already gives 1.0/0.0 or
       * 1/0. The constant operand is appended below.
       */
      opcode = VGPU10_OPCODE_AND;
      break;

   case nir_op_pack_64_2x32_split:
      return emit_pack_64_2x32_split(emit, instr);

   default:
      /* Also reaches here for an abs/neg/sat that emit_block() could not
       * fold into a neighbouring instruction.
       */
      debug_printf("svga_nir_to_dxbc: unimplemented nir alu op '%s'\n",
                   nir_op_infos[instr->op].name);
      assert(!"svga_nir_to_dxbc: unimplemented nir alu op");
      return false;
   }

   /* The sources are checked as well as the destination: a comparison
    * such as feq32 returns a 32-bit boolean but may be reading doubles.
    */
   unsigned src_bit_size =
      num_srcs > 0 ? nir_src_bit_size(instr->src[0].src) : 32;

   if (!allow_64bit && (instr->def.bit_size != 32 || src_bit_size != 32)) {
      /* Not implemented: 64-bit needs the D-prefixed opcodes and a
       * component layout where one double spans two channels.
       */
      debug_printf("svga_nir_to_dxbc: alu op '%s' with %u-bit dst / %u-bit "
                   "src not implemented\n", nir_op_infos[instr->op].name,
                   instr->def.bit_size, src_bit_size);
      return false;
   }

   assert(num_srcs <= ARRAY_SIZE(src));
   for (unsigned i = 0; i < num_srcs; i++)
      src[i] = get_alu_src(emit, instr, i);

   /* The mask the boolean conversions above AND against isn't a NIR
    * source, so it is appended here.
    */
   if (instr->op == nir_op_b2f32)
      src[num_srcs++] = get_imm1f(emit, 1.0f);
   else if (instr->op == nir_op_b2i32)
      src[num_srcs++] = get_imm1i(emit, 1);
   else if (instr->op == nir_op_iabs)
      src[num_srcs++] = svga_ureg_src_negate(src[0]);
   else if (instr->op == nir_op_b2f64) {
      const double one = 1.0, zero = 0.0;
      /* Channel 0 of the boolean selects the first double, channel 1
       * the second.
       */
      src[0] = svga_ureg_src_swizzle(src[0], 0, 1, 0, 1);
      src[num_srcs++] = get_imm_dbl(emit, 1, &one);
      src[num_srcs++] = get_imm_dbl(emit, 1, &zero);
   } else if (instr->op == nir_op_unpack_64_2x32_split_x)
      src[0] = svga_ureg_src_swizzle(src[0], 0, 2, 0, 2);
   else if (instr->op == nir_op_unpack_64_2x32_split_y)
      src[0] = svga_ureg_src_swizzle(src[0], 1, 3, 1, 3);
   else if (instr->op == nir_op_fabs)
      src[0] = svga_ureg_src_abs(src[0]);
   else if (instr->op == nir_op_fneg)
      src[0] = svga_ureg_src_negate(src[0]);

   /* Chase the destination after the sources, so that the temp allocated
    * for the result can't be mistaken for one of them.
    */
   nir_legacy_alu_dest chased = nir_legacy_chase_alu_dest(&instr->def);

   dst[0] = get_dst(emit, &chased.dest);

   if (chased.fsat)
      dst[0] = svga_ureg_dst_saturate(dst[0]);

   /* An SSA definition already got the writemask matching its component
    * count from get_ssa_def(); only a register write needs narrowing to
    * the components this instruction actually writes.
    */
   if (!chased.dest.is_ssa) {
      unsigned write_mask = chased.write_mask;

      if (instr->def.bit_size == 64)
         write_mask = get_64bit_writemask(write_mask);

      dst[0] = svga_ureg_dst_writemask(dst[0], write_mask);
   }

   if (instr->op == nir_op_fsat)
      dst[0] = svga_ureg_dst_saturate(dst[0]);

   if (num_dsts == 2) {
      /* Which of the two results this op wants decides which slot the
       * real destination takes; the other is discarded. UMUL/IMUL write
       * {high, low}, UDIV/IDIV {quotient, remainder}, SINCOS {sin, cos}.
       */
      bool wants_second = instr->op == nir_op_imul ||
                          instr->op == nir_op_umod ||
                          instr->op == nir_op_irem ||
                          instr->op == nir_op_fcos;

      if (wants_second) {
         dst[1] = dst[0];
         dst[0] = svga_ureg_null_dst();
      } else {
         dst[1] = svga_ureg_null_dst();
      }
   }

   svga_dxbc_emit_instruction_opn(emit->module, opcode, num_dsts, dst,
                                  num_srcs, src);

   return true;
}


/**
 * Resolve an index used for relative addressing, copying it into a temp
 * if it isn't in one already. VGPU10's relative-addressing operand is
 * always a temp. emit_indirect_register() has no operand type field to
 * vary so an index living in a constant buffer or an input has to be
 * moved first.
 */
static struct svga_ureg_src
get_addr_src(struct svga_ntd_emitter *emit, nir_src src)
{
   nir_legacy_src chased = nir_legacy_chase_src(&src);
   struct svga_ureg_src addr = get_src(emit, &chased);

   /* emit_indirect_register() always reads the .x channel, so an index
    * living in any other channel has to be moved there too.
    */
   if (addr.Type == VGPU10_OPERAND_TYPE_TEMP && addr.SwizzleX == 0)
      return addr;

   struct svga_ureg_dst tmp =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));
   tmp.WriteMask = VGPU10_OPERAND_4_COMPONENT_MASK_X;

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                  1, &tmp, 1, &addr);

   return svga_ureg_src(tmp);
}


/**
 * Apply an io intrinsic's offset operand to a source register index.
 *
 * An input's index is also remapped through the linkage map, because that
 * is what its declaration was emitted with.
 */
static struct svga_ureg_src
set_ureg_src_index(struct svga_ntd_emitter *emit, struct svga_ureg_src reg,
                   nir_src offset)
{
   bool is_input = reg.Type == VGPU10_OPERAND_TYPE_INPUT;
   bool is_const = nir_src_is_const(offset);

   if (is_const)
      reg.Index += nir_src_as_uint(offset);

   if (is_input) {
      assert(reg.Index >= 0 &&
             (unsigned) reg.Index < ARRAY_SIZE(emit->linkage.input_map));
      reg.Index = emit->linkage.input_map[reg.Index];
   }

   if (!is_const)
      reg = svga_ureg_src_indirect(reg, get_addr_src(emit, offset));

   return reg;
}


/**
 * Apply the outer subscript of a two-dimensionally indexed operand --
 * which constant buffer, rather than which vec4 inside it.
 */
static struct svga_ureg_src
set_ureg_src_dimension_index(struct svga_ntd_emitter *emit,
                             struct svga_ureg_src reg, nir_src index)
{
   if (nir_src_is_const(index))
      return svga_ureg_src_dimension_index(reg, 0, nir_src_as_uint(index));

   return svga_ureg_src_dimension_indirect(reg, get_addr_src(emit, index),
                                           0);
}


/**
 * Apply an io intrinsic's offset operand to a destination register index.
 */
static struct svga_ureg_dst
set_ureg_dst_index(struct svga_ntd_emitter *emit, struct svga_ureg_dst reg,
                   nir_src offset)
{
   if (nir_src_is_const(offset)) {
      reg.Index += nir_src_as_uint(offset);
      return reg;
   }

   return svga_ureg_dst_indirect(reg, get_addr_src(emit, offset));
}


/**
 * The swizzle reading num_components channels starting at channel "frac".
 * Channels past the ones read repeat the last one, since they are never
 * looked at.
 */
static struct svga_ureg_src
swizzle_by_frac(struct svga_ureg_src src, unsigned frac,
                unsigned num_components)
{
   unsigned last = num_components - 1;

   assert(num_components >= 1 && frac + last < 4);

   return svga_ureg_src_swizzle(src, frac,
                                frac + MIN2(last, 1),
                                frac + MIN2(last, 2),
                                frac + MIN2(last, 3));
}


/**
 * Record the operand holding a value produced by something other than an
 * ALU instruction.
 *
 * When the value already sits where a reader can address it directly
 * an input register, a constant buffer entry nothing has to be
 * emitted, and the operand is just recorded for get_src() to find. That
 * only works with the identity swizzle: ssa_def[] holds a
 * svga_ureg_dst, which carries a write mask and has nowhere to keep a
 * swizzle, so a swizzled operand would lose it. Anything else is copied
 * into a temp.
 */
static void
store_dst(struct svga_ntd_emitter *emit, nir_def *def,
          struct svga_ureg_src src)
{
   nir_legacy_dest chased = nir_legacy_chase_dest(def);
   unsigned num_components = def->num_components;
   bool identity_swizzle =
      src.SwizzleX == VGPU10_COMPONENT_X &&
      (src.SwizzleY == VGPU10_COMPONENT_Y || num_components < 2) &&
      (src.SwizzleZ == VGPU10_COMPONENT_Z || num_components < 3) &&
      (src.SwizzleW == VGPU10_COMPONENT_W || num_components < 4);

   if (chased.is_ssa && identity_swizzle &&
       !src.Negate && !src.Absolute && !src.Indirect && !src.DimIndirect) {
      switch (src.Type) {
      case VGPU10_OPERAND_TYPE_INPUT:
      case VGPU10_OPERAND_TYPE_CONSTANT_BUFFER:
      case VGPU10_OPERAND_TYPE_IMMEDIATE_CONSTANT_BUFFER:
         emit->ssa_def[def->index] = svga_ureg_dst(src);
         return;
      default:
         break;
      }
   }

   struct svga_ureg_dst dst = get_dst(emit, &chased);

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                  1, &dst, 1, &src);
}


/**
 * True if this vertex attribute needs its value fixed up before use,
 * because the vertex buffer format doesn't match what the shader wants.
 */
static bool
vertex_attrib_needs_adjust(const struct svga_ntd_emitter *emit,
                           unsigned attrib)
{
   unsigned mask = emit->key.vs.adjust_attrib_itof |
                   emit->key.vs.adjust_attrib_utof |
                   emit->key.vs.attrib_puint_to_snorm |
                   emit->key.vs.attrib_puint_to_uscaled |
                   emit->key.vs.attrib_puint_to_sscaled |
                   emit->key.vs.adjust_attrib_w_1 |
                   emit->key.vs.attrib_is_bgra;

   return (mask & (1 << attrib)) != 0;
}


/**
 * Redirect a read of a fragment shader input the device does not give in
 * the form GLSL expects to the temp holding the converted value.
 */
static struct svga_ureg_src
substitute_fs_input(struct svga_ntd_emitter *emit,
                    struct svga_ureg_src src)
{
   if (src.Type == VGPU10_OPERAND_TYPE_INPUT &&
       src.Index == emit->fs.fragcoord_input_index) {
      src.Type = VGPU10_OPERAND_TYPE_TEMP;
      src.Index = emit->fs.fragcoord_tmp_index;
   }
   else if (src.Type == VGPU10_OPERAND_TYPE_INPUT &&
            src.Index == emit->fs.layer_input_index) {
      return get_imm1i(emit, 0);
   }

   return src;
}


/**
 * Handles the interpolateAt* barycentric modes, which evaluate an input
 * somewhere other than where it was declared to be interpolated.
 *
 * The plain pixel and sample modes need no instruction -- reading the
 * input register already gives that -- so only these three arrive here.
 */
static bool
emit_eval_input(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr,
                nir_intrinsic_instr *bary, struct svga_ureg_src src)
{
   nir_legacy_dest chased = nir_legacy_chase_dest(&instr->def);
   struct svga_ureg_src srcs[2];
   struct svga_ureg_dst dst;

   SVGA_DBG(DEBUG_NIR, "emit_eval_input\n");

   /* An input already declared with centroid interpolation is evaluated
    * there anyway, so the plain read is all it takes. This is also how a
    * plain "centroid" varying arrives, so it must work before SM5.
    */
   if (bary->intrinsic == nir_intrinsic_load_barycentric_centroid &&
       (emit->fs.interp.centroid & (1u << src.Index))) {
      store_dst(emit, &instr->def, src);
      return true;
   }

   /* The EVAL_* opcodes are SM5 only, which matches interpolateAt*
    * needing ARB_gpu_shader5.
    */
   if (emit->version < 50) {
      debug_printf("svga_nir_to_dxbc: interpolateAt* needs SM5, have "
                   "sm%u\n", emit->version);
      assert(!"svga_nir_to_dxbc: EVAL_* needs SM5");
      return false;
   }

   switch (bary->intrinsic) {
   case nir_intrinsic_load_barycentric_centroid:
      dst = get_dst(emit, &chased);
      svga_dxbc_emit_instruction_opn(emit->module,
                                     VGPU10_OPCODE_EVAL_CENTROID,
                                     1, &dst, 1, &src);
      return true;

   case nir_intrinsic_load_barycentric_at_sample: {
      nir_legacy_src chased_sample = nir_legacy_chase_src(&bary->src[0]);

      srcs[0] = src;
      srcs[1] = svga_ureg_src_scalar(get_src(emit, &chased_sample), 0);

      dst = get_dst(emit, &chased);
      svga_dxbc_emit_instruction_opn(emit->module,
                                     VGPU10_OPCODE_EVAL_SAMPLE_INDEX,
                                     1, &dst, 2, srcs);
      return true;
   }

   case nir_intrinsic_load_barycentric_at_offset: {
      /* The offset arrives in [-0.5, 0.5] with (0,0) at the centre of
       * the pixel, but EVAL_SNAPPED wants an integer position on a
       * 16x16 grid, so [-8, 7]. The y scale is negative because that
       * grid runs the other way. emit_immediates() preallocates
       * {16.0, -16.0} for exactly this.
       */
      union svga_ureg_immediate_data scale[2];
      nir_legacy_src chased_offset = nir_legacy_chase_src(&bary->src[0]);
      struct svga_ureg_dst tmp =
         svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                           get_internal_temp_index(emit));

      scale[0].Float = 16.0f;
      scale[1].Float = -16.0f;

      srcs[0] = get_src(emit, &chased_offset);
      srcs[1] = get_imm_n(emit, 2, scale);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MUL,
                                     1, &tmp, 2, srcs);

      srcs[0] = svga_ureg_src(tmp);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_FTOI,
                                     1, &tmp, 1, srcs);

      srcs[0] = src;
      srcs[1] = svga_ureg_src(tmp);

      dst = get_dst(emit, &chased);
      svga_dxbc_emit_instruction_opn(emit->module,
                                     VGPU10_OPCODE_EVAL_SNAPPED,
                                     1, &dst, 2, srcs);
      return true;
   }

   default:
      debug_printf("svga_nir_to_dxbc: barycentric mode '%s' not "
                   "implemented\n",
                   nir_intrinsic_infos[bary->intrinsic].name);
      assert(!"svga_nir_to_dxbc: unimplemented barycentric mode");
      return false;
   }
}


/**
 * Convert from 10_10_10_2 normalized to 10_10_10_2_snorm
 */
static void
emit_puint_to_snorm(struct svga_ntd_emitter *emit,
                    struct svga_ureg_dst dst,
                    struct svga_ureg_src src)
{
   struct svga_ureg_dst val =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));
   struct svga_ureg_dst bias =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));
   struct svga_ureg_src srcs[2];

   /* val = src * 2.0 */
   srcs[0] = src;
   srcs[1] = get_imm4f(emit, 2.0, 2.0, 2.0, 3.0);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MUL,
                                  1, &val, 2, srcs);

   /* bias = src > 0.5 */
   srcs[0] = src;
   srcs[1] = get_imm1f(emit, 0.5);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_GE,
                                  1, &bias, 2, srcs);

   /* bias = bias & -2.0 */
   srcs[0] = svga_ureg_src(bias);
   srcs[1] = get_imm4f(emit, -2.0, -2.0, -2.0, -1.66666);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_AND,
                                  1, &bias, 2, srcs);

   /* dst = val + bias */
   srcs[0] = svga_ureg_src(val);
   srcs[1] = svga_ureg_src(bias);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ADD,
                                  1, &dst, 2, srcs);
}


/**
 * Convert from R32_UINT to 10_10_10_2_uscaled
 */
static void
emit_puint_to_sscaled(struct svga_ntd_emitter *emit,
                      struct svga_ureg_dst dst,
                      struct svga_ureg_src src)
{
   struct svga_ureg_dst tmp =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                        get_internal_temp_index(emit));
   struct svga_ureg_src srcs[2];

   /*
    * r = (pixel << 22) >> 22;   # signed int in [511, -512]
    * g = (pixel << 12) >> 22;   # signed int in [511, -512]
    * b = (pixel <<  2) >> 22;   # signed int in [511, -512]
    * a = (pixel <<  0) >> 30;   # signed int in [1, -2]
    * dst = i_to_f(r,g,b,a);     # convert to float
    */
   srcs[0] = svga_ureg_src_scalar(src, 0);
   srcs[1] = get_imm4i(emit, 22, 12, 2, 0);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ISHL,
                                  1, &tmp, 2, srcs);

   srcs[0] = svga_ureg_src(tmp);
   srcs[1] = get_imm4i(emit, 22, 22, 22, 30);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ISHR,
                                  1, &tmp, 2, srcs);

   srcs[0] = svga_ureg_src(tmp);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ITOF,
                                  1, &dst, 1, srcs);
}


static struct svga_ureg_src
adjust_vertex_attrib(struct svga_ntd_emitter *emit,
                     struct svga_ureg_src src)
{
   unsigned index = src.Index;
   unsigned cur_vert_attr = 1 << index;

   /* No adjustment needed for this input */
   if (!vertex_attrib_needs_adjust(emit, index))
      return src;

   unsigned tmp_index = get_internal_temp_index(emit);
   struct svga_ureg_dst tmp_dst = svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                                                    tmp_index);

   if (emit->key.vs.adjust_attrib_itof & cur_vert_attr) {
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ITOF,
                                     1, &tmp_dst, 1, &src);

   } else if (emit->key.vs.adjust_attrib_utof & cur_vert_attr) {
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_UTOF,
                                     1, &tmp_dst, 1, &src);

   } else if (emit->key.vs.attrib_puint_to_snorm & cur_vert_attr) {
      emit_puint_to_snorm(emit, tmp_dst, src);
   } else if (emit->key.vs.attrib_puint_to_uscaled & cur_vert_attr) {
      /* convert from 10_10_10_2_unorm to 10_10_10_2_uscaled */
      struct svga_ureg_src srcs[2];
      srcs[0] = src;
      srcs[1] = get_imm4f(emit, 1023.0, 1023.0, 1023.0, 3.0);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MUL,
                                     1, &tmp_dst, 2, srcs);
   } else if (emit->key.vs.attrib_puint_to_sscaled & cur_vert_attr) {
      emit_puint_to_sscaled(emit, tmp_dst, src);
   } else {
      assert((emit->key.vs.adjust_attrib_w_1 | emit->key.vs.attrib_is_bgra) &
             cur_vert_attr);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                     1, &tmp_dst, 1, &src);
   }

   if (emit->key.vs.attrib_is_bgra & cur_vert_attr) {
      /* swap r b */
      struct svga_ureg_src tmp_src = svga_ureg_src(tmp_dst);
      tmp_src = svga_ureg_src_swizzle(tmp_src,
                                      VGPU10_COMPONENT_Z,
                                      VGPU10_COMPONENT_Y,
                                      VGPU10_COMPONENT_X,
                                      VGPU10_COMPONENT_W);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                     1, &tmp_dst, 1, &tmp_src);
   }

   if (emit->key.vs.adjust_attrib_w_1 & cur_vert_attr) {
      tmp_dst = svga_ureg_dst_writemask(tmp_dst,
                                        VGPU10_OPERAND_4_COMPONENT_MASK_W);
      if (emit->key.vs.attrib_is_pure_int & cur_vert_attr) {
         struct svga_ureg_src one = get_imm1i(emit, 1);
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                        1, &tmp_dst, 1, &one);
      } else {
         struct svga_ureg_src one = get_imm1f(emit, 1.0f);
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                        1, &tmp_dst, 1, &one);
      }
   }

   return svga_ureg_src(tmp_dst);
}


/**
 * Handles load_input, load_interpolated_input and
 * load_per_vertex_input.
 */
static bool
emit_load_input(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   unsigned frac = nir_intrinsic_component(instr);
   unsigned index = nir_intrinsic_base(instr);
   struct svga_ureg_src src;

   SVGA_DBG(DEBUG_NIR, "emit_load_input\n");

   if (instr->def.bit_size != 32 && instr->def.bit_size != 64) {
      debug_printf("svga_nir_to_dxbc: %u-bit load_input not implemented\n",
                   instr->def.bit_size);
      assert(!"svga_nir_to_dxbc: non-32-bit load_input");
      return false;
   }

   if (emit->unit == MESA_SHADER_GEOMETRY &&
       nir_intrinsic_io_semantics(instr).location ==
          VARYING_SLOT_PRIMITIVE_ID) {
      /* svga_nir_lower_primid_sysval_to_input() turned the primitive id
       * into an input to match the TGSI convention, but the device has
       * a register of its own for it, declared with the system values.
       */
      src = svga_new_ureg_src(
               VGPU10_OPERAND_TYPE_INPUT_PRIMITIVEID,
               emit->sysval_indices[SYSTEM_VALUE_PRIMITIVE_ID]);
      src = svga_ureg_src_scalar(src, 0);
      store_dst(emit, &instr->def, src);
      return true;
   }

   src = svga_new_ureg_src(VGPU10_OPERAND_TYPE_INPUT, index);
   if (instr->def.bit_size == 64) {
      /* A double takes two channels and the component is counted in
       * doubles, as in emit_load_ubo(). Wider values were already split
       * across two registers by svga_nir_lower_64bit_to_vec2().
       */
      unsigned n0 = frac;
      unsigned n1 = instr->num_components > 1 ? frac + 1 : frac;

      assert(frac + instr->num_components <= 2);
      src = svga_ureg_src_swizzle(src, n0 * 2, n0 * 2 + 1,
                                  n1 * 2, n1 * 2 + 1);
   } else {
      src = swizzle_by_frac(src, frac, instr->num_components);
   }

   switch (instr->intrinsic) {
   case nir_intrinsic_load_input:
      SVGA_DBG(DEBUG_NIR,"emit_load_input \n");
      if (emit->unit == MESA_SHADER_TESS_EVAL) {
         /* A per-patch input. The tess levels were gathered into temps
          * at the top of the shader, see emit_tes_tessfactor_setup().
          */
         nir_io_semantics semantic = nir_intrinsic_io_semantics(instr);

         if (semantic.location == VARYING_SLOT_TESS_LEVEL_OUTER ||
             semantic.location == VARYING_SLOT_TESS_LEVEL_INNER) {
            bool outer = semantic.location == VARYING_SLOT_TESS_LEVEL_OUTER;
            unsigned temp = outer ? emit->tes.outer.temp_index
                                  : emit->tes.inner.temp_index;

            assert(temp != INVALID_INDEX && nir_src_is_const(instr->src[0]));
            src = svga_new_ureg_src(VGPU10_OPERAND_TYPE_TEMP, temp);
            src = swizzle_by_frac(src, frac, instr->num_components);
            break;
         }

         /* Remapped to line up with the hull shader's output, then it is
          * a patch constant register rather than a plain input.
          */
         src = set_ureg_src_index(emit, src, instr->src[0]);
         src.Type = VGPU10_OPERAND_TYPE_INPUT_PATCH_CONSTANT;
         break;
      }
      src = set_ureg_src_index(emit, src, instr->src[0]);
      if (emit->unit == MESA_SHADER_VERTEX) {
         src = adjust_vertex_attrib(emit, src);
      }
      break;

   case nir_intrinsic_load_interpolated_input: {
      /* src[0] names the barycentric mode and src[1] is the offset.
       * Reading the input register is already interpolated at the pixel
       * or sample position, so those two modes need nothing extra.
       */
      nir_intrinsic_instr *bary = nir_def_as_intrinsic(instr->src[0].ssa);

      src = set_ureg_src_index(emit, src, instr->src[1]);

      switch (bary->intrinsic) {
      case nir_intrinsic_load_barycentric_pixel:
      case nir_intrinsic_load_barycentric_sample:
         /* Already interpolated at the pixel or sample position by the
          * time the input register is read.
          */
         break;

      case nir_intrinsic_load_barycentric_centroid:
      case nir_intrinsic_load_barycentric_at_sample:
      case nir_intrinsic_load_barycentric_at_offset:
         /* These evaluate the input somewhere else, and write the
          * destination themselves.
          */
         return emit_eval_input(emit, instr, bary, src);

      default:
         debug_printf("svga_nir_to_dxbc: barycentric mode '%s' not "
                      "implemented\n",
                      nir_intrinsic_infos[bary->intrinsic].name);
         assert(!"svga_nir_to_dxbc: unimplemented barycentric mode");
         return false;
      }
      break;
   }

   case nir_intrinsic_load_per_vertex_input:
      /* A geometry shader input is 2D: src[0] selects which vertex of
       * the primitive (the dimension emit_gs_input_declarations()
       * declared), src[1] is the attribute offset within that vertex.
       * A hull shader's are the same, but in the fork phase they are
       * read through the vicp (input control point) register instead of
       * the v register. So are a domain shader's.
       */
      assert(emit->unit == MESA_SHADER_GEOMETRY ||
             emit->unit == MESA_SHADER_TESS_CTRL ||
             emit->unit == MESA_SHADER_TESS_EVAL);
      src = set_ureg_src_index(emit, src, instr->src[1]);
      if (emit->unit == MESA_SHADER_TESS_EVAL ||
          (emit->unit == MESA_SHADER_TESS_CTRL &&
           !emit->tcs.control_point_phase)) {
         /* Only a plain input register is remapped to line up with the
          * previous stage's output, as the declaration was, so this has
          * to come after set_ureg_src_index().
          */
         src.Type = VGPU10_OPERAND_TYPE_INPUT_CONTROL_POINT;
      }
      src = set_ureg_src_dimension_index(emit, src, instr->src[0]);
      break;

   default:
      debug_printf("svga_nir_to_dxbc:  %s not implemented\n",
                   nir_intrinsic_infos[instr->intrinsic].name);
      assert(!"svga_nir_to_dxbc: unimplemetnted nir intrinsic");
      break;
   }

   if (emit->unit == MESA_SHADER_FRAGMENT)
      src = substitute_fs_input(emit, src);

   store_dst(emit, &instr->def, src);

   return true;
}


/**
 * Handles load_per_vertex_output: a hull shader reading back a control
 * point output.
 *
 * Plain load_output never gets here. The only stage that reads outputs it
 * wrote is the tessellation control shader, and svga_nir_lower_load_output()
 * has already redirected those reads to a shadow temporary.
 */
static bool
emit_load_output(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   unsigned frac = nir_intrinsic_component(instr);
   unsigned index = nir_intrinsic_base(instr);
   struct svga_ureg_src src;

   SVGA_DBG(DEBUG_NIR, "emit_load_output\n");

   if (instr->def.bit_size != 32) {
      debug_printf("svga_nir_to_dxbc: %u-bit load_per_vertex_output not "
                   "implemented\n", instr->def.bit_size);
      assert(!"svga_nir_to_dxbc: non-32-bit load_per_vertex_output");
      return false;
   }

   /* The fork phase can read back the control points the control point
    * phase wrote; they show up as the vocp register. The control point
    * phase itself can't: the device doesn't allow reading an output
    * register there. nir_to_tgsi's backend reads a shadow temp instead,
    * which only holds this invocation's own outputs, so a read of another
    * control point's output (after a barrier, say) gives the wrong answer
    * there; those piglit tests are listed in svga-fails.txt. Fail the
    * compile, like TGSI fails the test, rather than emit a vocp read the
    * device rejects.
    */
   if (emit->unit != MESA_SHADER_TESS_CTRL || emit->tcs.control_point_phase) {
      debug_printf("svga_nir_to_dxbc: reading a per-vertex output in the "
                   "control point phase not implemented\n");
      return false;
   }

   /* src[0] is the control point, src[1] the offset within its outputs.
    * The type is set before the offset is applied so that, unlike an
    * input, the index is not remapped through the input linkage map.
    */
   src = svga_new_ureg_src(VGPU10_OPERAND_TYPE_OUTPUT_CONTROL_POINT, index);
   src = swizzle_by_frac(src, frac, instr->num_components);
   src = set_ureg_src_index(emit, src, instr->src[1]);
   src = set_ureg_src_dimension_index(emit, src, instr->src[0]);

   store_dst(emit, &instr->def, src);

   return true;
}


/**
 * Move a tess level the shader wrote to the registers the tessellator
 * wants it in. NIR keeps the levels in two vec4s, but the device takes
 * each factor in the .x of a register of its own, and how many there are
 * depends on the domain.
 *
 * "base" is the value stored, already swizzled by emit_store_output() so
 * that channel i holds what is to be written to channel i of the levels,
 * and "writemask" the channels written.
 */
static void
emit_tessfactor_store(struct svga_ntd_emitter *emit,
                      nir_intrinsic_instr *instr, struct svga_ureg_src base,
                      unsigned writemask)
{
   bool is_inner = nir_intrinsic_base(instr) == emit->tcs.inner.nir_index;
   unsigned out_index = is_inner ? emit->tcs.inner.out_index
                                 : emit->tcs.outer.out_index;
   unsigned count;

   switch (emit->key.tcs.prim_mode) {
   case MESA_PRIM_QUADS:
      count = is_inner ? 2 : 4;
      break;
   case MESA_PRIM_TRIANGLES:
      count = is_inner ? 1 : 3;
      break;
   case MESA_PRIM_LINES:
      count = is_inner ? 0 : 2;
      break;
   default:
      debug_printf("svga_nir_to_dxbc: unsupported tessellation primitive "
                   "%d\n", emit->key.tcs.prim_mode);
      return;
   }

   for (unsigned i = 0; i < count; i++) {
      if (!(writemask & (1 << i)))
         continue;

      struct svga_ureg_src src = svga_ureg_src_scalar(base, i);
      struct svga_ureg_dst dst =
         svga_new_ureg_dst(VGPU10_OPERAND_TYPE_OUTPUT, out_index + i);

      dst = svga_ureg_dst_writemask(dst, VGPU10_OPERAND_4_COMPONENT_MASK_X);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                     1, &dst, 1, &src);
   }
}


/**
 * Handles store_output and store_per_vertex_output.
 */
static bool
emit_store_output(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   nir_io_semantics semantic = nir_intrinsic_io_semantics(instr);
   unsigned frac = nir_intrinsic_component(instr);
   unsigned index = nir_intrinsic_base(instr);
   unsigned writemask = nir_intrinsic_write_mask(instr) << frac;
   unsigned out_count = 1;
   struct svga_ureg_dst dst;

   SVGA_DBG(DEBUG_NIR, "emit_store_output\n");

   if (nir_src_bit_size(instr->src[0]) != 32) {
      debug_printf("svga_nir_to_dxbc: %u-bit store_output not "
                   "implemented\n", nir_src_bit_size(instr->src[0]));
      assert(!"svga_nir_to_dxbc: non-32-bit store_output");
      return false;
   }

   nir_legacy_src chased = nir_legacy_chase_src(&instr->src[0]);
   struct svga_ureg_src src = get_src(emit, &chased);

   /* The value is stored in the low channels but written to the channels
    * the write mask names, so line it up with the destination.
    */
   unsigned swizzle[4] = { 0, 0, 0, 0 };

   for (unsigned i = frac; i < 4; i++) {
      if (writemask & (1 << i))
         swizzle[i] = i - frac;
   }
   src = svga_ureg_src_swizzle(src, swizzle[0], swizzle[1],
                               swizzle[2], swizzle[3]);

   if (emit->unit == MESA_SHADER_FRAGMENT) {
      switch (semantic.location) {
      case FRAG_RESULT_DEPTH:
         dst = svga_new_ureg_dst(VGPU10_OPERAND_TYPE_OUTPUT_DEPTH, 0);
         break;
      case FRAG_RESULT_SAMPLE_MASK:
         dst = svga_new_ureg_dst(VGPU10_OPERAND_TYPE_OUTPUT_COVERAGE_MASK,
                                 0);
         break;
      default:
         if (emit->key.fs.white_fragments) {
            /* override color source with white */
            src = get_imm1f(emit, 1.0);
         }
         else if (emit->key.fs.alpha_to_one) {
            struct svga_ureg_src one = get_imm1f(emit, 1.0);
            unsigned tmp_index = get_internal_temp_index(emit);
            struct svga_ureg_dst tmp_dst =
               svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP, tmp_index);

            /* modify the alpha value of the color source to one */
            svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                           1, &tmp_dst, 1, &src);
            tmp_dst.WriteMask = VGPU10_OPERAND_4_COMPONENT_MASK_W;
            svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                           1, &tmp_dst, 1, &one);
            src = svga_ureg_src(tmp_dst);
         }

         /* Colour outputs are declared at their colour buffer index. */
         dst = svga_new_ureg_dst(
                  VGPU10_OPERAND_TYPE_OUTPUT,
                  emit->shader_info->output_semantic_index[index]);

         /* One colour written to several buffers repeats the store. */
         if (emit->key.fs.write_color0_to_n_cbufs > 1)
            out_count = emit->key.fs.write_color0_to_n_cbufs;
         break;
      }
   } else {
      /* The control point being written is always the current one, so
       * the vertex index in src[1] of a per-vertex store is not needed.
       */
      bool per_vertex = instr->intrinsic ==
                        nir_intrinsic_store_per_vertex_output;

      if (emit->unit == MESA_SHADER_TESS_CTRL && !per_vertex &&
          (index == emit->tcs.inner.nir_index ||
           index == emit->tcs.outer.nir_index)) {
         emit_tessfactor_store(emit, instr, src, writemask);
         return true;
      }

      if (stage_has_clip_dist_shadow(emit) &&
          (semantic.location == VARYING_SLOT_CLIP_DIST0 ||
           semantic.location == VARYING_SLOT_CLIP_DIST1)) {
         /* Held in a temp until the vertex is complete, see
          * emit_clip_dist_copy().
          */
         dst = svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                                 emit->clip.tmp_index +
                                 semantic.location - VARYING_SLOT_CLIP_DIST0);
      } else {
         dst = svga_new_ureg_dst(VGPU10_OPERAND_TYPE_OUTPUT, index);
         dst = set_ureg_dst_index(emit, dst, instr->src[per_vertex ? 2 : 1]);

         /* Only the channels of the enabled planes are declared. */
         if (semantic.location == VARYING_SLOT_CLIP_DIST0 ||
             semantic.location == VARYING_SLOT_CLIP_DIST1) {
            writemask = apply_clip_plane_mask(
               emit, writemask, semantic.location - VARYING_SLOT_CLIP_DIST0);
            if (writemask == 0)
               return true;
         }
      }

      if (emit->key.clamp_vertex_color &&
          (semantic.location == VARYING_SLOT_COL0 ||
           semantic.location == VARYING_SLOT_COL1))
         dst = svga_ureg_dst_saturate(dst);
   }

   dst = svga_ureg_dst_writemask(dst, writemask);

   for (unsigned i = 0; i < out_count; i++) {
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                     1, &dst, 1, &src);
      dst.Index++;
   }

   return true;
}


/**
 * Handles load_ubo_vec4.
 */
static bool
emit_load_ubo(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   unsigned frac = nir_intrinsic_component(instr);
   struct svga_ureg_src src;

   SVGA_DBG(DEBUG_NIR, "emit_load_ubo\n");

   if (instr->intrinsic != nir_intrinsic_load_ubo_vec4) {
      /* nir_lower_ubo_vec4() runs in svga_nir_compile_shader(), so the
       * byte-addressed form should already be gone.
       */
      debug_printf("svga_nir_to_dxbc: '%s' not implemented\n",
                   nir_intrinsic_infos[instr->intrinsic].name);
      assert(!"svga_nir_to_dxbc: byte-addressed load_ubo");
      return false;
   }

   if (instr->def.bit_size != 32 && instr->def.bit_size != 64) {
      debug_printf("svga_nir_to_dxbc: %u-bit load_ubo_vec4 not "
                   "implemented\n", instr->def.bit_size);
      assert(!"svga_nir_to_dxbc: unsupported load_ubo_vec4 bit size");
      return false;
   }

   /* A constant buffer operand carries two subscripts: src[0] picks the
    * buffer, base plus src[1] the vec4 within it. The vec4 index is
    * split across the two: whatever part of it is a compile-time
    * constant is folded into the intrinsic's base, leaving src[1] to
    * carry only what is left, which is often nothing at all.
    */
   src = svga_new_ureg_src(VGPU10_OPERAND_TYPE_CONSTANT_BUFFER,
                           nir_intrinsic_base(instr));
   if (!nir_src_is_const(instr->src[0])) {
      /* The device cannot index constant buffers dynamically;
       * svga_nir_lower_indexed_ubos() turns those into a branch.
       */
      debug_printf("svga_nir_to_dxbc: dynamically indexed constant "
                   "buffer not lowered\n");
      assert(!"svga_nir_to_dxbc: indirect constant buffer index");
      return false;
   }
   src = set_ureg_src_dimension_index(emit, src, instr->src[0]);
   src = set_ureg_src_index(emit, src, instr->src[1]);

   if (instr->def.bit_size == 64) {
      /* A double takes two channels, and the component is counted in
       * doubles: component n is channels 2n and 2n + 1. A single double
       * repeats its pair, as an operand always has four channels.
       */
      unsigned n0 = frac;
      unsigned n1 = instr->num_components > 1 ? frac + 1 : frac;

      assert(frac + instr->num_components <= 2);
      src = svga_ureg_src_swizzle(src, n0 * 2, n0 * 2 + 1,
                                  n1 * 2, n1 * 2 + 1);
   } else {
      src = swizzle_by_frac(src, frac, instr->num_components);
   }

   if (emit->constbuf.raw_bufs & (1 << src.DimensionIndex)) {
      /* This buffer is bound as a raw shader resource view instead, so
       * the vec4 is read with LD_RAW off a byte offset into a temp, which
       * is then read through the swizzle, as in emit_rawbuf_instruction()
       * in svga_tgsi_vgpu10.c.
       */
      unsigned srv_index =
         src.DimensionIndex + emit->constbuf.raw_buf_srv_start_index;
      struct svga_ureg_dst tmp =
         svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                           get_internal_temp_index(emit));
      struct svga_ureg_src srcs[2];

      if (nir_src_is_const(instr->src[1])) {
         /* A literal byte offset, see alloc_immediates(). */
         srcs[0] = get_imm1i(emit,
                             (nir_intrinsic_base(instr) +
                              nir_src_as_uint(instr->src[1])) * 16);
      } else {
         struct svga_ureg_dst offset =
            svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                              get_internal_temp_index(emit));
         nir_legacy_src chased = nir_legacy_chase_src(&instr->src[1]);

         offset.WriteMask = VGPU10_OPERAND_4_COMPONENT_MASK_X;
         srcs[0] = get_src(emit, &chased);

         if (nir_intrinsic_base(instr) != 0) {
            srcs[1] = get_imm1i(emit, nir_intrinsic_base(instr));
            svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_IADD,
                                           1, &offset, 2, srcs);
            srcs[0] = svga_ureg_src(offset);
         }

         /* A raw view is byte addressed, so scale the vec4 index up. */
         srcs[1] = get_imm1i(emit, 4);
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ISHL,
                                        1, &offset, 2, srcs);
         srcs[0] = svga_ureg_src(offset);
      }

      srcs[0] = svga_ureg_src_scalar(srcs[0], 0);
      srcs[1] = svga_new_ureg_src(VGPU10_OPERAND_TYPE_RESOURCE, srv_index);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_LD_RAW,
                                     1, &tmp, 2, srcs);

      /* Keep the component selection computed above, now on the temp. */
      struct svga_ureg_src loaded = svga_ureg_src(tmp);

      loaded = svga_ureg_src_swizzle(loaded, src.SwizzleX, src.SwizzleY,
                                     src.SwizzleZ, src.SwizzleW);
      store_dst(emit, &instr->def, loaded);
      return true;
   }

   store_dst(emit, &instr->def, src);

   return true;
}


/**
 * Store to a raw buffer or thread group shared memory. STORE_RAW only
 * takes a mask that is contiguous from x, so like TGSI each run of
 * channels is stored on its own, with the address moved up to the run's
 * first channel and the value's channels shifted down to match.
 *
 * write_mask is in channels, so already widened for doubles.
 */
static void
emit_store_raw_runs(struct svga_ntd_emitter *emit, struct svga_ureg_dst mem,
                    struct svga_ureg_src addr, struct svga_ureg_src value,
                    unsigned write_mask)
{
   struct svga_ureg_src srcs[2];

   while (write_mask) {
      unsigned start = ffs(write_mask) - 1;
      unsigned len = ffs(~(write_mask >> start)) - 1;
      struct svga_ureg_dst dst = mem;
      struct svga_ureg_src run_addr = addr;
      struct svga_ureg_src run_value = value;

      if (start) {
         struct svga_ureg_dst tmp =
            svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                              get_internal_temp_index(emit));
         struct svga_ureg_src add_srcs[2];

         tmp.WriteMask = VGPU10_OPERAND_4_COMPONENT_MASK_X;
         add_srcs[0] = addr;
         add_srcs[1] = get_imm1i(emit, start * 4);
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_IADD,
                                        1, &tmp, 2, add_srcs);
         run_addr = svga_ureg_src_scalar(svga_ureg_src(tmp), 0);

         run_value = svga_ureg_src_swizzle(
            value, MIN2(start, 3), MIN2(start + 1, 3),
            MIN2(start + 2, 3), MIN2(start + 3, 3));
      }

      dst = svga_ureg_dst_writemask(dst, BITFIELD_MASK(len));

      srcs[0] = run_addr;
      srcs[1] = run_value;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_STORE_RAW,
                                     1, &dst, 2, srcs);

      write_mask &= ~(BITFIELD_MASK(len) << start);
   }
}


/**
 * The scalar byte offset operand of a shared memory access: source "src"
 * of the intrinsic, plus its constant base. The base is in the immediate
 * pool, see alloc_immediates().
 */
static struct svga_ureg_src
get_shared_offset(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr,
                  unsigned src)
{
   nir_legacy_src chased = nir_legacy_chase_src(&instr->src[src]);
   struct svga_ureg_src offset =
      svga_ureg_src_scalar(get_src(emit, &chased), 0);

   if (nir_intrinsic_base(instr) != 0) {
      struct svga_ureg_dst tmp =
         svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                           get_internal_temp_index(emit));
      struct svga_ureg_src srcs[2];

      tmp.WriteMask = VGPU10_OPERAND_4_COMPONENT_MASK_X;
      srcs[0] = offset;
      srcs[1] = get_imm1i(emit, nir_intrinsic_base(instr));
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_IADD,
                                     1, &tmp, 2, srcs);
      offset = svga_ureg_src_scalar(svga_ureg_src(tmp), 0);
   }

   return offset;
}


/**
 * Lower load_shared/store_shared to LD_RAW/STORE_RAW against the thread
 * group shared memory block svga_dxbc_emit_cs_memory_decl() declares.
 * There is only ever one such block, at a fixed index of 0.
 */
static bool
emit_mem(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   bool is_store = instr->intrinsic == nir_intrinsic_store_shared;
   struct svga_ureg_src mem =
      svga_new_ureg_src(VGPU10_OPERAND_TYPE_THREAD_GROUP_SHARED_MEMORY, 0);
   struct svga_ureg_src addr;
   struct svga_ureg_src srcs[2];

   addr = get_shared_offset(emit, instr, is_store ? 1 : 0);

   if (is_store) {
      unsigned write_mask = nir_intrinsic_write_mask(instr);
      nir_legacy_src val_chased = nir_legacy_chase_src(&instr->src[0]);

      /* A double takes two channels. */
      if (nir_src_bit_size(instr->src[0]) == 64)
         write_mask = get_64bit_writemask(write_mask);

      emit_store_raw_runs(emit, svga_ureg_dst(mem), addr,
                          get_src(emit, &val_chased), write_mask);
   } else {
      nir_legacy_dest dest = nir_legacy_chase_dest(&instr->def);
      struct svga_ureg_dst dst = get_dst(emit, &dest);

      srcs[0] = addr;
      srcs[1] = mem;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_LD_RAW,
                                     1, &dst, 2, srcs);
   }

   return true;
}


/**
 * Translate a GLSL atomic*() call on a `shared` variable to an
 * IMM_ATOMIC_* instruction against the thread group shared memory block.
 * Operand order mirrors emit_atomic_instruction() in svga_tgsi_vgpu10.c:
 * dst, resource, address, value[, compare value for the swap variant].
 */
static bool
emit_shared_atomic(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   bool is_swap = instr->intrinsic == nir_intrinsic_shared_atomic_swap;
   VGPU10_OPCODE_TYPE opcode;
   nir_legacy_dest dest;
   nir_legacy_src chased;
   struct svga_ureg_dst dst;
   /* Pre-scalarized so set_operand0_num_components() encodes this as a
    * 0-component resource operand, matching MEM_ATOMIC_COUNTER.
    */
   struct svga_ureg_src mem = svga_ureg_src_scalar(
      svga_new_ureg_src(VGPU10_OPERAND_TYPE_THREAD_GROUP_SHARED_MEMORY, 0),
      0);
   struct svga_ureg_src srcs[4];
   unsigned num_srcs = 0;

   switch (nir_intrinsic_atomic_op(instr)) {
   case nir_atomic_op_iadd:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_IADD;
      break;
   case nir_atomic_op_imin:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_IMIN;
      break;
   case nir_atomic_op_imax:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_IMAX;
      break;
   case nir_atomic_op_umin:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_UMIN;
      break;
   case nir_atomic_op_umax:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_UMAX;
      break;
   case nir_atomic_op_iand:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_AND;
      break;
   case nir_atomic_op_ior:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_OR;
      break;
   case nir_atomic_op_ixor:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_XOR;
      break;
   case nir_atomic_op_xchg:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_EXCH;
      break;
   case nir_atomic_op_cmpxchg:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_CMP_EXCH;
      break;
   default:
      /* No VGPU10 opcode for this op (e.g. float atomics: this hardware
       * has no float atomic instruction at all, see svga_tgsi_vgpu10.c's
       * TGSI_OPCODE_ATOM* table, which has no ATOMFADD case either).
       */
      debug_printf("svga_nir_to_dxbc: shared memory atomic op %d not "
                   "implemented\n", nir_intrinsic_atomic_op(instr));
      assert(!"svga_nir_to_dxbc: unimplemented shared atomic op");
      return false;
   }

   dest = nir_legacy_chase_dest(&instr->def);
   dst = get_dst(emit, &dest);

   srcs[num_srcs++] = mem;

   srcs[num_srcs++] = get_shared_offset(emit, instr, 0);

   /* The value to combine in, or (for the swap variant) the value to
    * compare against -- see glsl_to_nir.cpp's handling of
    * atomicCompSwap()'s data1/data2 parameters, which is where this src
    * order comes from.
    */
   chased = nir_legacy_chase_src(&instr->src[1]);
   srcs[num_srcs++] = svga_ureg_src_scalar(get_src(emit, &chased), 0);

   if (is_swap) {
      chased = nir_legacy_chase_src(&instr->src[2]);
      srcs[num_srcs++] = svga_ureg_src_scalar(get_src(emit, &chased), 0);
   }

   svga_dxbc_emit_instruction_opn(emit->module, opcode, 1, &dst,
                                  num_srcs, srcs);

   return true;
}


/**
 * Resolve which image unit a non-bindless image_* intrinsic refers to:
 * nir_intrinsic_range_base() (the GLSL variable's binding, baked in by
 * gl_nir_lower_images()) plus instr->src[0] (zero for a lone image, or
 * the array element for an array of images).
 *
 * Only a compile-time-constant src[0] is supported for now. A dynamic
 * index would need the same compare-chain loop-unrolling TGSI uses for
 * indirect image/buffer access (SM5 has no indirect UAV indexing) -- see
 * loop_instruction() in svga_tgsi_vgpu10.c -- which isn't implemented.
 */
static bool
get_image_unit(nir_intrinsic_instr *instr, unsigned *unit)
{
   if (!nir_src_is_const(instr->src[0])) {
      debug_printf("svga_nir_to_dxbc: indirectly indexed image array not "
                   "implemented\n");
      assert(!"svga_nir_to_dxbc: indirect image index");
      return false;
   }

   *unit = nir_intrinsic_range_base(instr) + nir_src_as_uint(instr->src[0]);
   return true;
}


/**
 * Translate image_load/store/atomic/atomic_swap/size to VGPU10's typed-UAV
 * instructions, matching TGSI's TGSI_FILE_IMAGE handling in
 * emit_load_instruction()/emit_store_instruction()/emit_atomic_instruction()/
 * emit_resq() in svga_tgsi_vgpu10.c.
 */
static bool
emit_image_load_store(struct svga_ntd_emitter *emit,
                      nir_intrinsic_instr *instr)
{
   unsigned unit;
   unsigned uav_index;
   nir_legacy_src chased;
   struct svga_ureg_src coord;

   if (!get_image_unit(instr, &unit))
      return false;

   assert(unit < PIPE_MAX_SHADER_IMAGES);
   uav_index = emit->key.images[unit].uav_index;
   assert(uav_index != SVGA3D_INVALID_ID);

   if (instr->intrinsic != nir_intrinsic_image_size &&
       nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_MS) {
      /* D3D11 UAVs can't be multisampled in the first place; this would
       * need the sample index merged into the coordinate the way
       * nir_to_tgsi.c's ntt_emit_image_load_store() does for drivers that
       * can.
       */
      debug_printf("svga_nir_to_dxbc: multisample image not implemented\n");
      assert(!"svga_nir_to_dxbc: multisample image");
      return false;
   }

   if (instr->intrinsic != nir_intrinsic_image_size) {
      chased = nir_legacy_chase_src(&instr->src[1]);
      coord = get_src(emit, &chased);

      if (emit->key.images[unit].is_single_layer &&
          emit->key.images[unit].resource_target == PIPE_TEXTURE_3D) {
         /* For a non-layered view of a 3D texture the z of the address
          * must be 0, see emit_uav_addr_offset() in svga_tgsi_vgpu10.c.
          */
         struct svga_ureg_dst tmp =
            svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                              get_internal_temp_index(emit));
         struct svga_ureg_dst tmp_z = svga_ureg_dst_writemask(
            tmp, VGPU10_OPERAND_4_COMPONENT_MASK_Z);
         struct svga_ureg_src zero = get_imm1i(emit, 0);

         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                        1, &tmp, 1, &coord);
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                        1, &tmp_z, 1, &zero);
         coord = svga_ureg_src(tmp);
      }
   }

   switch (instr->intrinsic) {
   case nir_intrinsic_image_load: {
      nir_legacy_dest dest = nir_legacy_chase_dest(&instr->def);
      struct svga_ureg_dst dst = get_dst(emit, &dest);
      struct svga_ureg_src srcs[2];

      srcs[0] = coord;
      srcs[1] = svga_new_ureg_src(VGPU10_OPERAND_TYPE_UAV, uav_index);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_LD_UAV_TYPED,
                                     1, &dst, 2, srcs);
      return true;
   }

   case nir_intrinsic_image_store: {
      struct svga_ureg_dst dst =
         svga_new_ureg_dst(VGPU10_OPERAND_TYPE_UAV, uav_index);
      struct svga_ureg_src srcs[2];

      /* image_store has no WRITE_MASK index at all -- imageStore() always
       * writes a full value, there is no partial-component-write concept
       * at the NIR level for images (unlike store_shared/store_ssbo) --
       * so the destination's default .xyzw mask from svga_new_ureg_dst()
       * is always correct here.
       */
      chased = nir_legacy_chase_src(&instr->src[3]);
      srcs[0] = coord;
      srcs[1] = get_src(emit, &chased);

      /* The value may have been shrunk to the components the format has
       * (nir_opt_shrink_stores); the channels of the register past those
       * hold whatever was last written there. Repeat the last component
       * into them, as TGSI does with its .xxxx for a one-channel format.
       */
      unsigned n = nir_src_num_components(instr->src[3]);
      if (n < 4) {
         unsigned s[4];
         for (unsigned c = 0; c < 4; c++)
            s[c] = MIN2(c, n - 1);
         srcs[1] = svga_ureg_src_swizzle(srcs[1], s[0], s[1], s[2], s[3]);
      }

      svga_dxbc_emit_instruction_opn(emit->module,
                                     VGPU10_OPCODE_STORE_UAV_TYPED,
                                     1, &dst, 2, srcs);
      return true;
   }

   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap: {
      bool is_swap = instr->intrinsic == nir_intrinsic_image_atomic_swap;
      VGPU10_OPCODE_TYPE opcode;
      nir_legacy_dest dest;
      struct svga_ureg_dst dst;
      struct svga_ureg_src mem = svga_ureg_src_scalar(
         svga_new_ureg_src(VGPU10_OPERAND_TYPE_UAV, uav_index), 0);
      struct svga_ureg_src srcs[4];
      unsigned num_srcs = 0;

      if (emit->key.images[unit].return_type == VGPU10_RETURN_TYPE_FLOAT &&
          !is_swap) {
         /* Only exchange is defined for a float image; GLSL wouldn't
          * generate any other atomic op against one. Matches emit_atomic()
          * in svga_tgsi_vgpu10.c, which silently skips the instruction.
          */
         return true;
      }

      switch (nir_intrinsic_atomic_op(instr)) {
      case nir_atomic_op_iadd:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_IADD;
         break;
      case nir_atomic_op_imin:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_IMIN;
         break;
      case nir_atomic_op_imax:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_IMAX;
         break;
      case nir_atomic_op_umin:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_UMIN;
         break;
      case nir_atomic_op_umax:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_UMAX;
         break;
      case nir_atomic_op_iand:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_AND;
         break;
      case nir_atomic_op_ior:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_OR;
         break;
      case nir_atomic_op_ixor:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_XOR;
         break;
      case nir_atomic_op_xchg:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_EXCH;
         break;
      case nir_atomic_op_cmpxchg:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_CMP_EXCH;
         break;
      default:
         debug_printf("svga_nir_to_dxbc: image atomic op %d not "
                      "implemented\n", nir_intrinsic_atomic_op(instr));
         assert(!"svga_nir_to_dxbc: unimplemented image atomic op");
         return false;
      }

      dest = nir_legacy_chase_dest(&instr->def);
      dst = get_dst(emit, &dest);

      srcs[num_srcs++] = mem;
      srcs[num_srcs++] = coord;

      /* The sources are the image, coordinate and sample, then the data
       * (and for the swap the second data).
       */
      chased = nir_legacy_chase_src(&instr->src[3]);
      srcs[num_srcs++] = svga_ureg_src_scalar(get_src(emit, &chased), 0);

      if (is_swap) {
         chased = nir_legacy_chase_src(&instr->src[4]);
         srcs[num_srcs++] = svga_ureg_src_scalar(get_src(emit, &chased), 0);
      }

      svga_dxbc_emit_instruction_opn(emit->module, opcode, 1, &dst,
                                     num_srcs, srcs);
      return true;
   }

   case nir_intrinsic_image_size: {
      nir_legacy_dest dest = nir_legacy_chase_dest(&instr->def);
      struct svga_ureg_dst dst = get_dst(emit, &dest);
      struct svga_ureg_src lod = get_imm1i(emit, 0);

      struct svga_ureg_src uav =
         svga_new_ureg_src(VGPU10_OPERAND_TYPE_UAV, uav_index);

      if (nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_CUBE &&
          nir_intrinsic_image_array(instr)) {
         /* The device reports the faces of a cube array, not its cubes,
          * so the driver passes the size in a constant instead, like
          * emit_resq() in svga_tgsi_vgpu10.c.
          */
         struct svga_ureg_src size =
            svga_new_ureg_src(VGPU10_OPERAND_TYPE_CONSTANT_BUFFER,
                              emit->nir->num_uniforms +
                              emit->const_offsets->image_size + unit);

         size = svga_ureg_src_dimension_index(size, 0, 0);
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                        1, &dst, 1, &size);
         return true;
      }

      if (nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_BUF) {
         /* RESINFO cannot query a buffer image, BUFINFO is used instead,
          * as emit_resq() does in svga_tgsi_vgpu10.c.
          */
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_BUFINFO,
                                        1, &dst, 1, &uav);
         return true;
      }

      svga_dxbc_emit_resinfo_instruction(emit->module, &dst, &uav, &lod);
      return true;
   }

   default:
      debug_printf("svga_nir_to_dxbc: image intrinsic '%s' not "
                   "implemented\n",
                   nir_intrinsic_infos[instr->intrinsic].name);
      assert(!"svga_nir_to_dxbc: unimplemented image intrinsic");
      return false;
   }
}


/**
 * Resolve a load_ssbo/store_ssbo/ssbo_atomic(_swap)/get_ssbo_size's
 * buffer-index source to the uav_index declared for it. Only a
 * compile-time-constant index is supported for now, for the same reason
 * as get_image_unit().
 */
static bool
get_ssbo_index(nir_intrinsic_instr *instr, unsigned src, unsigned *index)
{
   if (!nir_src_is_const(instr->src[src])) {
      debug_printf("svga_nir_to_dxbc: indirectly indexed shader buffer "
                   "array not implemented\n");
      assert(!"svga_nir_to_dxbc: indirect shader buffer index");
      return false;
   }

   *index = nir_src_as_uint(instr->src[src]);
   assert(*index < PIPE_MAX_SHADER_BUFFERS);
   return true;
}


static bool
get_ssbo_uav_index(nir_intrinsic_instr *instr, unsigned src,
                   unsigned *uav_index, struct svga_ntd_emitter *emit)
{
   unsigned index;

   if (!get_ssbo_index(instr, src, &index))
      return false;

   *uav_index = emit->key.shader_buf_uav_index[index];
   assert(*uav_index != SVGA3D_INVALID_ID);
   return true;
}


/**
 * Translate load_ssbo/store_ssbo to LD_RAW/STORE_RAW against the SSBO's
 * UAV, the byte-addressed-buffer counterpart of emit_mem()'s thread group
 * shared memory handling. Matches TGSI_FILE_BUFFER handling in
 * emit_load_instruction()/emit_store_instruction() in svga_tgsi_vgpu10.c.
 */
static bool
emit_ssbo_load_store(struct svga_ntd_emitter *emit,
                     nir_intrinsic_instr *instr)
{
   bool is_store = instr->intrinsic == nir_intrinsic_store_ssbo;
   unsigned uav_index;
   struct svga_ureg_src uav;
   nir_legacy_src chased;
   struct svga_ureg_src addr;
   struct svga_ureg_src srcs[2];

   unsigned index;

   if (!get_ssbo_index(instr, is_store ? 1 : 0, &index))
      return false;

   if (!is_store && (emit->ssbo.raw_bufs & (UINT64_C(1) << index))) {
      /* Read through the raw SRV. */
      nir_legacy_dest dest = nir_legacy_chase_dest(&instr->def);
      struct svga_ureg_dst dst = get_dst(emit, &dest);
      struct svga_ureg_src raw_srcs[2];

      chased = nir_legacy_chase_src(&instr->src[1]);
      raw_srcs[0] = svga_ureg_src_scalar(get_src(emit, &chased), 0);
      raw_srcs[1] = svga_new_ureg_src(
         VGPU10_OPERAND_TYPE_RESOURCE,
         index + emit->ssbo.raw_buf_srv_start_index);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_LD_RAW,
                                     1, &dst, 2, raw_srcs);
      return true;
   }

   if (!get_ssbo_uav_index(instr, is_store ? 1 : 0, &uav_index, emit))
      return false;

   uav = svga_new_ureg_src(VGPU10_OPERAND_TYPE_UAV, uav_index);

   chased = nir_legacy_chase_src(&instr->src[is_store ? 2 : 1]);
   addr = svga_ureg_src_scalar(get_src(emit, &chased), 0);

   if (is_store) {
      unsigned write_mask = nir_intrinsic_write_mask(instr);
      bool is_64 = nir_src_bit_size(instr->src[0]) == 64;

      /* A double takes two channels. */
      if (is_64)
         write_mask = get_64bit_writemask(write_mask);

      chased = nir_legacy_chase_src(&instr->src[0]);
      emit_store_raw_runs(emit, svga_ureg_dst(uav), addr,
                          get_src(emit, &chased), write_mask);
   } else {
      nir_legacy_dest dest = nir_legacy_chase_dest(&instr->def);
      struct svga_ureg_dst dst = get_dst(emit, &dest);

      srcs[0] = addr;
      srcs[1] = uav;
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_LD_RAW,
                                     1, &dst, 2, srcs);
   }

   return true;
}


/**
 * Translate ssbo_atomic/ssbo_atomic_swap to an IMM_ATOMIC_* instruction
 * against the SSBO's UAV. Same opcode mapping and operand order as
 * emit_shared_atomic(); matches TGSI_FILE_BUFFER handling in
 * emit_atomic_instruction() in svga_tgsi_vgpu10.c.
 */
static bool
emit_ssbo_atomic(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   bool is_swap = instr->intrinsic == nir_intrinsic_ssbo_atomic_swap;
   unsigned uav_index;
   VGPU10_OPCODE_TYPE opcode;
   nir_legacy_dest dest;
   nir_legacy_src chased;
   struct svga_ureg_dst dst;
   struct svga_ureg_src mem;
   struct svga_ureg_src srcs[4];
   unsigned num_srcs = 0;

   if (!get_ssbo_uav_index(instr, 0, &uav_index, emit))
      return false;

   switch (nir_intrinsic_atomic_op(instr)) {
   case nir_atomic_op_iadd:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_IADD;
      break;
   case nir_atomic_op_imin:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_IMIN;
      break;
   case nir_atomic_op_imax:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_IMAX;
      break;
   case nir_atomic_op_umin:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_UMIN;
      break;
   case nir_atomic_op_umax:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_UMAX;
      break;
   case nir_atomic_op_iand:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_AND;
      break;
   case nir_atomic_op_ior:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_OR;
      break;
   case nir_atomic_op_ixor:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_XOR;
      break;
   case nir_atomic_op_xchg:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_EXCH;
      break;
   case nir_atomic_op_cmpxchg:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_CMP_EXCH;
      break;
   default:
      debug_printf("svga_nir_to_dxbc: shader buffer atomic op %d not "
                   "implemented\n", nir_intrinsic_atomic_op(instr));
      assert(!"svga_nir_to_dxbc: unimplemented shader buffer atomic op");
      return false;
   }

   mem = svga_ureg_src_scalar(
      svga_new_ureg_src(VGPU10_OPERAND_TYPE_UAV, uav_index), 0);

   dest = nir_legacy_chase_dest(&instr->def);
   dst = get_dst(emit, &dest);

   srcs[num_srcs++] = mem;

   chased = nir_legacy_chase_src(&instr->src[1]);
   srcs[num_srcs++] = svga_ureg_src_scalar(get_src(emit, &chased), 0);

   chased = nir_legacy_chase_src(&instr->src[2]);
   srcs[num_srcs++] = svga_ureg_src_scalar(get_src(emit, &chased), 0);

   if (is_swap) {
      chased = nir_legacy_chase_src(&instr->src[3]);
      srcs[num_srcs++] = svga_ureg_src_scalar(get_src(emit, &chased), 0);
   }

   svga_dxbc_emit_instruction_opn(emit->module, opcode, 1, &dst,
                                  num_srcs, srcs);

   return true;
}


/**
 * Translate get_ssbo_size to BUFINFO against the SSBO's UAV, matching
 * emit_resq()'s TGSI_TEXTURE_BUFFER case in svga_tgsi_vgpu10.c (raw
 * buffers are sized with BUFINFO rather than RESINFO).
 */
static bool
emit_get_ssbo_size(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   unsigned uav_index;
   nir_legacy_dest dest;
   struct svga_ureg_dst dst;
   struct svga_ureg_src uav;

   if (!get_ssbo_uav_index(instr, 0, &uav_index, emit))
      return false;

   dest = nir_legacy_chase_dest(&instr->def);
   dst = get_dst(emit, &dest);
   uav = svga_new_ureg_src(VGPU10_OPERAND_TYPE_UAV, uav_index);

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_BUFINFO,
                                  1, &dst, 1, &uav);

   return true;
}


/**
 * Translate GLSL atomic_uint access to VGPU10's raw-UAV instructions,
 * matching TGSI_FILE_HW_ATOMIC handling in svga_tgsi_vgpu10.c. Unlike
 * images/SSBOs, the buffer index (nir_intrinsic_base()) is always a
 * compile-time constant -- gl_nir_lower_atomics() bakes it in when
 * lowering away the atomic_uint variable, see gl_nir_lower_atomics.c --
 * so there is no indirect-indexing case to defer here.
 *
 * atomic_counter_inc/post_dec have no explicit value operand (GLSL always
 * adds/subtracts exactly 1); nir_to_tgsi.c's ntt_emit_mem() synthesizes
 * the same +1/-1 immediate for them, mapping both to a plain add, same as
 * here. atomic_counter_pre_dec is not handled: svga_nir_lower_atomic_pre_dec
 * (run whenever nir->info.num_abos != 0, see svga_shader_nir.c) rewrites it
 * to post_dec before this ever runs.
 */
static bool
emit_atomic_counter(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   unsigned buf_index = nir_intrinsic_base(instr);
   unsigned uav_index;
   nir_legacy_src chased;
   struct svga_ureg_src addr;
   nir_legacy_dest dest;
   struct svga_ureg_dst dst;
   struct svga_ureg_src mem;
   VGPU10_OPCODE_TYPE opcode;
   struct svga_ureg_src srcs[4];
   unsigned num_srcs = 0;

   assert(buf_index < PIPE_MAX_HW_ATOMIC_BUFFERS);
   uav_index = emit->key.atomic_buf_uav_index[buf_index];
   assert(uav_index != SVGA3D_INVALID_ID);

   chased = nir_legacy_chase_src(&instr->src[0]);
   addr = svga_ureg_src_scalar(get_src(emit, &chased), 0);

   dest = nir_legacy_chase_dest(&instr->def);
   dst = get_dst(emit, &dest);

   if (instr->intrinsic == nir_intrinsic_atomic_counter_read) {
      struct svga_ureg_src load_srcs[2];

      load_srcs[0] = addr;
      load_srcs[1] = svga_new_ureg_src(VGPU10_OPERAND_TYPE_UAV, uav_index);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_LD_RAW,
                                     1, &dst, 2, load_srcs);
      return true;
   }

   mem = svga_ureg_src_scalar(
      svga_new_ureg_src(VGPU10_OPERAND_TYPE_UAV, uav_index), 0);
   srcs[num_srcs++] = mem;
   srcs[num_srcs++] = addr;

   switch (instr->intrinsic) {
   case nir_intrinsic_atomic_counter_inc:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_IADD;
      srcs[num_srcs++] = get_imm1i(emit, 1);
      break;

   case nir_intrinsic_atomic_counter_post_dec:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_IADD;
      srcs[num_srcs++] = get_imm1i(emit, -1);
      break;

   case nir_intrinsic_atomic_counter_comp_swap:
      opcode = VGPU10_OPCODE_IMM_ATOMIC_CMP_EXCH;
      chased = nir_legacy_chase_src(&instr->src[1]);
      srcs[num_srcs++] = svga_ureg_src_scalar(get_src(emit, &chased), 0);
      chased = nir_legacy_chase_src(&instr->src[2]);
      srcs[num_srcs++] = svga_ureg_src_scalar(get_src(emit, &chased), 0);
      break;

   default:
      switch (instr->intrinsic) {
      case nir_intrinsic_atomic_counter_add:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_IADD;
         break;
      case nir_intrinsic_atomic_counter_min:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_IMIN;
         break;
      case nir_intrinsic_atomic_counter_max:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_IMAX;
         break;
      case nir_intrinsic_atomic_counter_and:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_AND;
         break;
      case nir_intrinsic_atomic_counter_or:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_OR;
         break;
      case nir_intrinsic_atomic_counter_xor:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_XOR;
         break;
      case nir_intrinsic_atomic_counter_exchange:
         opcode = VGPU10_OPCODE_IMM_ATOMIC_EXCH;
         break;
      default:
         debug_printf("svga_nir_to_dxbc: atomic counter intrinsic '%s' not "
                      "implemented\n",
                      nir_intrinsic_infos[instr->intrinsic].name);
         assert(!"svga_nir_to_dxbc: unimplemented atomic counter intrinsic");
         return false;
      }
      chased = nir_legacy_chase_src(&instr->src[1]);
      srcs[num_srcs++] = svga_ureg_src_scalar(get_src(emit, &chased), 0);
      break;
   }

   svga_dxbc_emit_instruction_opn(emit->module, opcode, 1, &dst,
                                  num_srcs, srcs);
   return true;
}


/**
 * Translate a combined execution/memory barrier to a single SYNC
 * instruction. NIR carries both an execution scope and a memory scope on
 * one intrinsic, and VGPU10's SYNC instruction likewise expresses both in
 * one set of flags -- unlike TGSI, which splits them into separate
 * BARRIER/MEMBAR opcodes that both lower to the same SYNC instruction
 * anyway (see emit_barrier()/emit_memory_barrier() in svga_tgsi_vgpu10.c).
 */
static bool
emit_barrier(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   nir_variable_mode modes = nir_intrinsic_memory_modes(instr);
   bool threads_in_group = false;
   bool thread_group_shared = false;
   bool uav_memory_group = false;
   bool uav_memory_global = false;

   assert(emit->version >= 50);

   if (emit->unit == MESA_SHADER_TESS_CTRL) {
      /* The SM5 device has no BARRIER in a hull shader, and the phases
       * already give the ordering GLSL relies on, so skip it and carry
       * on with the rest of the shader.
       */
      debug_printf("svga_nir_to_dxbc: barrier is not supported in a "
                   "tessellation control shader\n");
      return true;
   }

   if (nir_intrinsic_memory_scope(instr) != SCOPE_NONE) {
      if (emit->unit == MESA_SHADER_COMPUTE) {
         if (modes & (nir_var_mem_ssbo | nir_var_mem_global | nir_var_image))
            uav_memory_global = true;
         else if (nir_intrinsic_memory_scope(instr) == SCOPE_WORKGROUP)
            uav_memory_group = true;

         if (modes & nir_var_mem_shared)
            thread_group_shared = true;
      } else if (modes & (nir_var_mem_ssbo | nir_var_mem_global |
                          nir_var_image)) {
         /* Graphics stages only have the global UAV sync available. */
         uav_memory_global = true;
      }
   }

   if (nir_intrinsic_execution_scope(instr) != SCOPE_NONE) {
      assert(emit->unit == MESA_SHADER_COMPUTE);
      threads_in_group = true;
   }

   assert(threads_in_group || thread_group_shared || uav_memory_group ||
          uav_memory_global);

   svga_dxbc_emit_sync_instruction(emit->module, threads_in_group,
                                   thread_group_shared, uav_memory_group,
                                   uav_memory_global);

   return true;
}


/**
 * The operand selecting an element of a sampler array, or false if the
 * instruction names its sampler statically.
 */
static bool
get_tex_array_index(struct svga_ntd_emitter *emit, nir_tex_instr *instr,
                    struct svga_ureg_src *index)
{
   int i = nir_tex_instr_src_index(instr, nir_tex_src_sampler_offset);

   if (i < 0) {
      i = nir_tex_instr_src_index(instr, nir_tex_src_texture_offset);
      if (i < 0) {
         return false;
      }
   }

   nir_legacy_src chased = nir_legacy_chase_src(&instr->src[i].src);
   *index = svga_ureg_src_scalar(get_src(emit, &chased), 0);
   return true;
}


/**
 * VGPU10 names the texture and sampler in the instruction, so a
 * dynamically indexed array is flattened into a chain
 *
 *    if (index == 0) { op(tex[0]) } else if (index == 1) { op(tex[1]) } ...
 *
 * This opens the "if (index == i)" for element i, and
 * end_sampler_array_chain() closes the whole chain once every element
 * has been emitted.
 */
static void
begin_sampler_array_element(struct svga_ntd_emitter *emit, unsigned i,
                            struct svga_ureg_src index,
                            struct svga_ureg_dst tmp)
{
   struct svga_ureg_src src[2];
   struct svga_ureg_src cond;

   if (i > 0) {
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ELSE,
                                     0, NULL, 0, NULL);
   }

   src[0] = index;
   src[1] = get_imm1i(emit, i);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_IEQ,
                                  1, &tmp, 2, src);

   cond = svga_ureg_src_scalar(svga_ureg_src(tmp), 0);
   svga_dxbc_emit_if_instruction(emit->module, &cond);
}


static void
end_sampler_array_chain(struct svga_ntd_emitter *emit, unsigned count)
{
   for (unsigned i = 0; i < count; i++) {
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ENDIF,
                                     0, NULL, 0, NULL);
   }
}


static unsigned
get_sampler_array_len(const struct svga_ntd_emitter *emit,
                      const nir_tex_instr *instr)
{
   return MAX2(emit->sampler.len[instr->texture_index], 1);
}


/**
 * Returns the given source of a texture instruction.
 */
static struct svga_ureg_src
get_tex_src(struct svga_ntd_emitter *emit, nir_tex_instr *instr,
            nir_tex_src_type type)
{
   int index = nir_tex_instr_src_index(instr, type);

   assert(index >= 0);

   nir_legacy_src chased = nir_legacy_chase_src(&instr->src[index].src);

   return get_src(emit, &chased);
}


static struct svga_ureg_src
swizzle_coord(struct svga_ureg_src src, unsigned num_components)
{
   assert(num_components >= 1 && num_components <= 4);

   const int last = num_components - 1;

   return svga_ureg_src_swizzle(src, 0, MIN2(1, last), MIN2(2, last),
                                MIN2(3, last));
}


/**
 * Reads back a constant texel offset that alloc_immediates() put in the
 * immediate buffer, so it can be folded into the sample instruction's
 * opcode token instead of being passed as an operand.
 */
static void
get_tex_offsets(struct svga_ntd_emitter *emit, nir_tex_instr *instr,
                int offsets[3])
{
   if (nir_tex_instr_src_index(instr, nir_tex_src_offset) < 0)
      return;

   struct svga_ureg_src src = get_tex_src(emit, instr, nir_tex_src_offset);

   /* VGPU10 only has room for a constant offset in the opcode token, so
    * the value has to have reached us as an immediate.
    */
   assert(src.Type == VGPU10_OPERAND_TYPE_IMMEDIATE_CONSTANT_BUFFER);

   unsigned base = src.Index * 4;
   assert(base + 3 < emit->num_immediates);

   const union svga_ureg_immediate_data *imm = &emit->immediates[base];

   offsets[0] = imm[src.SwizzleX].Int;
   offsets[1] = imm[src.SwizzleY].Int;
   offsets[2] = imm[src.SwizzleZ].Int;
}


/**
 * Handles txs and query_levels, which both come from RESINFO.
 */
static bool
emit_txs(struct svga_ntd_emitter *emit, nir_tex_instr *instr)
{
   unsigned unit = instr->texture_index;

   SVGA_DBG(DEBUG_NIR, "emit_txs\n");

   nir_legacy_dest chased = nir_legacy_chase_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased);

   if (emit->key.tex[unit].target == PIPE_BUFFER) {
      /* RESINFO cannot query a buffer texture, so the driver passes its
       * size in a shader constant instead.
       */
      struct svga_ureg_src size =
         svga_new_ureg_src(VGPU10_OPERAND_TYPE_CONSTANT_BUFFER,
                           emit->offsets.texbuf_size[unit]);

      size = svga_ureg_src_dimension_index(size, 0, 0);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                     1, &dst, 1, &size);
      return true;
   }

   struct svga_ureg_src lod =
      svga_ureg_src_scalar(get_tex_src(emit, instr, nir_tex_src_lod), 0);
   struct svga_ureg_dst res_dst = dst;

   /* The level count comes back in .w of the query result. */
   if (instr->op == nir_texop_query_levels) {
      res_dst = svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                                  get_internal_temp_index(emit));
   }

   struct svga_ureg_src array_index;

   if (get_tex_array_index(emit, instr, &array_index)) {
      unsigned count = get_sampler_array_len(emit, instr);
      struct svga_ureg_dst tmp =
         svga_ureg_dst_writemask(
            svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                              get_internal_temp_index(emit)),
            TGSI_WRITEMASK_X);

      for (unsigned i = 0; i < count; i++) {
         begin_sampler_array_element(emit, i, array_index, tmp);
         struct svga_ureg_src resource =
            svga_new_ureg_src(VGPU10_OPERAND_TYPE_RESOURCE, unit + i);
         svga_dxbc_emit_resinfo_instruction(emit->module, &res_dst,
                                            &resource, &lod);
      }
      end_sampler_array_chain(emit, count);
   } else {
      struct svga_ureg_src resource =
         svga_new_ureg_src(VGPU10_OPERAND_TYPE_RESOURCE, unit);
      svga_dxbc_emit_resinfo_instruction(emit->module, &res_dst, &resource,
                                         &lod);
   }

   if (instr->op == nir_texop_query_levels) {
      struct svga_ureg_src src =
         svga_ureg_src_scalar(svga_ureg_src(res_dst), 3);

      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                     1, &dst, 1, &src);
   }

   return true;
}


/**
 * Handles tg4 (textureGather).
 */
static bool
emit_tg4(struct svga_ntd_emitter *emit, nir_tex_instr *instr)
{
   unsigned unit = instr->texture_index;
   const struct svga_compile_key *key = &emit->key;
   enum pipe_swizzle select;

   SVGA_DBG(DEBUG_NIR, "emit_tg4\n");

   /* Gather returns one channel of each of four texels, so the view
    * swizzle picks the channel here rather than reordering a result.
    */
   if (emit->version >= 50) {
      switch (instr->component) {
      case 0:
         select = key->tex[unit].swizzle_r;
         break;
      case 1:
         select = key->tex[unit].swizzle_g;
         break;
      case 2:
         select = key->tex[unit].swizzle_b;
         break;
      case 3:
         select = key->tex[unit].swizzle_a;
         break;
      default:
         assert(!"svga_nir_to_dxbc: bad gather component");
         return false;
      }
   } else {
      /* SM4.1 gathers the red channel only, and the driver reports a
       * single gather component. As on the TGSI path, gather when the
       * view swizzles red to red; any other channel reads as a constant
       * of a single channel texture: 1 for alpha, otherwise 0.
       */
      switch (key->tex[unit].swizzle_r) {
      case PIPE_SWIZZLE_X:
         select = PIPE_SWIZZLE_X;
         break;
      case PIPE_SWIZZLE_W:
      case PIPE_SWIZZLE_1:
         select = PIPE_SWIZZLE_1;
         break;
      default:
         select = PIPE_SWIZZLE_0;
         break;
      }
   }

   nir_legacy_dest chased = nir_legacy_chase_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased);

   /* A channel swizzled to a constant needs no gather at all. */
   if (select == PIPE_SWIZZLE_0 || select == PIPE_SWIZZLE_1) {
      struct svga_ureg_src src =
         get_imm1f(emit, select == PIPE_SWIZZLE_1 ? 1.0f : 0.0f);

      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                     1, &dst, 1, &src);
      return true;
   }

   struct svga_ureg_src offset;
   struct svga_ureg_src ref;
   const struct svga_ureg_src *poffset = NULL;
   const struct svga_ureg_src *pref = NULL;
   VGPU10_OPCODE_TYPE opcode;

   if (emit->version >= 50) {
      if (nir_tex_instr_src_index(instr, nir_tex_src_offset) >= 0) {
         offset = get_tex_src(emit, instr, nir_tex_src_offset);
         poffset = &offset;
         opcode = instr->is_shadow ? VGPU10_OPCODE_GATHER4_PO_C
                                   : VGPU10_OPCODE_GATHER4_PO;
      } else {
         opcode = instr->is_shadow ? VGPU10_OPCODE_GATHER4_C
                                   : VGPU10_OPCODE_GATHER4;
      }
   } else {
      /* Before SM5 there is only the plain form. */
      opcode = VGPU10_OPCODE_GATHER4;
   }

   if (nir_tex_instr_src_index(instr, nir_tex_src_comparator) >= 0) {
      ref = svga_ureg_src_scalar(
               get_tex_src(emit, instr, nir_tex_src_comparator), 0);
      pref = &ref;
   }

   struct svga_ureg_src texcoord =
      swizzle_coord(get_tex_src(emit, instr, nir_tex_src_coord),
                    instr->coord_components);
   struct svga_ureg_src sampler =
      svga_new_ureg_src(VGPU10_OPERAND_TYPE_SAMPLER,
                        get_sampler_index(emit, instr->sampler_index));

   /* The sampler's swizzle is what selects the gathered channel. */
   sampler = svga_ureg_src_swizzle(sampler, select, select, select, select);

   struct svga_ureg_src array_index;

   if (get_tex_array_index(emit, instr, &array_index)) {
      unsigned count = get_sampler_array_len(emit, instr);
      struct svga_ureg_dst tmp =
         svga_ureg_dst_writemask(
            svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                              get_internal_temp_index(emit)),
            TGSI_WRITEMASK_X);

      for (unsigned i = 0; i < count; i++) {
         struct svga_ureg_src elem_sampler = sampler;

         elem_sampler.Index = get_sampler_index(emit,
                                                instr->sampler_index + i);
         begin_sampler_array_element(emit, i, array_index, tmp);
         svga_dxbc_emit_tg4_instruction(emit->module, opcode, &dst,
                                        &texcoord, unit + i, &elem_sampler,
                                        pref, poffset);
      }
      end_sampler_array_chain(emit, count);
   } else {
      svga_dxbc_emit_tg4_instruction(emit->module, opcode, &dst, &texcoord,
                                     unit, &sampler, pref, poffset);
   }

   return true;
}


/**
 * textureSamples(). VGPU10 has no instruction for it, but the sample count
 * of every bound view is part of the compile key, so it is a constant.
 */
static bool
emit_texture_samples(struct svga_ntd_emitter *emit, nir_tex_instr *instr)
{
   nir_legacy_dest chased = nir_legacy_chase_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased);
   struct svga_ureg_src samples =
      get_imm1i(emit, MAX2(emit->key.tex[instr->texture_index].num_samples,
                           1));

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                  1, &dst, 1, &samples);
   return true;
}


/**
 * Whether every sample of a texel is the same. VGPU10 gives no access to
 * the compression metadata that would tell, so always answer "no": a
 * shader using this as a fast path then falls back to fetching each
 * sample, which is correct for compressed and uncompressed data alike.
 */
static bool
emit_samples_identical(struct svga_ntd_emitter *emit, nir_tex_instr *instr)
{
   nir_legacy_dest chased = nir_legacy_chase_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased);
   struct svga_ureg_src no = get_imm1i(emit, 0);

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                  1, &dst, 1, &no);
   return true;
}


/**
 * Translate one NIR texture instruction.
 */
static bool
emit_tex(struct svga_ntd_emitter *emit, nir_tex_instr *instr)
{
   VGPU10_OPCODE_TYPE opcode;
   struct svga_ureg_src extra;
   struct svga_ureg_src ddx, ddy;
   const struct svga_ureg_src *pextra = NULL;
   const struct svga_ureg_src *pddx = NULL;
   const struct svga_ureg_src *pddy = NULL;
   int offsets[3] = { 0, 0, 0 };

   SVGA_DBG(DEBUG_NIR, "emit_tex\n");

   switch (instr->op) {
   case nir_texop_tex:
      /* Keyed off the comparator rather than is_shadow: when the
       * sampler can't do the comparison, svga_nir_lower_tex() has
       * already done it with real instructions and taken the source
       * away, leaving an ordinary sample behind.
       */
      opcode = nir_tex_instr_src_index(instr, nir_tex_src_comparator) >= 0
               ? VGPU10_OPCODE_SAMPLE_C : VGPU10_OPCODE_SAMPLE;
      break;
   case nir_texop_txb:
      opcode = VGPU10_OPCODE_SAMPLE_B;
      break;
   case nir_texop_txl:
      opcode = VGPU10_OPCODE_SAMPLE_L;
      break;
   case nir_texop_txd:
      opcode = VGPU10_OPCODE_SAMPLE_D;
      break;
   case nir_texop_txf:
      opcode = VGPU10_OPCODE_LD;
      break;
   case nir_texop_txf_ms:
      opcode = VGPU10_OPCODE_LD_MS;
      break;
   case nir_texop_lod:
      opcode = VGPU10_OPCODE_LOD;
      break;
   case nir_texop_txs:
   case nir_texop_query_levels:
      return emit_txs(emit, instr);
   case nir_texop_tg4:
      return emit_tg4(emit, instr);
   case nir_texop_texture_samples:
      return emit_texture_samples(emit, instr);
   case nir_texop_samples_identical:
      return emit_samples_identical(emit, instr);
   default:
      /* The remaining ops (txf_ms_fb, the AMD/Intel/NV/AGX/QCOM ones,
       * tex_prefetch, ...) come from Vulkan or from other hardware, and
       * VGPU10 has no equivalent for any of them.
       */
      debug_printf("svga_nir_to_dxbc: nir texture op %d not implemented\n",
                   instr->op);
      assert(!"svga_nir_to_dxbc: unimplemented nir texture op");
      return false;
   }

   if (instr->op == nir_texop_txd) {
      ddx = swizzle_coord(get_tex_src(emit, instr, nir_tex_src_ddx),
                          instr->coord_components);
      ddy = swizzle_coord(get_tex_src(emit, instr, nir_tex_src_ddy),
                          instr->coord_components);
      pddx = &ddx;
      pddy = &ddy;
   } else if (opcode == VGPU10_OPCODE_SAMPLE_C) {
      extra = get_tex_src(emit, instr, nir_tex_src_comparator);
      pextra = &extra;
   } else if (opcode == VGPU10_OPCODE_SAMPLE_L) {
      extra = get_tex_src(emit, instr, nir_tex_src_lod);
      pextra = &extra;
   } else if (opcode == VGPU10_OPCODE_SAMPLE_B) {
      extra = get_tex_src(emit, instr, nir_tex_src_bias);
      pextra = &extra;
   } else if (opcode == VGPU10_OPCODE_LD_MS) {
      extra = get_tex_src(emit, instr, nir_tex_src_ms_index);
      pextra = &extra;
   }

   if (pextra != NULL)
      extra = svga_ureg_src_scalar(extra, 0);

   get_tex_offsets(emit, instr, offsets);

   struct svga_ureg_src texcoord =
      swizzle_coord(get_tex_src(emit, instr, nir_tex_src_coord),
                    instr->coord_components);
   struct svga_ureg_src sampler =
      svga_new_ureg_src(VGPU10_OPERAND_TYPE_SAMPLER,
                        get_sampler_index(emit, instr->sampler_index));

   nir_legacy_dest chased = nir_legacy_chase_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased);

   struct svga_ureg_src array_index;

   if (get_tex_array_index(emit, instr, &array_index)) {
      /* The texture and sampler are named by the instruction rather than
       * by a value, so a dynamic choice is unrolled over the array.
       */
      unsigned count = get_sampler_array_len(emit, instr);
      struct svga_ureg_dst tmp =
         svga_ureg_dst_writemask(
            svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP,
                              get_internal_temp_index(emit)),
            TGSI_WRITEMASK_X);

      for (unsigned i = 0; i < count; i++) {
         struct svga_ureg_src elem_sampler = sampler;

         elem_sampler.Index = get_sampler_index(emit,
                                                instr->sampler_index + i);
         begin_sampler_array_element(emit, i, array_index, tmp);
         svga_dxbc_emit_tex_instruction(emit->module, opcode, &dst,
                                        &texcoord, instr->texture_index + i,
                                        &elem_sampler, pextra, pddx, pddy,
                                        offsets);
      }
      end_sampler_array_chain(emit, count);
   } else {
      svga_dxbc_emit_tex_instruction(emit->module, opcode, &dst, &texcoord,
                                     instr->texture_index, &sampler,
                                     pextra, pddx, pddy, offsets);
   }

   return true;
}


/**
 * gl_TessLevelOuter/gl_TessLevelInner as system values in the domain
 * shader: the levels were gathered into a temp by
 * emit_tes_tessfactor_setup(), laid out the way GLSL reads them.
 */
static bool
emit_load_tess_level(struct svga_ntd_emitter *emit,
                     nir_intrinsic_instr *instr)
{
   bool outer = instr->intrinsic == nir_intrinsic_load_tess_level_outer;
   unsigned temp = outer ? emit->tes.outer.temp_index
                         : emit->tes.inner.temp_index;
   struct svga_ureg_src src;

   if (emit->unit != MESA_SHADER_TESS_EVAL || temp == INVALID_INDEX) {
      debug_printf("svga_nir_to_dxbc: tessellation level not available\n");
      assert(!"svga_nir_to_dxbc: tessellation level not available");
      return false;
   }

   src = svga_new_ureg_src(VGPU10_OPERAND_TYPE_TEMP, temp);
   src = swizzle_by_frac(src, 0, instr->def.num_components);
   store_dst(emit, &instr->def, src);

   return true;
}


/**
 * Handles the system values that VGPU10 exposes as a dedicated input
 * register.
 *
 * Others never reach here because a lowering pass rewrites them first:
 * a fragment shader's primitive id becomes an ordinary input
 * (svga_nir_lower_primid_sysval_to_input), and gl_VertexID is split into
 * vertex_id_zero_base plus base_vertex.
 */
static bool
emit_load_sysval(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   VGPU10_OPERAND_TYPE operandType = VGPU10_OPERAND_TYPE_INPUT;
   gl_system_value sv;
   struct svga_ureg_src src;

   SVGA_DBG(DEBUG_NIR, "emit_load_sysval\n");

   if (instr->intrinsic == nir_intrinsic_load_num_workgroups) {
      /* The dispatch grid size has no VGPU10 input register to read; it
       * was baked into the immediate pool as a compile-time constant by
       * emit_immediates().
       */
      src = get_imm4i(emit, emit->key.cs.grid_size[0],
                      emit->key.cs.grid_size[1],
                      emit->key.cs.grid_size[2], 0);
      store_dst(emit, &instr->def, src);
      return true;
   }

   switch (instr->intrinsic) {
   case nir_intrinsic_load_vertex_id_zero_base:
      sv = SYSTEM_VALUE_VERTEX_ID_ZERO_BASE;
      break;
   case nir_intrinsic_load_instance_id:
      sv = SYSTEM_VALUE_INSTANCE_ID;
      break;
   case nir_intrinsic_load_sample_id:
      sv = SYSTEM_VALUE_SAMPLE_ID;
      break;
   case nir_intrinsic_load_sample_mask_in:
      sv = SYSTEM_VALUE_SAMPLE_MASK_IN;
      operandType = VGPU10_OPERAND_TYPE_INPUT_COVERAGE_MASK;
      break;
   case nir_intrinsic_load_primitive_id:
      sv = SYSTEM_VALUE_PRIMITIVE_ID;
      operandType = VGPU10_OPERAND_TYPE_INPUT_PRIMITIVEID;
      break;
   case nir_intrinsic_load_invocation_id:
      /* Geometry shader instancing, or the control point a hull shader
       * is running for.
       */
      assert(emit->unit == MESA_SHADER_GEOMETRY ||
             emit->unit == MESA_SHADER_TESS_CTRL);
      sv = SYSTEM_VALUE_INVOCATION_ID;
      operandType = emit->unit == MESA_SHADER_TESS_CTRL
         ? VGPU10_OPERAND_TYPE_OUTPUT_CONTROL_POINT_ID
         : VGPU10_OPERAND_TYPE_INPUT_GS_INSTANCE_ID;
      break;
   case nir_intrinsic_load_tess_coord:
      sv = SYSTEM_VALUE_TESS_COORD;
      operandType = VGPU10_OPERAND_TYPE_INPUT_DOMAIN_POINT;
      break;
   /* Compute shader */
   case nir_intrinsic_load_local_invocation_id:
      sv = SYSTEM_VALUE_LOCAL_INVOCATION_ID;
      operandType = VGPU10_OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP;
      break;
   case nir_intrinsic_load_workgroup_id:
      sv = SYSTEM_VALUE_WORKGROUP_ID;
      operandType = VGPU10_OPERAND_TYPE_INPUT_THREAD_GROUP_ID;
      break;
   case nir_intrinsic_load_workgroup_size:
      sv = SYSTEM_VALUE_WORKGROUP_SIZE;
      break;
   case nir_intrinsic_load_local_invocation_index:
      sv = SYSTEM_VALUE_LOCAL_INVOCATION_INDEX;
      operandType = VGPU10_OPERAND_TYPE_INPUT_THREAD_ID_IN_GROUP_FLATTENED;
      break;

   default:
      debug_printf("svga_nir_to_dxbc: system value '%s' not "
                   "implemented\n",
                   nir_intrinsic_infos[instr->intrinsic].name);
      assert(!"svga_nir_to_dxbc: unimplemented system value");
      return false;
   }

   /* The register index comes from the declaration, which is only
    * emitted for the system values NIR says the shader reads.
    */
   assert(BITSET_TEST(emit->nir->info.system_values_read, sv));

   src = svga_new_ureg_src(operandType, emit->sysval_indices[sv]);

   switch (instr->intrinsic) {
   case nir_intrinsic_load_tess_coord:
      if (emit->nir->info.tess._primitive_mode == TESS_PRIMITIVE_TRIANGLES)
         src = svga_ureg_src_swizzle(src, 0, 1, 2, 0); // vDomain.xyz
      else
         src = svga_ureg_src_swizzle(src, 0, 1, 0, 1); // vDomain.xy
      break;
   case nir_intrinsic_load_invocation_id:
      if (emit->unit == MESA_SHADER_TESS_CTRL &&
          !emit->tcs.control_point_phase) {
         /* The fork phase runs once per patch and has no control point
          * id to read, so a reference to it is the constant 0.
          */
         src = get_imm1i(emit, 0);
         break;
      }
      src = svga_ureg_src_scalar(src, 0);
      break;
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_workgroup_id:
      /* uvec3 system values: keep the xyz identity swizzle. */
      src = svga_ureg_src_swizzle(src, 0, 1, 2, 3);
      break;
   default:
      src = svga_ureg_src_scalar(src, 0);
   }

   store_dst(emit, &instr->def, src);

   return true;
}


/**
 * gl_PatchVerticesIn. It is a property of the compile key.
 */
static bool
emit_load_patch_vertices_in(struct svga_ntd_emitter *emit,
                            nir_intrinsic_instr *instr)
{
   assert(emit->unit == MESA_SHADER_TESS_CTRL);

   struct svga_ureg_src src =
      get_imm1i(emit, emit->key.tcs.vertices_per_patch);

   store_dst(emit, &instr->def, src);
   return true;
}


/**
 * Handles terminate, terminate_if and demote.
 *
 * VGPU10/SM5 has one discard-like instruction, DISCARD -- there is no
 * separate demote here the way there is in TGSI (which added a distinct
 * DEMOTE opcode for backends targeting SM6-capable hardware). Both
 * terminate and demote become an unconditionally taken DISCARD.
 *
 * discard_if/demote_if do not reach here: our lowering chain runs
 * nir_lower_discard_if with nir_lower_demote_if_to_cf, which rewrites
 * demote_if to an ordinary "if (cond) demote()". terminate_if survives
 * that pass unchanged, since VGPU10's DISCARD already takes a condition
 * directly and has no need to be turned into control flow first.
 */
static bool
emit_discard(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   struct svga_ureg_src cond;

   SVGA_DBG(DEBUG_NIR, "emit_discard\n");

   switch (instr->intrinsic) {
   case nir_intrinsic_terminate:
   case nir_intrinsic_demote:
      cond = get_imm1i(emit, 1);
      break;

   case nir_intrinsic_terminate_if: {
      nir_legacy_src chased = nir_legacy_chase_src(&instr->src[0]);
      cond = svga_ureg_src_scalar(get_src(emit, &chased), 0);
      break;
   }

   default:
      debug_printf("svga_nir_to_dxbc: '%s' not implemented\n",
                   nir_intrinsic_infos[instr->intrinsic].name);
      assert(!"svga_nir_to_dxbc: unimplemented discard intrinsic");
      return false;
   }

   svga_dxbc_emit_discard_instruction(emit->module, &cond);

   return true;
}


/**
 * True for the deref chains get_deref_offset() can resolve: a bare
 * variable, or one array index on top of it. Nothing in our lowering
 * chain produces a shader_temp deref any deeper than that -- struct
 * fields, arrays of arrays and casts would need combining more than one
 * index level into a single offset, which this does not attempt.
 */
static bool
get_deref_offset(struct svga_ntd_emitter *emit, const nir_deref_instr *deref,
                 int *const_offset, struct svga_ureg_src *addr)
{
   *const_offset = 0;
   *addr = (struct svga_ureg_src) {0};

   if (deref->deref_type == nir_deref_type_var)
      return true;

   if (deref->deref_type != nir_deref_type_array)
      return false;

   if (nir_src_is_const(deref->arr.index))
      *const_offset = nir_src_as_int(deref->arr.index);
   else
      *addr = get_addr_src(emit, deref->arr.index);

   return true;
}


/**
 * Handles load_deref, for a plain (non-indirectly-addressed-out-of-
 * function-scope) shader-scope variable: one that survives
 * nir_lower_locals_to_regs because it is declared nir_var_shader_temp
 * rather than nir_var_function_temp.
 */
static bool
emit_load_deref(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   nir_deref_instr *deref = nir_src_as_deref(instr->src[0]);
   nir_variable *var = nir_deref_instr_get_variable(deref);
   int const_offset;
   struct svga_ureg_src addr;
   struct svga_ureg_src src;

   SVGA_DBG(DEBUG_NIR, "emit_load_deref\n");

   if (!get_deref_offset(emit, deref, &const_offset, &addr)) {
      debug_printf("svga_nir_to_dxbc: deref type %d not implemented\n",
                   deref->deref_type);
      assert(!"svga_nir_to_dxbc: unsupported deref chain");
      return false;
   }

   src = svga_ureg_src(get_var_def(emit, var));
   src.Index += const_offset;

   if (deref->deref_type == nir_deref_type_array &&
       !nir_src_is_const(deref->arr.index))
      src = svga_ureg_src_indirect(src, addr);

   store_dst(emit, &instr->def, src);

   return true;
}


/**
 * Handles store_deref. See emit_load_deref() for which variables reach
 * here.
 */
static bool
emit_store_deref(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   nir_deref_instr *deref = nir_src_as_deref(instr->src[0]);
   nir_variable *var = nir_deref_instr_get_variable(deref);
   int const_offset;
   struct svga_ureg_src addr;
   nir_legacy_src chased;
   struct svga_ureg_src src;
   struct svga_ureg_dst dst;

   SVGA_DBG(DEBUG_NIR, "emit_store_deref\n");

   if (!get_deref_offset(emit, deref, &const_offset, &addr)) {
      debug_printf("svga_nir_to_dxbc: deref type %d not implemented\n",
                   deref->deref_type);
      assert(!"svga_nir_to_dxbc: unsupported deref chain");
      return false;
   }

   chased = nir_legacy_chase_src(&instr->src[1]);
   src = get_src(emit, &chased);

   dst = get_var_def(emit, var);
   dst = svga_ureg_dst_writemask(dst, nir_intrinsic_write_mask(instr));
   dst.Index += const_offset;

   if (deref->deref_type == nir_deref_type_array &&
       !nir_src_is_const(deref->arr.index))
      dst = svga_ureg_dst_indirect(dst, addr);

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                  1, &dst, 1, &src);

   return true;
}


/**
 * Handles the screen-space derivatives.
 *
 * SM5 has separate coarse and fine opcodes; SM4 only has the plain pair,
 * which is free to compute the derivative however it likes. Both coarse
 * and fine collapse onto it there.
 */
static bool
emit_deriv(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   bool fine_grained = emit->version >= 50;
   VGPU10_OPCODE_TYPE opcode;

   SVGA_DBG(DEBUG_NIR, "emit_deriv\n");

   switch (instr->intrinsic) {
   case nir_intrinsic_ddx:
      opcode = VGPU10_OPCODE_DERIV_RTX;
      break;
   case nir_intrinsic_ddx_coarse:
      opcode = fine_grained ? VGPU10_OPCODE_DERIV_RTX_COARSE
                            : VGPU10_OPCODE_DERIV_RTX;
      break;
   case nir_intrinsic_ddx_fine:
      opcode = fine_grained ? VGPU10_OPCODE_DERIV_RTX_FINE
                            : VGPU10_OPCODE_DERIV_RTX;
      break;
   case nir_intrinsic_ddy:
      opcode = VGPU10_OPCODE_DERIV_RTY;
      break;
   case nir_intrinsic_ddy_coarse:
      opcode = fine_grained ? VGPU10_OPCODE_DERIV_RTY_COARSE
                            : VGPU10_OPCODE_DERIV_RTY;
      break;
   case nir_intrinsic_ddy_fine:
      opcode = fine_grained ? VGPU10_OPCODE_DERIV_RTY_FINE
                            : VGPU10_OPCODE_DERIV_RTY;
      break;
   default:
      assert(!"svga_nir_to_dxbc: not a derivative intrinsic");
      return false;
   }

   nir_legacy_src chased_src = nir_legacy_chase_src(&instr->src[0]);
   struct svga_ureg_src src = get_src(emit, &chased_src);
   nir_legacy_dest chased_dst = nir_legacy_chase_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased_dst);

   /* The derivative is per component, but the input register is declared
    * with the components the shader uses, and the device rejects a swizzle
    * that names others. Point the channels that aren't written at one that
    * is.
    */
   unsigned mask = dst.WriteMask ? dst.WriteMask : 0xf;
   unsigned first = ffs(mask) - 1;
   unsigned swz[4];

   for (unsigned i = 0; i < 4; i++)
      swz[i] = (mask & (1u << i)) ? i : first;

   src = svga_ureg_src_swizzle(src, swz[0], swz[1], swz[2], swz[3]);

   svga_dxbc_emit_instruction_opn(emit->module, opcode, 1, &dst, 1, &src);

   return true;
}


/**
 * Emit load_sample_pos intrinsic using VGPU10_OPCODE_SAMPLE_POS,
 * add a 0.5 bias to convert from D3D coords to GL coords.
 */
static void
emit_load_sample_pos(struct svga_ntd_emitter *emit,
                     nir_intrinsic_instr *instr)
{
   SVGA_DBG(DEBUG_NIR,"emit_load_sample_pos \n");

   nir_legacy_dest chased_dst = nir_legacy_chase_dest(&instr->def);
   struct svga_ureg_dst dst = get_dst(emit, &chased_dst);
   struct svga_ureg_src src[2];

   /* tmp = SAMPLE_POS rasterizer sampleIndex */
   unsigned tmp_index = get_internal_temp_index(emit);
   struct svga_ureg_dst tmp_dst =
      svga_new_ureg_dst(VGPU10_OPERAND_TYPE_TEMP, tmp_index);

   src[0] = svga_new_ureg_src(VGPU10_OPERAND_TYPE_RASTERIZER, 0);

   assert(emit->sysval_indices[SYSTEM_VALUE_SAMPLE_ID] > 0);
   src[1] = svga_new_ureg_src(VGPU10_OPERAND_TYPE_INPUT,
                              emit->sysval_indices[SYSTEM_VALUE_SAMPLE_ID]);
   src[1] = svga_ureg_src_scalar(src[1], 0);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_SAMPLE_POS,
                                  1, &tmp_dst, 2, src);

   /* dst = tmp + 0.5 */
   src[0] = svga_ureg_src(tmp_dst);
   src[1] = get_imm1f(emit, 0.5);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ADD,
                                  1, &dst, 2, src);

   free_internal_temp_index(emit);
}


/**
 * Translate one NIR intrinsic.
 */
static bool
emit_intrinsic(struct svga_ntd_emitter *emit, nir_intrinsic_instr *instr)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_per_vertex_input:
      return emit_load_input(emit, instr);

   case nir_intrinsic_load_per_vertex_output:
      return emit_load_output(emit, instr);

   case nir_intrinsic_store_output:
   case nir_intrinsic_store_per_vertex_output:
      return emit_store_output(emit, instr);

   case nir_intrinsic_load_patch_vertices_in:
      return emit_load_patch_vertices_in(emit, instr);

   case nir_intrinsic_barrier:
      return emit_barrier(emit, instr);

   case nir_intrinsic_load_deref:
      return emit_load_deref(emit, instr);

   case nir_intrinsic_store_deref:
      return emit_store_deref(emit, instr);

   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ubo_vec4:
      return emit_load_ubo(emit, instr);

   case nir_intrinsic_load_vertex_id_zero_base:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_invocation_id:
   case nir_intrinsic_load_tess_coord:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_workgroup_size:
   case nir_intrinsic_load_local_invocation_index:
      return emit_load_sysval(emit, instr);

   case nir_intrinsic_load_tess_level_outer:
   case nir_intrinsic_load_tess_level_inner:
      return emit_load_tess_level(emit, instr);

   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_demote:
      return emit_discard(emit, instr);

   case nir_intrinsic_load_vertex_id:
      debug_printf("Unsupported intrinsic %s \n",
                   nir_intrinsic_infos[instr->intrinsic].name);
      return true;

   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      return emit_deriv(emit, instr);

   case nir_intrinsic_load_sample_pos:
      emit_load_sample_pos(emit, instr);
      return true;

   case nir_intrinsic_emit_vertex:
   case nir_intrinsic_end_primitive: {
      /* Only SM5 has the stream-addressed forms. */
      bool sm5 = emit->version >= 50;
      VGPU10_OPCODE_TYPE opcode;

      unsigned stream = nir_intrinsic_stream_id(instr);

      assert(emit->unit == MESA_SHADER_GEOMETRY);

      /* The built-in outputs, so the clip distance copy too, always
       * belong to stream 0.
       */
      if (instr->intrinsic == nir_intrinsic_emit_vertex && stream == 0)
         emit_clip_dist_copy(emit);

      /* Nothing was declared for a stream without outputs, so there is
       * nothing to emit to or cut.
       */
      if (sm5 && !gs_stream_has_outputs(emit, stream))
         return true;

      if (instr->intrinsic == nir_intrinsic_emit_vertex)
         opcode = sm5 ? VGPU10_OPCODE_EMIT_STREAM : VGPU10_OPCODE_EMIT;
      else
         opcode = sm5 ? VGPU10_OPCODE_CUT_STREAM : VGPU10_OPCODE_CUT;

      svga_dxbc_emit_stream_instruction(emit->module, opcode, stream);
      return true;
   }

   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_at_offset:
      /* Consumed by the load_interpolated_input that reads it; the
       * barycentric coordinates themselves are never materialized.
       */
      return true;

   case nir_intrinsic_decl_reg:
   case nir_intrinsic_load_reg:
   case nir_intrinsic_load_reg_indirect:
   case nir_intrinsic_store_reg:
   case nir_intrinsic_store_reg_indirect:
      /* Fully consumed already. decl_reg was read by setup_reg_temp()
       * before the body was walked, to allocate the temp; get_src()/
       * get_dst() chase straight through a load_reg/store_reg at each
       * use via nir_legacy_chase_src()/_dest(), so the register access
       * itself never needs a separate instruction. Same treatment as
       * nir_to_tgsi's ntt_emit_intrinsic().
       */
      return true;

   case nir_intrinsic_load_shared:
   case nir_intrinsic_store_shared:
      return emit_mem(emit, instr);

   case nir_intrinsic_shared_atomic:
   case nir_intrinsic_shared_atomic_swap:
      return emit_shared_atomic(emit, instr);

   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_image_size:
      return emit_image_load_store(emit, instr);

   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_store_ssbo:
      return emit_ssbo_load_store(emit, instr);

   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      return emit_ssbo_atomic(emit, instr);

   case nir_intrinsic_get_ssbo_size:
      return emit_get_ssbo_size(emit, instr);

   case nir_intrinsic_atomic_counter_read:
   case nir_intrinsic_atomic_counter_inc:
   case nir_intrinsic_atomic_counter_post_dec:
   case nir_intrinsic_atomic_counter_add:
   case nir_intrinsic_atomic_counter_min:
   case nir_intrinsic_atomic_counter_max:
   case nir_intrinsic_atomic_counter_and:
   case nir_intrinsic_atomic_counter_or:
   case nir_intrinsic_atomic_counter_xor:
   case nir_intrinsic_atomic_counter_exchange:
   case nir_intrinsic_atomic_counter_comp_swap:
      return emit_atomic_counter(emit, instr);

   default:
      debug_printf("svga_nir_to_dxbc: unimplemented nir intrinsic '%s'\n",
                   nir_intrinsic_infos[instr->intrinsic].name);
      assert(!"svga_nir_to_dxbc: unimplemented nir intrinsic");
      return false;
   }
}


/**
 * Placeholder per-instruction emitter. Doesn't emit real VGPU10 tokens yet
 * -- just prints the DXBC/VGPU10 opcode each NIR instruction would map to,
 * mirroring nir_to_tgsi's per-instruction-type dispatch shape.
 */
/**
 * Jumps. break/continue/return map straight onto zero-operand VGPU10
 * opcodes. The conditional forms (BREAKC/CONTINUEC/RETC) are not used:
 * NIR expresses those as a jump nested inside an if.
 */
static bool
emit_jump(struct svga_ntd_emitter *emit, nir_jump_instr *jump)
{
   switch (jump->type) {
   case nir_jump_break:
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_BREAK,
                                     0, NULL, 0, NULL);
      break;
   case nir_jump_continue:
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_CONTINUE,
                                     0, NULL, 0, NULL);
      break;
   case nir_jump_return:
      if (emit->unit != MESA_SHADER_GEOMETRY)
         emit_clip_dist_copy(emit);
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_RET,
                                     0, NULL, 0, NULL);
      break;
   case nir_jump_halt:
      /* halt terminates the thread; VGPU10 has no distinct opcode, and
       * RET at the end of the shader has the same effect.
       */
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_RET,
                                     0, NULL, 0, NULL);
      break;
   default:
      /* nir_jump_goto/goto_if only appear in unstructured NIR, and
       * nir_jump_abort has no VGPU10 equivalent.
       */
      debug_printf("svga_nir_to_dxbc: unimplemented nir jump type %d\n",
                   jump->type);
      assert(!"svga_nir_to_dxbc: unimplemented nir jump type");
      return false;
   }
   return true;
}


static bool
emit_block(struct svga_ntd_emitter *emit, struct nir_block *block)
{
   SVGA_DBG(DEBUG_NIR, "emit_block\n");

   nir_foreach_instr(instr, block) {
      update_live_temps(emit, instr->index);

      switch (instr->type) {
      case nir_instr_type_alu: {
         nir_alu_instr *alu = nir_instr_as_alu(instr);

         /* abs/negate/saturate that fold into a neighbouring instruction
          * are emitted as that instruction's operand modifier -- by
          * get_alu_src() for abs/negate, and by emit_alu()'s destination
          * handling for saturate. Emitting them here as well would be
          * redundant, and for saturate it would also be wrong: the
          * producer already wrote this instruction's destination.
          */
         if ((alu->op == nir_op_fneg || alu->op == nir_op_fabs) &&
             nir_legacy_float_mod_folds(alu))
            break;

         if (alu->op == nir_op_fsat && nir_legacy_fsat_folds(alu))
            break;

         if (!emit_alu(emit, alu))
            return false;
         break;
      }
      case nir_instr_type_intrinsic:
         if (!emit_intrinsic(emit, nir_instr_as_intrinsic(instr)))
            return false;
         break;
      case nir_instr_type_tex:
         if (!emit_tex(emit, nir_instr_as_tex(instr)))
            return false;
         break;
      case nir_instr_type_jump:
         if (!emit_jump(emit, nir_instr_as_jump(instr)))
            return false;
         break;
      case nir_instr_type_load_const:
         /* Nothing to emit: constants live in the immediate buffer and
          * get_load_const_src() builds an operand for them at each use.
          */
         break;
      case nir_instr_type_undef:
         debug_printf("svga_nir_to_dxbc: stage=%d dxbc opcode for "
                      "nir undef\n", emit->unit);
         break;
      case nir_instr_type_deref:
         /* Nothing to emit: a deref only names a location. The
          * load_deref/store_deref intrinsic that reads or writes through
          * it is what does the work, in emit_load_deref()/
          * emit_store_deref().
          */
         break;
      case nir_instr_type_phi:
      case nir_instr_type_call:
      default:
         /* Not implemented yet; phi should not survive
          * nir_convert_from_ssa, and calls should not survive our
          * lowering chain.
          */
         debug_printf("svga_nir_to_dxbc: stage=%d unhandled nir "
                      "instr type %d\n", emit->unit, instr->type);
         assert(!"svga_nir_to_dxbc: unhandled nir instr type");
         break;
      }

      /* Any scratch temps an expansion took are free again now that the
       * instruction has been emitted. Released here rather than in each
       * handler so none of them can forget to.
       */
      free_internal_temp_index(emit);
   }

   return true;
}


static bool emit_cf_list(struct svga_ntd_emitter *emit,
                         struct exec_list *list);


static bool
emit_if(struct svga_ntd_emitter *emit, struct nir_if *if_stmt)
{
   SVGA_DBG(DEBUG_NIR, "emit_if\n");

   nir_legacy_src chased = nir_legacy_chase_src(&if_stmt->condition);
   struct svga_ureg_src cond = get_src(emit, &chased);

   cond = svga_ureg_src_scalar(cond, 0);

   svga_dxbc_emit_if_instruction(emit->module, &cond);

   if (!emit_cf_list(emit, &if_stmt->then_list))
      return false;

   if (!nir_cf_list_is_empty_block(&if_stmt->else_list)) {
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ELSE,
                                     0, NULL, 0, NULL);
      if (!emit_cf_list(emit, &if_stmt->else_list))
         return false;
   }

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ENDIF,
                                  0, NULL, 0, NULL);

   return true;
}


/**
 * VGPU10 loops are structured just like NIR's, so LOOP/ENDLOOP wrap the
 * body directly. The loop exit is a BREAK (or BREAKC) inside the body,
 * emitted by emit_jump().
 */
static bool
emit_loop(struct svga_ntd_emitter *emit, nir_loop *loop)
{
   SVGA_DBG(DEBUG_NIR, "emit_loop\n");

   if (nir_loop_has_continue_construct(loop)) {
      /* Not implemented: a continue construct is a second body that runs
       * before each back-edge, which VGPU10 has no direct form for -- it
       * needs the body duplicated or guarded by a flag temp.
       * nir_to_tgsi just asserts on this too; if it ever shows up, run
       * nir_lower_continue_constructs() in svga_nir_compile_shader().
       */
      debug_printf("svga_nir_to_dxbc: nir loop continue construct "
                   "not implemented\n");
      assert(!"svga_nir_to_dxbc: nir loop continue construct");
      return false;
   }

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_LOOP,
                                  0, NULL, 0, NULL);

   if (!emit_cf_list(emit, &loop->body))
      return false;

   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_ENDLOOP,
                                  0, NULL, 0, NULL);

   return true;
}


/**
 * Walk a control-flow node list, recursing through nested ifs and loops.
 */
static bool
emit_cf_list(struct svga_ntd_emitter *emit, struct exec_list *list)
{
   SVGA_DBG(DEBUG_NIR, "emit_cf_list\n");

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
         /* Only block/if/loop appear in structured NIR. */
         debug_printf("svga_nir_to_dxbc: unhandled nir cf node type %d\n",
                      node->type);
         assert(!"svga_nir_to_dxbc: unhandled nir cf node type");
         return false;
      }
   }
   return true;
}


/**
 * The device passes each tess level in the .x of a register of its own,
 * where GLSL reads them as the vec4 gl_TessLevelOuter and the vec2
 * gl_TessLevelInner. Gather the levels the shader reads into a temp each,
 * laid out the way GLSL expects them, so reads can swizzle out of that.
 */
static void
emit_tes_tessfactor_setup(struct svga_ntd_emitter *emit)
{
   struct nir_shader *nir = emit->nir;
   struct svga_ureg_dst dst;
   struct svga_ureg_src src;

   emit->tes.inner.temp_index = INVALID_INDEX;
   emit->tes.outer.temp_index = INVALID_INDEX;

   /* The levels are read either as patch inputs or, for the GLSL built-in
    * variables, as system values.
    */
   if (((nir->info.patch_inputs_read & VARYING_BIT_TESS_LEVEL_INNER) ||
        BITSET_TEST(nir->info.system_values_read,
                    SYSTEM_VALUE_TESS_LEVEL_INNER)) &&
       emit->key.tes.need_tessinner) {
      dst = get_temp_dst(emit);
      emit->tes.inner.temp_index = dst.Index;

      switch (emit->tes.prim_mode) {
      case MESA_PRIM_QUADS:
         src = svga_new_ureg_src(VGPU10_OPERAND_TYPE_INPUT_PATCH_CONSTANT,
                                 emit->tes.inner.in_index + 1);
         src = svga_ureg_src_scalar(src, 0);
         dst = svga_ureg_dst_writemask(dst,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_Y);
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                        1, &dst, 1, &src);
         FALLTHROUGH;
      case MESA_PRIM_TRIANGLES:
         src = svga_new_ureg_src(VGPU10_OPERAND_TYPE_INPUT_PATCH_CONSTANT,
                                 emit->tes.inner.in_index);
         src = svga_ureg_src_scalar(src, 0);
         dst = svga_ureg_dst_writemask(dst,
                                       VGPU10_OPERAND_4_COMPONENT_MASK_X);
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                        1, &dst, 1, &src);
         break;
      default:
         /* Isolines have no inner levels, and the device has nothing to
          * pass. GLSL still allows reading them, so give it 1.0 rather
          * than leave it undefined.
          */
         src = get_imm1f(emit, 1.0f);
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                        1, &dst, 1, &src);
         break;
      }
   }

   if (((nir->info.patch_inputs_read & VARYING_BIT_TESS_LEVEL_OUTER) ||
        BITSET_TEST(nir->info.system_values_read,
                    SYSTEM_VALUE_TESS_LEVEL_OUTER)) &&
       emit->key.tes.need_tessouter) {
      unsigned count;

      dst = get_temp_dst(emit);
      emit->tes.outer.temp_index = dst.Index;

      switch (emit->tes.prim_mode) {
      case MESA_PRIM_QUADS:
         count = 4;
         break;
      case MESA_PRIM_TRIANGLES:
         count = 3;
         break;
      default:
         count = 2;
         break;
      }

      for (unsigned i = 0; i < count; i++) {
         src = svga_new_ureg_src(VGPU10_OPERAND_TYPE_INPUT_PATCH_CONSTANT,
                                 emit->tes.outer.in_index + i);
         src = svga_ureg_src_scalar(src, 0);
         dst = svga_ureg_dst_writemask(dst, 1 << i);
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                        1, &dst, 1, &src);
      }
   }
}


/**
 * Work out whether the shader writes clip distances, and where the real
 * and shadow registers are. The shadow copy goes after the shader's own
 * outputs and the slot svga_link_shaders() leaves for the non-adjusted
 * position, as that is where the next stage looks for it.
 */
static void
init_clip_dist(struct svga_ntd_emitter *emit)
{
   const struct svga_shader_info *shader_info = emit->shader_info;
   uint64_t written = emit->nir->info.outputs_written;

   emit->clip.count = 0;
   emit->clip.out_index[0] = emit->clip.out_index[1] = INVALID_INDEX;
   emit->clip.tmp_index = INVALID_INDEX;

   if (emit->unit != MESA_SHADER_VERTEX &&
       emit->unit != MESA_SHADER_GEOMETRY &&
       emit->unit != MESA_SHADER_TESS_EVAL)
      return;

   if (!(written & (VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1)))
      return;

   /* Distances computed for the legacy clip planes are written straight
    * to the clip distance registers, with no shadow copy.
    */
   if (!svga_nir_shader_writes_clip_dist(emit->shader))
      return;

   emit->clip.count = (written & VARYING_BIT_CLIP_DIST1) ? 2 : 1;
   emit->clip.so_index = shader_info->num_outputs + 1;

   for (unsigned i = 0; i < shader_info->num_outputs; i++) {
      if (shader_info->output_semantic_name[i] == VARYING_SLOT_CLIP_DIST0 &&
          shader_info->output_semantic_index[i] < 2)
         emit->clip.out_index[shader_info->output_semantic_index[i]] = i;
   }
}


/**
 * Copy the clip distances held in temps to where they are read from: the
 * shadow copy, all of it, and the clip distance registers, for the enabled
 * planes only. Done once the vertex is complete.
 */
static void
emit_clip_dist_copy(struct svga_ntd_emitter *emit)
{
   unsigned plane_enable = emit->key.clip_plane_enable;

   if (!stage_has_clip_dist_shadow(emit))
      return;

   for (unsigned i = 0; i < emit->clip.count; i++, plane_enable >>= 4) {
      struct svga_ureg_src src = svga_new_ureg_src(VGPU10_OPERAND_TYPE_TEMP,
                                                   emit->clip.tmp_index + i);
      struct svga_ureg_dst dst = svga_new_ureg_dst(
         VGPU10_OPERAND_TYPE_OUTPUT, emit->clip.so_index + i);

      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                     1, &dst, 1, &src);

      if ((plane_enable & 0xf) && emit->clip.out_index[i] != INVALID_INDEX) {
         dst = svga_new_ureg_dst(VGPU10_OPERAND_TYPE_OUTPUT,
                                 emit->clip.out_index[i]);
         dst = svga_ureg_dst_writemask(dst, plane_enable & 0xf);
         svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                        1, &dst, 1, &src);
      }
   }
}


/**
 * The device's position input has w, where GLSL's gl_FragCoord.w is 1/w.
 * Copy the position to a temp, with its w inverted, for the reads that
 * emit_load_input() redirects there.
 */
static void
emit_fragcoord_setup(struct svga_ntd_emitter *emit)
{
   struct svga_ureg_dst tmp;
   struct svga_ureg_src src[2];

   if (emit->fs.fragcoord_input_index == INVALID_INDEX)
      return;

   tmp = get_temp_dst(emit);
   emit->fs.fragcoord_tmp_index = tmp.Index;

   /* MOV tmp.xyz, position.xyz */
   src[0] = svga_new_ureg_src(VGPU10_OPERAND_TYPE_INPUT,
                              emit->fs.fragcoord_input_index);
   tmp = svga_ureg_dst_writemask(tmp, VGPU10_OPERAND_4_COMPONENT_MASK_XYZ);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_MOV,
                                  1, &tmp, 1, src);

   /* DIV tmp.w, 1.0, position.w */
   src[1] = svga_ureg_src_scalar(src[0], 3);
   src[0] = get_imm1f(emit, 1.0f);
   tmp = svga_ureg_dst_writemask(tmp, VGPU10_OPERAND_4_COMPONENT_MASK_W);
   svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_DIV,
                                  1, &tmp, 2, src);
}


/**
 * Everything a shader or a hull shader phase contains after its
 * declarations: its inputs, outputs and temporaries, then the body.
 */
static bool
emit_body(struct svga_ntd_emitter *emit)
{
   emit_inputs(emit);
   emit_outputs(emit);
   if (!emit_temporaries(emit))
      return false;

   if (emit->unit == MESA_SHADER_TESS_EVAL)
      emit_tes_tessfactor_setup(emit);
   else if (emit->unit == MESA_SHADER_FRAGMENT)
      emit_fragcoord_setup(emit);

   if (stage_has_clip_dist_shadow(emit)) {
      emit->clip.tmp_index = get_temp_dst(emit).Index;
      if (emit->clip.count > 1)
         get_temp_dst(emit);
   }

   nir_function_impl *entry = nir_shader_get_entrypoint(emit->nir);
   if (!emit_cf_list(emit, &entry->body))
      return false;

   /* A geometry shader does this at each emit_vertex instead. */
   if (emit->unit != MESA_SHADER_GEOMETRY)
      emit_clip_dist_copy(emit);

   /* The real temp count is only known now the body has been walked. */
   svga_dxbc_emit_temp_count(emit->module,
                             emit->num_temps + emit->num_temp_arrays +
                             MAX_INTERNAL_TEMPS);

   return true;
}


/**
 * Translate the NIR shader's body and mark the dxbc module complete.
 */
static bool
emit_module(struct svga_ntd_emitter *emit)
{
   emit_properties(emit);
   emit_uniforms(emit);
   emit_samplers(emit);
   emit_image_declarations(emit);
   emit_shader_buf_declarations(emit);
   emit_atomic_buf_declarations(emit);

   /* TGSM is a resource declaration like a constant buffer or sampler,
    * mirrors emit_memory_declarations() in the TGSI path.
    */
   if (emit->unit == MESA_SHADER_COMPUTE && emit->key.cs.mem_size > 0) {
      svga_dxbc_emit_cs_memory_decl(emit->module, emit->key.cs.mem_size,
                                    emit->nir->info.uses_memory_barrier);
   }

   /* The immediate pool has to be complete before the first instruction is
    * emitted, so scan the whole shader for constants up front. Runs after
    * emit_samplers(), which sets num_immediate_indices.
    */
   alloc_immediates(emit);
   if (!emit_immediates(emit))
      return false;

   if (!emit_body(emit))
      return false;

   svga_dxbc_module_complete(emit->module);

   return true;
}


/**
 * Whether the hull shader needs a control point phase. It does if it has
 * to produce control points the hardware would not pass through itself:
 * when the output count differs from the input count, or when it writes
 * any per-vertex output.
 */
static bool
needs_control_point_phase(const struct svga_ntd_emitter *emit)
{
   const struct svga_compile_key *key = &emit->key;

   assert(emit->unit == MESA_SHADER_TESS_CTRL);

   if (key->tcs.vertices_per_patch != key->tcs.vertices_out &&
       key->tcs.vertices_out)
      return true;

   uint64_t non_patch_outputs =
      ~(BITFIELD64_BIT(VARYING_SLOT_TESS_LEVEL_OUTER) |
        BITFIELD64_BIT(VARYING_SLOT_TESS_LEVEL_INNER));

   return (emit->nir->info.outputs_written & non_patch_outputs) != 0;
}


/**
 * Translate a tessellation control shader. VGPU10 splits a hull shader
 * into a control point phase, which runs once per output control point,
 * and a fork phase, which runs once per patch and writes the patch
 * constants and tess levels. NIR has just the one shader, so it is
 * translated twice from two clones, each with the other phase's output
 * stores removed:
 *
 *    HS_DECLS: control point counts, tessellator state, and the
 *              uniforms/samplers/immediates both phases share
 *    HS_CONTROL_POINT_PHASE: inputs, outputs, temps and body
 *    HS_FORK_PHASE: inputs, outputs, temps and body
 */
static bool
emit_tcs_module(struct svga_ntd_emitter *emit)
{
   struct nir_shader *nir = emit->nir;
   struct nir_shader *cp_shader = nir_shader_clone(NULL, nir);
   struct nir_shader *pc_shader = nir_shader_clone(NULL, nir);
   bool ok = false;

   svga_nir_lower_tcs_phase(cp_shader, true);
   svga_nir_lower_tcs_phase(pc_shader, false);

   if (SVGA_DEBUG & DEBUG_NIR) {
      debug_printf("##########################################\n");
      debug_printf("### Control Point Phase %u\n", emit->shader->id);
      nir_print_shader(cp_shader, stderr);
      debug_printf("##########################################\n");
      debug_printf("### Patch Constant Phase %u\n", emit->shader->id);
      nir_print_shader(pc_shader, stderr);
   }

   svga_dxbc_emit_hull_shader_declarations(emit->module, &emit->key);
   emit_properties(emit);
   emit_uniforms(emit);
   emit_samplers(emit);
   emit_image_declarations(emit);
   emit_shader_buf_declarations(emit);
   emit_atomic_buf_declarations(emit);

   /* The immediate pool is shared by both phases and has to be declared
    * before either, so it is filled from both clones.
    */
   emit->nir = cp_shader;
   alloc_immediates(emit);
   emit->nir = pc_shader;
   alloc_immediates(emit);
   if (!emit_immediates(emit))
      goto out;

   /* Control point phase. If every control point is just passed through
    * there is nothing for it to do, and the fork phase declares the
    * signature for them instead.
    */
   emit->nir = cp_shader;
   emit->tcs.control_point_phase = true;
   svga_dxbc_emit_hull_shader_phase(emit->module,
                                    VGPU10_OPCODE_HS_CONTROL_POINT_PHASE);

   if (needs_control_point_phase(emit)) {
      if (!emit_body(emit))
         goto out;

      /* Not module_complete(): the module is not finished yet. */
      svga_dxbc_emit_instruction_opn(emit->module, VGPU10_OPCODE_RET,
                                     0, NULL, 0, NULL);
   } else {
      emit->tcs.fork_phase_add_signature = true;
   }

   /* Each phase allocates temporaries from its own clone. */
   free_temporaries(emit);

   emit->nir = pc_shader;
   emit->tcs.control_point_phase = false;
   svga_dxbc_emit_hull_shader_phase(emit->module,
                                    VGPU10_OPCODE_HS_FORK_PHASE);

   if (!emit_body(emit))
      goto out;

   svga_dxbc_module_complete(emit->module);
   ok = true;

out:
   /* create_shader_variant() reads the original shader. */
   emit->nir = nir;
   ralloc_free(cp_shader);
   ralloc_free(pc_shader);
   return ok;
}


/**
 * Creates a shader variant and gets the VGPU10 token string from the
 * dxbc module.
 */
static struct svga_shader_variant *
create_shader_variant(struct svga_ntd_emitter *emit)
{
   struct svga_shader_variant *variant;
   struct svga_context *svga = emit->ctx;

   variant = svga_new_shader_variant(svga, emit->unit);
   if (!variant)
      return NULL;

   variant->shader = emit->shader;

   /* Get the shader token string from the dxbc module */
   unsigned *tokens;
   svga_dxbc_get_tokens(emit->module, &variant->nr_tokens, &tokens);
   variant->tokens = (const unsigned *)tokens;

   /* Copy shader signature info to the shader variant */
   if (svga_have_sm5(svga)) {
      svga_dxbc_get_signature(emit->module,
                              &variant->signatureLen,
                              &variant->signature);
   }

   memcpy(&variant->key, &emit->key, sizeof(emit->key));
   variant->id = UTIL_BITMASK_INVALID_INDEX;

   /* Where the constants the driver supplies itself -- prescale, texture
    * sizes and the like -- start in constant buffer 0. They follow the
    * shader's own constants, and svga_state_constants.c writes them at
    * this offset, so it has to be the same base the shader was compiled
    * against or the two disagree about which vec4 holds what.
    *
    * Unlike the TGSI path there is no adjustment for a wide-point
    * geometry shader: svga_nir_lower_psize() reads that constant out of
    * the extra range rather than declaring a uniform of its own.
    */
   variant->extra_const_start = emit->nir->num_uniforms;

   if (emit->unit == MESA_SHADER_FRAGMENT) {
      /* The rasterizer reads this back to pick the provoking vertex. */
      svga_fs_variant(variant)->uses_flat_interp = emit->fs.interp.flat != 0;
   }
   else if (emit->unit == MESA_SHADER_TESS_EVAL) {
      struct svga_tes_variant *tes_variant = svga_tes_variant(variant);
      const struct nir_shader *nir = emit->nir;

      /* The hull shader's declarations are taken from these, see
       * make_tcs_key().
       */
      tes_variant->prim_mode = emit->tes.prim_mode;

      switch (nir->info.tess.spacing) {
      case TESS_SPACING_FRACTIONAL_ODD:
         tes_variant->spacing = PIPE_TESS_SPACING_FRACTIONAL_ODD;
         break;
      case TESS_SPACING_FRACTIONAL_EVEN:
         tes_variant->spacing = PIPE_TESS_SPACING_FRACTIONAL_EVEN;
         break;
      default:
         tes_variant->spacing = PIPE_TESS_SPACING_EQUAL;
         break;
      }

      tes_variant->vertices_order_cw = !nir->info.tess.ccw;
      tes_variant->point_mode = nir->info.tess.point_mode;
   }

   return variant;
}


/**
 * Find the constant slot of each buffer texture's size. The driver lays
 * out the texture constants as one slot per unit that needs the
 * unnormalized-coordinate scale, and one per buffer texture, in unit
 * order.
 */
static void
init_extra_const_offsets(struct svga_ntd_emitter *emit)
{
   const struct svga_compile_key *key = &emit->key;
   unsigned offset = emit->const_offsets->texture;

   for (unsigned i = 0; i < ARRAY_SIZE(emit->offsets.texbuf_size); i++) {
      /* skip rect tex scaling */
      if (key->tex[i].unnormalized)
         offset++;
      if (key->tex[i].target == PIPE_BUFFER)
         emit->offsets.texbuf_size[i] = offset++;
   }
}


/**
 * Translates the NIR shader to VGPU10 ("dxbc") tokens.
 * Returns a shader variant with the token string and shader signature.
 * Per-instruction emission is still a placeholder (see emit_block()),
 * so the returned variant is structurally valid but not a working shader.
 */
struct svga_shader_variant *
svga_nir_to_dxbc(struct svga_context *svga,
                 struct nir_shader *nir,
                 const struct svga_shader *shader,
                 const struct svga_shader_info *shader_info,
                 const struct svga_compile_key *key,
                 const struct svga_shader_const_offset *const_offsets,
                 void *options)
{
   struct svga_ntd_emitter *emit = CALLOC(1, sizeof(*emit));
   if (!emit)
      return NULL;

   memset(emit->sysval_indices, INVALID_INDEX, sizeof(emit->sysval_indices));

   emit->tes.inner.temp_index = INVALID_INDEX;
   emit->tes.outer.temp_index = INVALID_INDEX;

   emit->fs.fragcoord_input_index = INVALID_INDEX;
   emit->fs.layer_input_index = INVALID_INDEX;

   emit->tcs.control_point_out_index = INVALID_INDEX;
   emit->tcs.patch_generic_out_index = INVALID_INDEX;
   emit->tcs.inner.out_index = INVALID_INDEX;
   emit->tcs.inner.nir_index = INVALID_INDEX;
   emit->tcs.outer.out_index = INVALID_INDEX;
   emit->tcs.outer.nir_index = INVALID_INDEX;

   struct svga_shader_variant *variant = NULL;

   if (svga_have_gl43(svga)) {
      emit->version = 51;
   } else if (svga_have_sm5(svga)) {
      emit->version = 50;
   } else if (svga_have_sm4_1(svga)) {
      emit->version = 41;
   } else {
      emit->version = 40;
   }

   emit->unit = nir->info.stage;

   /* Initialize the svga dxbc shader emitter module. This also emits the
    * shader header (program-type/version tokens).
    */
   emit->module = svga_dxbc_module_init(svga, emit->unit, emit->version);
   if (!emit->module)
      goto out;

   emit->ctx = svga;
   emit->nir = nir;
   emit->shader = shader;
   emit->shader_info = shader_info;
   emit->key = *key;
   emit->const_offsets = const_offsets;
   init_extra_const_offsets(emit);
   init_clip_dist(emit);

   emit->pos_so_index = INVALID_INDEX;

   if ((emit->unit == MESA_SHADER_VERTEX ||
        emit->unit == MESA_SHADER_GEOMETRY ||
        emit->unit == MESA_SHADER_TESS_EVAL) &&
       (shader->stream_output != NULL || emit->clip.count != 0))
      emit->pos_so_index = shader->info.num_outputs;

   if (shader_info->const_buffers_declared) {
      emit->constbuf.raw_bufs = emit->key.raw_constbufs;
      emit->constbuf.raw_buf_srv_start_index =
         emit->key.srv_raw_constbuf_index;
   }

   if (shader_info->shader_buffers_declared) {
      emit->ssbo.raw_bufs = emit->key.raw_shaderbufs;
      emit->ssbo.raw_buf_srv_start_index = emit->key.srv_raw_shaderbuf_index;
   }

   /* Note: the shader header is emitted by svga_dxbc_module_init(). */

   /* Emit the shader */
   if (emit->unit == MESA_SHADER_TESS_CTRL) {
      if (!emit_tcs_module(emit))
         goto out;
   } else if (!emit_module(emit)) {
      goto out;
   }

   if (svga_dxbc_out_of_memory(emit->module)) {
      debug_printf("svga_nir_to_dxbc: out of memory\n");
      goto out;
   }

   /* Create the shader variant with the translated shader token string */
   variant = create_shader_variant(emit);

   svga_dxbc_module_release(emit->module);

out:
   if (emit->module != NULL)
      svga_dxbc_module_destroy(emit->module);

   free_temporaries(emit);
   FREE(emit);

   return variant;
}
