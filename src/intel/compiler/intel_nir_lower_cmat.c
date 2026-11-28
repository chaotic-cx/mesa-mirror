/*
 * Copyright 2023 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

/**
 * \file intel_nir_lower_cmat.c
 * Lower cooperative matrix to subgroup operations.
 *
 * All supported matrix types are assumed to have either 8 rows or 8
 * columns. The other dimension of the matrix is typically 8 times the number
 * of data elements that can be stored in a 32-bit dword. Matrix data is
 * indexed by a combination of an array element and a subgroup invocation ID.
 *
 * Two layouts for matrix data are used. In the first layout,
 * subgroupShuffle(slice[N], ...) accesses row N of the matrix. This will be
 * called row-major hereafter. In the other layout,
 * subgroupShuffle(slice[...], M) accesses column M of the matrix. This will
 * be called column-major hereafter. In cases where a single 32-bit value is
 * stored in each entry, these layouts are identical.
 *
 * The subtle difference arises when multiple values are packed into a single
 * 32-bit dword. If two 16-bit values are packed in a single 32-bit value in
 * column-major, subgroupShuffle(slice[0], 1) holds matrix entries m[1][1] and
 * m[2][1] (in m[row][column] notation). In row-major, that same shuffle holds
 * m[0][2] and m[0][3].
 *
 * There is an alternate way to think about the matrix layouts. Every matrix
 * size supported by the Intel driver is either Sx8 (e.g., 16x8 for float16 B
 * matrix) or Sx8T (e.g., 8x32 for int8 A matrix). The A matrix and B matrix
 * layouts are such that a single 8 dword register hold an entire row of the
 * matrix.
 *
 * Consider a matrix stored starting in register g32. In an A matrix, the
 * packed dwords of g32 contain only the data for a single row of the
 * matrix. g32 is row 0, g33 is row 1, etc. In a B matrix, the packed dwords
 * of g(32+N).X contain only the data for a single column of the
 * matrix. g[32:40].0 is column 0, g[32:40].1 is column 1, etc.
 *
 * This leads to some shenanigans in \c lower_cmat_load_store.
 *
 * In the common case, A, C, and result matrices are stored row major while B
 * matrices are stored column major. This arrangement facilitates efficient
 * dot product operations using DPAS or DP4A instructions.
 *
 * Future optimizations are possible when row and column major are
 * flipped. That is, efficient dot products are also possible when A, C, and
 * result matrices are column major while B is row major.
 *
 * Larger flexible-dimension matrices are decomposed into a grid of
 * DPAS-native tiles (with 8 columns on Pre-Xe2 and 16 columns on Xe2+), each
 * using the single-tile slice layout described above.
 */

#include <string.h>

#include "intel_nir.h"
#include "compiler/nir/nir_builder.h"
#include "intel/dev/intel_device_info.h"
#include "intel/dev/intel_debug.h"
#include "nir_deref.h"
#include "util/set.h"
#include "util/sparse_bitset.h"


/* Number of 32-bit components in a per-invocation slice for a cmat or
 * tile.  After this lowering pass, cooperative matrix operations work on
 * these per-invocation slice vectors.
 */
static unsigned
intel_nir_cmat_slice_components(struct glsl_cmat_description desc,
                                unsigned subgroup_size)
{
   assert(subgroup_size != 0);

   const unsigned bits = glsl_base_type_get_bit_size(desc.element_type);
   const unsigned packing_factor = 32 / bits;
   const uint32_t elems = (uint32_t)desc.rows * desc.cols;
   assert(elems % subgroup_size == 0);
   const unsigned per_invoc = elems / subgroup_size;
   assert(per_invoc % packing_factor == 0);
   return per_invoc / packing_factor;
}

static uint64_t
cmat_storage_bytes(struct glsl_cmat_description desc)
{
   const unsigned bits = glsl_base_type_get_bit_size(desc.element_type);
   assert(bits % 8 == 0);

   return (uint64_t)desc.rows * desc.cols * (bits / 8);
}

/* Description of a smaller cmat (a tile) that can be used to build up
 * a larger cmat.  Such large matrices are split up so it is possible to
 * use DPAS to perform the multiplications.
 */
struct glsl_cmat_description
intel_nir_cmat_tile(const struct intel_device_info *devinfo,
                    struct glsl_cmat_description desc,
                    unsigned subgroup_size)
{
   assert(devinfo != NULL);
   assert(desc.scope == SCOPE_SUBGROUP);
   assert(desc.rows != 0 && desc.cols != 0);
   assert(subgroup_size != 0);

   const unsigned exec_size = devinfo->ver >= 20 ? 16 : 8;

   unsigned tile_rows = 0;
   unsigned tile_cols = 0;

   switch (desc.use) {
   case GLSL_CMAT_USE_A:
      switch (desc.element_type) {
      case GLSL_TYPE_FLOAT16:
      case GLSL_TYPE_BFLOAT16:
         tile_rows = 8;
         tile_cols = 16;
         break;
      case GLSL_TYPE_INT8:
      case GLSL_TYPE_UINT8:
         tile_rows = 8;
         tile_cols = 32;
         break;
      default:
         UNREACHABLE("Invalid MatrixA element type");
      }
      break;

   case GLSL_CMAT_USE_B:
      switch (desc.element_type) {
      case GLSL_TYPE_FLOAT16:
      case GLSL_TYPE_BFLOAT16:
         tile_rows = 16;
         tile_cols = exec_size;
         break;
      case GLSL_TYPE_INT8:
      case GLSL_TYPE_UINT8:
         tile_rows = 32;
         tile_cols = exec_size;
         break;
      default:
         UNREACHABLE("Invalid MatrixB element type");
      }
      break;

   case GLSL_CMAT_USE_ACCUMULATOR:
      switch (desc.element_type) {
      case GLSL_TYPE_FLOAT:
      case GLSL_TYPE_FLOAT16:
      case GLSL_TYPE_BFLOAT16:
      case GLSL_TYPE_INT:
      case GLSL_TYPE_UINT:
         tile_rows = 8;
         tile_cols = exec_size;
         break;
      default:
         UNREACHABLE("Invalid accumulator element type");
      }
      break;

   default:
      UNREACHABLE("Invalid cooperative matrix use");
   }

   assert(desc.rows % tile_rows == 0);
   assert(desc.cols % tile_cols == 0);

   struct glsl_cmat_description tile = desc;
   tile.rows = tile_rows;
   tile.cols = tile_cols;

   assert(intel_nir_cmat_slice_components(tile, subgroup_size) != 0);

   return tile;
}

struct cmat_matmul_split_params {
   unsigned block_m;
   unsigned block_n;
   bool deferred_inputs;
   bool k_loop;
};

struct cmat_matmul_fusion {
   struct cmat_matmul_split_params params;
   nir_intrinsic_instr *a_load;
   nir_intrinsic_instr *b_load;
   nir_intrinsic_instr *store;
};

struct cmat_clone_def_state {
   nir_builder *b;
   struct hash_table *remap;
};

typedef struct {
   /* Vector type that holds the elements packed for a single tile. */
   const glsl_type *type;

   /* How many cmat elements per slice element. */
   unsigned packing_factor;

   struct glsl_cmat_description tile;

   struct glsl_cmat_description full;

   /* Amount of tiles to form the full matrix. */
   unsigned num_row_tiles;
   unsigned num_col_tiles;

   /* One variable per tile.  Extra array levels apply if we have an
    * array of cooperative matrices.  If present, the type without arrays
    * should match the type of slice on the top of this struct.
    */
   nir_variable **tile_vars;
} slice_info;

#define INTEL_CMAT_MAX_PACKING_FACTOR 4

struct lower_cmat_state {
   void *temp_ctx;

   nir_shader *shader;

   const struct intel_device_info *devinfo;

   struct hash_table *slice_var_to_slice_info;

   struct hash_table *mat_var_to_slice_info;

   struct set *instrs_to_delete;
   struct hash_table *matmul_fusions;

   unsigned subgroup_size;
};

static bool
cmat_descriptions_are_equal(struct glsl_cmat_description a,
                            struct glsl_cmat_description b)
{
   return a.element_type == b.element_type &&
          a.scope == b.scope &&
          a.rows == b.rows &&
          a.cols == b.cols &&
          a.use == b.use;
}

static void
print_coop_types(struct lower_cmat_state *state)
{
   fprintf(stderr, "--- Slices to Cooperative Matrix type table\n");
   hash_table_foreach(state->slice_var_to_slice_info, e) {
      nir_variable *var = (void *)e->key;
      const slice_info *info = e->data;
      fprintf(stderr, "%p: %s -> %s\n", var, var->name,
              glsl_get_type_name(glsl_cmat_type(&info->tile)));
   }
   fprintf(stderr, "\n\n");
}

static const slice_info *
get_slice_info(struct lower_cmat_state *state, nir_deref_instr *deref)
{
   nir_variable *var = nir_deref_instr_get_variable(deref);
   struct hash_entry *entry = _mesa_hash_table_search(state->slice_var_to_slice_info, var);

   assert(entry != NULL);

   return entry->data;
}

/* Given a deref into one of the per-tile slice variables produced by
 * lower_cmat_deref(), rebuild the same outer-array deref path on the variable
 * for tile_index.
 *
 * tile_index is row-major: tile_index = mi * num_col_tiles + ni.
 */
static nir_deref_instr *
build_tile_array_deref(nir_builder *b, struct lower_cmat_state *state,
                       nir_deref_instr *slice_deref, unsigned tile_index)
{
   const slice_info *info = get_slice_info(state, slice_deref);
   assert(tile_index < info->num_row_tiles * info->num_col_tiles);

   nir_deref_path path;
   nir_deref_path_init(&path, slice_deref, NULL);

   nir_deref_instr *head = nir_build_deref_var(b, info->tile_vars[tile_index]);
   for (unsigned i = 1; path.path[i] != NULL; i++)
      head = nir_build_deref_follower(b, head, path.path[i]);

   nir_deref_path_finish(&path);
   return head;
}

static inline unsigned
tile_slice_index(const slice_info *info, unsigned mi, unsigned ni)
{
   assert(mi < info->num_row_tiles);
   assert(ni < info->num_col_tiles);
   return mi * info->num_col_tiles + ni;
}

static bool
lower_cmat_filter(const nir_instr *instr, const void *_state)
{
   if (instr->type == nir_instr_type_deref) {
      nir_deref_instr *deref = nir_instr_as_deref(instr);
      return glsl_type_is_cmat(deref->type);
   }

   if (instr->type == nir_instr_type_cmat_call)
      return true;

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   switch (intrin->intrinsic) {
   case nir_intrinsic_cmat_construct:
   case nir_intrinsic_cmat_load:
   case nir_intrinsic_cmat_store:
   case nir_intrinsic_cmat_length:
   case nir_intrinsic_cmat_muladd:
   case nir_intrinsic_cmat_convert:
   case nir_intrinsic_cmat_transpose:
   case nir_intrinsic_cmat_unary_op:
   case nir_intrinsic_cmat_binary_op:
   case nir_intrinsic_cmat_scalar_op:
   case nir_intrinsic_cmat_bitcast:
   case nir_intrinsic_cmat_insert:
   case nir_intrinsic_cmat_extract:
   case nir_intrinsic_cmat_get_coordinate:
   case nir_intrinsic_cmat_copy:
      return true;

   default:
      return false;
   }
}

static void
init_slice_info(struct lower_cmat_state *state,
                struct glsl_cmat_description desc,
                slice_info *info)
{
   enum glsl_base_type base_type;

   struct glsl_cmat_description tile_desc = intel_nir_cmat_tile(
      state->devinfo, desc, state->subgroup_size);

   const unsigned num_row_tiles = desc.rows / tile_desc.rows;
   const unsigned num_col_tiles = desc.cols / tile_desc.cols;

   const unsigned element_bits = 32;
   const unsigned bits = glsl_base_type_get_bit_size(desc.element_type);

   /* Each invocation must have at least one dword of data, and that dword
    * must be tightly packed with values. No matter the matrix dimensions, a
    * matrix of uint8_t data must pack 4 values in each entry.
    */
   const unsigned packing_factor = element_bits / bits;
   assert(packing_factor <= INTEL_CMAT_MAX_PACKING_FACTOR);

   switch (desc.element_type) {
   case GLSL_TYPE_FLOAT:
      base_type = GLSL_TYPE_FLOAT;
      break;
   case GLSL_TYPE_UINT:
   case GLSL_TYPE_FLOAT16:
   case GLSL_TYPE_BFLOAT16:
   case GLSL_TYPE_UINT8:
   case GLSL_TYPE_UINT16:
      base_type = GLSL_TYPE_UINT;
      break;
   case GLSL_TYPE_INT:
   case GLSL_TYPE_INT8:
   case GLSL_TYPE_INT16:
      base_type = GLSL_TYPE_INT;
      break;
   default:
      UNREACHABLE("Invalid cooperative matrix element type.");
   }

   unsigned len = intel_nir_cmat_slice_components(tile_desc,
                                                  state->subgroup_size);

   /* Supported matrix sizes are designed to fill either 4 or 8 SIMD8
    * registers on DG2. That means:
    *
    *          4 regsiters   8 registers
    * SIMD32     len = 1       len = 2
    * SIMD16     len = 2       len = 4
    * SIMD8      len = 4       len = 8
    *
    * On Xe2, supported matrix sizes are still designed to fill 4 registers
    * (e.g., 8x32 uint8_t) or 8 registers (e.g., 16x16 float16). However, the
    * 16x16 float16 matrix will assign 16 elements per channel at SIMD16.
    */
   assert(len == 1 || len == 2 || len == 4 || len == 8 || len == 16);

   const struct glsl_type *slice_type = glsl_vector_type(base_type, len);

   info->type = slice_type;
   info->tile = tile_desc;
   info->full = desc;
   info->num_row_tiles = num_row_tiles;
   info->num_col_tiles = num_col_tiles;
   info->packing_factor = packing_factor;
}

static nir_def *
lower_one_tile_load_store(nir_builder *b, bool load,
                          unsigned matrix_layout,
                          nir_def *stride_src,
                          struct lower_cmat_state *state,
                          const slice_info *info,
                          nir_deref_instr *tile_slice,
                          nir_deref_instr *pointer,
                          nir_def *tile_base_row,
                          nir_def *tile_base_col,
                          enum gl_access_qualifier access,
                          nir_def *store_value)
{
   const struct glsl_cmat_description desc = info->tile;

   nir_def *results[NIR_MAX_VEC_COMPONENTS];
   const unsigned num_components = glsl_get_vector_elements(info->type);
   const unsigned ptr_comp_width = glsl_get_bit_size(pointer->type);
   const unsigned ptr_num_comps = glsl_get_vector_elements(pointer->type);
   nir_def *store_vec = store_value;
   if (!load && !store_vec)
      store_vec = nir_load_deref(b, tile_slice);

   /* The stride is given in number of elements of the pointed type, which
    * doesn't necessarily match the matrix element type, so we need to adjust
    * it considering it may be a vector and have a different bit-width.
    */
   nir_def *stride = nir_udiv_imm(b,
                                  nir_imul_imm(b,
                                               stride_src,
                                               ptr_comp_width * ptr_num_comps),
                                  glsl_base_type_get_bit_size(desc.element_type));

   /* The data that will be packed is in successive columns for A and
    * accumulator matrices. The data that will be packed for B matrices is in
    * successive rows.
    */
   const unsigned cols =
      desc.use != GLSL_CMAT_USE_B ? desc.cols / info->packing_factor : desc.cols;

   nir_def *invocation = nir_load_subgroup_invocation(b);
   nir_def *invocation_div_cols = nir_udiv_imm(b, invocation, cols);
   nir_def *invocation_mod_cols = nir_umod_imm(b, invocation, cols);

   nir_def *i_stride;

   const bool memory_layout_matches_register_layout =
      (matrix_layout == GLSL_MATRIX_LAYOUT_ROW_MAJOR) ==
      (desc.use != GLSL_CMAT_USE_B);

   if (memory_layout_matches_register_layout) {
      /* Memory has the same layout as the packed slice, so data is accessed
       * a dword at a time instead of a single element at a time.  Divide
       * the stride by the packing factor to convert to packed-dword units.
       */
      i_stride = nir_udiv_imm(b, stride, info->packing_factor);
   } else {
      /* Memory is transposed relative to the packed slice, so data is
       * accessed a single element at a time.  Stepping between packed
       * dwords along the stride direction skips over packing_factor
       * elements, so multiply the stride by the packing factor.
       *
       * NOTE: The unscaled stride is also still needed when stepping between
       * elements within a packed dword in the for-j loop below.
       */
      i_stride = nir_imul_imm(b, stride, info->packing_factor);
   }

   nir_def *base_offset;
   nir_def *i_step;

   if (matrix_layout == GLSL_MATRIX_LAYOUT_ROW_MAJOR) {
      base_offset = nir_iadd(b,
                             nir_imul(b,
                                      invocation_div_cols,
                                      i_stride),
                             invocation_mod_cols);

      if (desc.use != GLSL_CMAT_USE_B) {
         /* non-B + row-major memory (matches): packed-dword units. */
         if (tile_base_row) {
            base_offset = nir_iadd(b, base_offset,
                                   nir_imul(b, tile_base_row, i_stride));
         }
         if (tile_base_col) {
            base_offset = nir_iadd(b, base_offset,
                                   nir_udiv_imm(b, tile_base_col,
                                                info->packing_factor));
         }
      } else {
         /* B + row-major memory (mismatch): element units. */
         if (tile_base_row) {
            base_offset = nir_iadd(b, base_offset,
                                   nir_imul(b, tile_base_row, stride));
         }
         if (tile_base_col)
            base_offset = nir_iadd(b, base_offset, tile_base_col);
      }

      i_step = nir_imul_imm(b, i_stride, state->subgroup_size / cols);
   } else {
      base_offset = nir_iadd(b,
                             nir_imul(b,
                                      invocation_mod_cols,
                                      i_stride),
                             invocation_div_cols);

      if (desc.use == GLSL_CMAT_USE_B) {
         /* B + col-major memory (matches): packed-dword units. */
         if (tile_base_col) {
            base_offset = nir_iadd(b, base_offset,
                                   nir_imul(b, tile_base_col, i_stride));
         }
         if (tile_base_row) {
            base_offset = nir_iadd(b, base_offset,
                                   nir_udiv_imm(b, tile_base_row,
                                                info->packing_factor));
         }
      } else {
         /* non-B + col-major memory (mismatch): element units. */
         if (tile_base_col) {
            base_offset = nir_iadd(b, base_offset,
                                   nir_imul(b, tile_base_col, stride));
         }
         if (tile_base_row)
            base_offset = nir_iadd(b, base_offset, tile_base_row);
      }

      i_step = nir_imm_int(b, state->subgroup_size / cols);
   }

   if (memory_layout_matches_register_layout) {
      const struct glsl_type *element_type =
         glsl_scalar_type(glsl_get_base_type(info->type));

      pointer = nir_build_deref_cast(b, &pointer->def, pointer->modes,
                                     element_type,
                                     glsl_get_bit_size(element_type) / 8);

      for (unsigned i = 0; i < num_components; i++) {
         nir_def *offset = nir_imul_imm(b, i_step, i);

         nir_deref_instr *memory_deref =
            nir_build_deref_ptr_as_array(b, pointer,
                                         nir_i2iN(b,
                                                  nir_iadd(b,
                                                           base_offset,
                                                           offset),
                                                  pointer->def.bit_size));

         if (load) {
            results[i] = nir_load_deref_with_access(b, memory_deref, access);
         } else {
            nir_def *src = nir_channel(b, store_vec, i);
            nir_store_deref_with_access(b, memory_deref, src, 0x1, access);
         }
      }
   } else {
      const struct glsl_type *element_type = glsl_scalar_type(desc.element_type);
      const unsigned element_bits = glsl_base_type_get_bit_size(desc.element_type);
      const unsigned element_stride = element_bits / 8;

      pointer = nir_build_deref_cast(b, &pointer->def, pointer->modes, element_type,
                                     element_stride);

      for (unsigned i = 0; i < num_components; i++) {
         nir_def *i_offset = nir_imul_imm(b, i_step, i);
         nir_def *v[4];

         for (unsigned j = 0; j < info->packing_factor; j++) {
            nir_def *offset = nir_iadd(b, nir_imul_imm(b, stride, j), i_offset);

            nir_deref_instr *memory_deref =
               nir_build_deref_ptr_as_array(b, pointer,
                                            nir_i2iN(b,
                                                     nir_iadd(b,
                                                              base_offset,
                                                              offset),
                                                     pointer->def.bit_size));

            if (load) {
               v[j] = nir_load_deref_with_access(b, memory_deref, access);
            } else {
               nir_def *src = nir_channel(b, store_vec, i);

               nir_def *v =
                  nir_channel(b, nir_unpack_bits(b, src, element_bits), j);

               nir_store_deref_with_access(b, memory_deref, v, 0x1, access);
            }
         }

         if (load) {
            results[i] = nir_pack_bits(b, nir_vec(b, v, info->packing_factor),
                                       info->packing_factor * element_bits);
         }
      }
   }

   if (load) {
      nir_def *result = nir_vec(b, results, num_components);
      if (tile_slice) {
         nir_store_deref(b, tile_slice, result,
                         nir_component_mask(num_components));
      }
      return result;
   }

   return NULL;
}

static void
lower_cmat_load_store(nir_builder *b, nir_intrinsic_instr *intrin,
                      struct lower_cmat_state *state)
{
   const bool load = intrin->intrinsic == nir_intrinsic_cmat_load;
   const unsigned mat_src = load ? 0 : 1;
   const unsigned ptr_src = load ? 1 : 0;

   nir_deref_instr *slice = nir_src_as_deref(intrin->src[mat_src]);
   const slice_info *info = get_slice_info(state, slice);
   nir_deref_instr *pointer = nir_src_as_deref(intrin->src[ptr_src]);
   const unsigned layout = nir_intrinsic_matrix_layout(intrin);
   const enum gl_access_qualifier access = nir_intrinsic_access(intrin);

   for (unsigned mi = 0; mi < info->num_row_tiles; mi++) {
      for (unsigned ni = 0; ni < info->num_col_tiles; ni++) {
         nir_def *tile_base_row =
            mi ? nir_imm_int(b, mi * info->tile.rows) : NULL;
         nir_def *tile_base_col =
            ni ? nir_imm_int(b, ni * info->tile.cols) : NULL;
         const unsigned tile_idx = tile_slice_index(info, mi, ni);
         nir_deref_instr *tile_slice =
            build_tile_array_deref(b, state, slice, tile_idx);

         lower_one_tile_load_store(b, load, layout, intrin->src[2].ssa, state,
                                   info, tile_slice, pointer,
                                   tile_base_row, tile_base_col, access, NULL);
      }
   }
}

static nir_op
get_cmat_conversion_op(enum glsl_base_type src,
                       enum glsl_base_type dst)
{
   if (src == GLSL_TYPE_BFLOAT16) {
      assert(dst == GLSL_TYPE_FLOAT);
      return nir_op_bf2f;

   } else if (dst == GLSL_TYPE_BFLOAT16) {
      assert(src == GLSL_TYPE_FLOAT);
      return nir_op_f2bf;

   } else {
      return nir_type_conversion_op(nir_get_nir_type_for_glsl_base_type(src),
                                    nir_get_nir_type_for_glsl_base_type(dst),
                                    nir_rounding_mode_undef);
   }
}

static nir_def *
convert_cmat_element(nir_builder *b, nir_def *value,
                     enum glsl_base_type src_type,
                     enum glsl_base_type dst_type)
{
   if (src_type == dst_type)
      return value;

   if (src_type == GLSL_TYPE_BFLOAT16 && dst_type != GLSL_TYPE_FLOAT) {
      value = nir_bf2f(b, value);
      src_type = GLSL_TYPE_FLOAT;
   } else if (dst_type == GLSL_TYPE_BFLOAT16 && src_type != GLSL_TYPE_FLOAT) {
      value = nir_build_alu1(b,
         get_cmat_conversion_op(src_type, GLSL_TYPE_FLOAT), value);
      src_type = GLSL_TYPE_FLOAT;
   }

   return nir_build_alu1(b, get_cmat_conversion_op(src_type, dst_type), value);
}

static bool
cmat_convert_can_use_aligned_repack(const struct glsl_cmat_description src_tile,
                                    const struct glsl_cmat_description dst_tile,
                                    enum glsl_base_type src_type,
                                    enum glsl_base_type dst_type)
{
   if (src_tile.rows != dst_tile.rows || src_tile.cols != dst_tile.cols)
      return false;

   const unsigned src_bits = glsl_base_type_get_bit_size(src_type);
   const unsigned dst_bits = glsl_base_type_get_bit_size(dst_type);

   if (src_bits == dst_bits && src_tile.use == dst_tile.use)
      return true;

   if (src_tile.use == GLSL_CMAT_USE_B || dst_tile.use == GLSL_CMAT_USE_B)
      return false;

   return src_bits == dst_bits || src_bits == 32 || dst_bits == 32;
}

static bool
cmat_convert_can_use_vnni(const struct glsl_cmat_description src_tile,
                          const struct glsl_cmat_description dst_tile,
                          enum glsl_base_type src_type,
                          enum glsl_base_type dst_type,
                          unsigned subgroup_size)
{
   return src_type == dst_type &&
          glsl_base_type_get_bit_size(src_type) == 16 &&
          (src_tile.use == GLSL_CMAT_USE_B) != (dst_tile.use == GLSL_CMAT_USE_B) &&
          src_tile.cols == dst_tile.cols &&
          (subgroup_size % src_tile.cols) == 0;
}

static nir_def *
load_cmat_src_tile(nir_builder *b,
                   struct lower_cmat_state *state,
                   nir_deref_instr *src_slice,
                   nir_def *const *preloaded_src_vecs,
                   unsigned tile_idx)
{
   if (preloaded_src_vecs)
      return preloaded_src_vecs[tile_idx];

   nir_deref_instr *src_tile_deref =
      build_tile_array_deref(b, state, src_slice, tile_idx);
   return nir_load_deref(b, src_tile_deref);
}

static void
lower_cmat_convert_aligned_repack(nir_builder *b,
                                  struct lower_cmat_state *state,
                                  nir_deref_instr *dst_slice,
                                  nir_deref_instr *src_slice,
                                  const slice_info *dst_info,
                                  const slice_info *src_info,
                                  nir_def *const *preloaded_src_vecs,
                                  enum glsl_base_type src_type,
                                  enum glsl_base_type dst_type)
{
   assert(src_info->num_row_tiles == dst_info->num_row_tiles);
   assert(src_info->num_col_tiles == dst_info->num_col_tiles);

   const unsigned src_bits = glsl_base_type_get_bit_size(src_type);
   const unsigned dst_bits = glsl_base_type_get_bit_size(dst_type);
   const unsigned src_packing = 32u / src_bits;
   const unsigned dst_packing = 32u / dst_bits;
   const unsigned src_comps = glsl_get_vector_elements(src_info->type);
   const unsigned dst_comps = glsl_get_vector_elements(dst_info->type);
   const unsigned num_tiles = dst_info->num_row_tiles * dst_info->num_col_tiles;
   assert(src_comps * src_packing == dst_comps * dst_packing);

   const bool bitwise_copy =
      src_type == dst_type ||
      (src_bits == dst_bits &&
       glsl_base_type_is_integer(src_type) &&
       glsl_base_type_is_integer(dst_type));

   for (unsigned t = 0; t < num_tiles; t++) {
      nir_def *src_vec = load_cmat_src_tile(b, state, src_slice,
                                            preloaded_src_vecs, t);
      nir_deref_instr *dst_tile_deref =
         build_tile_array_deref(b, state, dst_slice, t);
      if (bitwise_copy) {
         nir_store_deref(b, dst_tile_deref, src_vec,
                         nir_component_mask(dst_comps));
         continue;
      }

      nir_def *elements[NIR_MAX_VEC_COMPONENTS * INTEL_CMAT_MAX_PACKING_FACTOR];
      nir_def *results[NIR_MAX_VEC_COMPONENTS];

      for (unsigned c = 0; c < src_comps; c++) {
         nir_def *packed = nir_channel(b, src_vec, c);
         nir_def *unpacked = src_packing > 1 ?
            nir_slice_unpack_intel(b, src_packing, src_bits, packed) : packed;
         for (unsigned e = 0; e < src_packing; e++) {
            nir_def *value = nir_channel(b, unpacked, e);
            elements[c * src_packing + e] =
               convert_cmat_element(b, value, src_type, dst_type);
         }
      }

      for (unsigned c = 0; c < dst_comps; c++) {
         results[c] = dst_packing == 1 ?
            elements[c] :
            nir_slice_pack_intel(
               b, nir_vec(b, &elements[c * dst_packing], dst_packing));
      }

      nir_store_deref(b, dst_tile_deref, nir_vec(b, results, dst_comps),
                      nir_component_mask(dst_comps));
   }
}

static void
lower_cmat_convert_vnni(nir_builder *b,
                        struct lower_cmat_state *state,
                        nir_deref_instr *dst_slice,
                        nir_deref_instr *src_slice,
                        const slice_info *dst_info,
                        const slice_info *src_info,
                        nir_def *const *preloaded_src_vecs)
{
   const unsigned packing = 2;
   const unsigned elem_bytes = 2;
   const bool to_b = dst_info->tile.use == GLSL_CMAT_USE_B;
   const unsigned subgroup_size = state->subgroup_size;
   const unsigned cluster_size =
      to_b ? dst_info->tile.cols : src_info->tile.cols;
   const unsigned packed_row_count = subgroup_size / cluster_size;
   const unsigned dst_comps = glsl_get_vector_elements(dst_info->type);

   assert(src_info->tile.cols == dst_info->tile.cols);
   assert(src_info->num_col_tiles == dst_info->num_col_tiles);

   for (unsigned dtr = 0; dtr < dst_info->num_row_tiles; dtr++) {
      for (unsigned dtc = 0; dtc < dst_info->num_col_tiles; dtc++) {
         const unsigned dtbr = dtr * dst_info->tile.rows;
         const unsigned src_tr_begin = dtbr / src_info->tile.rows;
         const unsigned src_tr_end =
            DIV_ROUND_UP(dtbr + dst_info->tile.rows, src_info->tile.rows);
         assert(src_tr_end - src_tr_begin <= 4);

         nir_def *local_src_vecs[4];
         for (unsigned str = src_tr_begin; str < src_tr_end; str++) {
            local_src_vecs[str - src_tr_begin] = load_cmat_src_tile(
               b, state, src_slice, preloaded_src_vecs,
               tile_slice_index(src_info, str, dtc));
         }

         nir_def *results[NIR_MAX_VEC_COMPONENTS];

         for (unsigned dc = 0; dc < dst_comps; dc++) {
            nir_def *srcs[2];
            uint8_t offs[2] = { 0, 0 };

            for (unsigned de = 0; de < 2; de++) {
               unsigned src_tile_r, src_comp;
               unsigned src_byte_offset;

               if (to_b) {
                  const unsigned matrix_row =
                     packing * packed_row_count * dc + de + dtbr;
                  src_tile_r = matrix_row / src_info->tile.rows;
                  const unsigned in_tile_row =
                     matrix_row % src_info->tile.rows;
                  const unsigned cp_src_nb = src_info->tile.cols / packing;
                  const unsigned row_step_src = subgroup_size / cp_src_nb;
                  src_comp = in_tile_row / row_step_src;
                  const unsigned lane_row = in_tile_row % row_step_src;
                  src_byte_offset =
                     lane_row * src_info->tile.cols * elem_bytes;
               } else {
                  const unsigned cp_dst_nb = dst_info->tile.cols / packing;
                  const unsigned row_step_dst_nb = subgroup_size / cp_dst_nb;
                  const unsigned matrix_row_base = row_step_dst_nb * dc + dtbr;
                  src_tile_r = matrix_row_base / src_info->tile.rows;
                  const unsigned in_tile_row =
                     matrix_row_base % src_info->tile.rows;
                  src_comp = in_tile_row / (packing * packed_row_count);
                  const unsigned src_elem_base = in_tile_row % packing;
                  src_byte_offset =
                     (packing * de + src_elem_base) * elem_bytes;

                  assert(in_tile_row + (packed_row_count - 1) * packing <
                         src_info->tile.rows);
                  assert(in_tile_row % (packing * packed_row_count) < packing);
               }

               assert(src_tile_r >= src_tr_begin && src_tile_r < src_tr_end);
               assert(src_byte_offset <= UINT8_MAX);
               srcs[de] = nir_channel(b,
                                      local_src_vecs[src_tile_r - src_tr_begin],
                                      src_comp);
               offs[de] = src_byte_offset;
            }

            results[dc] = to_b ?
               nir_slice_to_vnni_intel(b, srcs[0], srcs[1],
                                       .cluster_size = cluster_size,
                                       .offset0 = offs[0],
                                       .offset1 = offs[1]) :
               nir_slice_from_vnni_intel(b, srcs[0], srcs[1],
                                         .cluster_size = cluster_size,
                                         .offset0 = offs[0],
                                         .offset1 = offs[1]);
         }

         const unsigned dst_tile_idx = dtr * dst_info->num_col_tiles + dtc;
         nir_deref_instr *dst_tile_deref =
            build_tile_array_deref(b, state, dst_slice, dst_tile_idx);
         nir_store_deref(b, dst_tile_deref, nir_vec(b, results, dst_comps),
                         nir_component_mask(dst_comps));
      }
   }
}

static nir_def *
build_cmat_element_coordinate(nir_builder *b,
                              struct lower_cmat_state *state,
                              const slice_info *info,
                              nir_def *invocation,
                              nir_def *tile_index,
                              nir_def *component,
                              nir_def *packed_element);

static void
lower_cmat_convert_gather(nir_builder *b,
                          struct lower_cmat_state *state,
                          nir_deref_instr *dst_slice,
                          nir_deref_instr *src_slice,
                          const slice_info *dst_info,
                          const slice_info *src_info,
                          nir_def *const *preloaded_src_vecs,
                          enum glsl_base_type src_type,
                          enum glsl_base_type dst_type,
                          bool transpose,
                          bool debug_shuffle)
{
   const unsigned src_bits = glsl_base_type_get_bit_size(src_type);
   const unsigned src_comps = glsl_get_vector_elements(src_info->type);
   const unsigned dst_comps = glsl_get_vector_elements(dst_info->type);
   const unsigned src_cols = src_info->tile.use == GLSL_CMAT_USE_B ?
      src_info->tile.cols : src_info->tile.cols / src_info->packing_factor;
   const unsigned src_row_step = state->subgroup_size / src_cols;
   nir_def *invocation = nir_load_subgroup_invocation(b);

   for (unsigned dtr = 0; dtr < dst_info->num_row_tiles; dtr++) {
      for (unsigned dtc = 0; dtc < dst_info->num_col_tiles; dtc++) {
         const unsigned dst_tile_idx = dtr * dst_info->num_col_tiles + dtc;
         const unsigned dst_r0 = dtr * dst_info->tile.rows;
         const unsigned dst_c0 = dtc * dst_info->tile.cols;
         const unsigned src_r0 = transpose ? dst_c0 : dst_r0;
         const unsigned src_c0 = transpose ? dst_r0 : dst_c0;
         const unsigned src_r1 = src_r0 + (transpose ? dst_info->tile.cols :
                                                       dst_info->tile.rows);
         const unsigned src_c1 = src_c0 + (transpose ? dst_info->tile.rows :
                                                       dst_info->tile.cols);
         const unsigned src_tr_begin = src_r0 / src_info->tile.rows;
         const unsigned src_tr_end = DIV_ROUND_UP(src_r1, src_info->tile.rows);
         const unsigned src_tc_begin = src_c0 / src_info->tile.cols;
         const unsigned src_tc_end = DIV_ROUND_UP(src_c1, src_info->tile.cols);
         const unsigned num_src_r = src_tr_end - src_tr_begin;
         const unsigned num_src_c = src_tc_end - src_tc_begin;
         const bool multi_src_r = num_src_r > 1;
         const bool multi_src_c = num_src_c > 1;
         assert(num_src_r * num_src_c <= 16);

         nir_def *local_src_vecs[16];
         for (unsigned str = src_tr_begin; str < src_tr_end; str++) {
            for (unsigned stc = src_tc_begin; stc < src_tc_end; stc++) {
               const unsigned idx =
                  (str - src_tr_begin) * num_src_c + (stc - src_tc_begin);
               local_src_vecs[idx] = load_cmat_src_tile(
                  b, state, src_slice, preloaded_src_vecs,
                  str * src_info->num_col_tiles + stc);
            }
         }

         nir_def *results[NIR_MAX_VEC_COMPONENTS];

         for (unsigned dc = 0; dc < dst_comps; dc++) {
            nir_def *elements[INTEL_CMAT_MAX_PACKING_FACTOR];
            for (unsigned e = 0; e < dst_info->packing_factor; e++) {
               nir_def *coord = build_cmat_element_coordinate(
                  b, state, dst_info, invocation, nir_imm_int(b, dst_tile_idx),
                  nir_imm_int(b, dc), nir_imm_int(b, e));
               nir_def *row = nir_channel(b, coord, transpose ? 1 : 0);
               nir_def *col = nir_channel(b, coord, transpose ? 0 : 1);
               nir_def *tile_row = nir_udiv_imm(b, row, src_info->tile.rows);
               nir_def *tile_col = nir_udiv_imm(b, col, src_info->tile.cols);
               row = nir_umod_imm(b, row, src_info->tile.rows);
               col = nir_umod_imm(b, col, src_info->tile.cols);

               nir_def *element;
               if (src_info->tile.use == GLSL_CMAT_USE_B) {
                  element = nir_umod_imm(b, row, src_info->packing_factor);
                  row = nir_udiv_imm(b, row, src_info->packing_factor);
               } else {
                  element = nir_umod_imm(b, col, src_info->packing_factor);
                  col = nir_udiv_imm(b, col, src_info->packing_factor);
               }

               nir_def *component = nir_udiv_imm(b, row, src_row_step);
               nir_def *lane = nir_iadd(b, col,
                  nir_imul_imm(b, nir_umod_imm(b, row, src_row_step), src_cols));
               nir_def *byte_off = debug_shuffle ? NULL :
                  nir_u2u16(b, nir_ishl_imm(b, nir_iadd(b, lane,
                     nir_imul_imm(b, component, state->subgroup_size)), 2));

               nir_def *value = NULL;
               for (unsigned str = src_tr_begin; str < src_tr_end; str++) {
                  for (unsigned stc = src_tc_begin; stc < src_tc_end; stc++) {
                     const unsigned local_idx =
                        (str - src_tr_begin) * num_src_c + (stc - src_tc_begin);
                     nir_def *src_tile_vec = local_src_vecs[local_idx];
                     nir_def *picked;
                     if (debug_shuffle) {
                        picked = NULL;
                        for (unsigned sc = 0; sc < src_comps; sc++) {
                           nir_def *shuffled = nir_shuffle(
                              b, nir_channel(b, src_tile_vec, sc), lane);
                           picked = sc == 0 ? shuffled :
                              nir_bcsel(b, nir_ieq_imm(b, component, sc),
                                        shuffled, picked);
                        }
                     } else {
                        picked = nir_shuffle_intel(b, src_tile_vec, byte_off);
                     }

                     if (!value) {
                        value = picked;
                     } else {
                        nir_def *match = NULL;
                        if (multi_src_r)
                           match = nir_ieq_imm(b, tile_row, str);
                        if (multi_src_c) {
                           nir_def *col_match = nir_ieq_imm(b, tile_col, stc);
                           match = match ? nir_iand(b, match, col_match) :
                                           col_match;
                        }
                        value = nir_bcsel(b, match, picked, value);
                     }
                  }
               }

               if (src_info->packing_factor > 1) {
                  nir_def *shift =
                     nir_ishl_imm(b, element, util_logbase2(src_bits));
                  value = nir_u2uN(b, nir_ushr(b, value, shift), src_bits);
               }

               elements[e] = convert_cmat_element(b, value, src_type, dst_type);
            }

            results[dc] = dst_info->packing_factor > 1 ?
               nir_pack_bits(b, nir_vec(b, elements, dst_info->packing_factor),
                             32) :
               elements[0];
         }

         nir_deref_instr *dst_tile_deref =
            build_tile_array_deref(b, state, dst_slice, dst_tile_idx);
         nir_store_deref(b, dst_tile_deref, nir_vec(b, results, dst_comps),
                         nir_component_mask(dst_comps));
      }
   }
}

/* Lower cmat_convert/cmat_transpose directly in NIR using Intel intrinsics
 * for data shuffling (slice_pack/unpack_intel, slice_to/from_vnni_intel,
 * shuffle_intel) and NIR ALU conversions.
 */
static void
lower_cmat_convert_or_transpose(nir_builder *b, nir_intrinsic_instr *intrin,
                                struct lower_cmat_state *state,
                                bool transpose)
{
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intrin);
   nir_deref_instr *dst_slice = nir_src_as_deref(intrin->src[0]);
   nir_deref_instr *src_slice = nir_src_as_deref(intrin->src[1]);

   const slice_info *dst_info = get_slice_info(state, dst_slice);
   const slice_info *src_info = get_slice_info(state, src_slice);

   if (!transpose) {
      assert(src_info->full.rows == dst_info->full.rows);
      assert(src_info->full.cols == dst_info->full.cols);
   } else {
      assert(src_info->full.rows == dst_info->full.cols);
      assert(src_info->full.cols == dst_info->full.rows);
   }
   assert(src_info->full.scope == dst_info->full.scope);

   /* Saturation is only defined for float8 conversions. */
   assert(!nir_intrinsic_saturate(intrin));

   if (!transpose &&
       cmat_descriptions_are_equal(src_info->full, dst_info->full)) {
      assert(cmat_descriptions_are_equal(src_info->tile, dst_info->tile));
      assert(src_info->num_row_tiles == dst_info->num_row_tiles);
      assert(src_info->num_col_tiles == dst_info->num_col_tiles);
      const unsigned num_tiles = dst_info->num_row_tiles * dst_info->num_col_tiles;
      for (unsigned t = 0; t < num_tiles; t++) {
         nir_copy_deref(b,
                        build_tile_array_deref(b, state, dst_slice, t),
                        build_tile_array_deref(b, state, src_slice, t));
      }
      b->fp_math_ctrl = nir_fp_fast_math;
      return;
   }

   const nir_cmat_signed signed_mask = nir_intrinsic_cmat_signed_mask(intrin);
   const enum glsl_base_type src_type = glsl_apply_signedness_to_base_type(
      (enum glsl_base_type)src_info->tile.element_type,
      signed_mask & NIR_CMAT_A_SIGNED);
   const enum glsl_base_type dst_type = glsl_apply_signedness_to_base_type(
      (enum glsl_base_type)dst_info->tile.element_type,
      signed_mask & NIR_CMAT_RESULT_SIGNED);

   /* Only preload all source tiles upfront if src and dst may alias.  Loading
    * tiles on demand keeps register live ranges much shorter on large
    * multi-tile conversions.
    */
   nir_def **preloaded_src_vecs = NULL;
   if (nir_deref_instr_get_variable(src_slice) ==
       nir_deref_instr_get_variable(dst_slice)) {
      const unsigned src_num_tiles =
         src_info->num_row_tiles * src_info->num_col_tiles;
      preloaded_src_vecs =
         ralloc_array(state->temp_ctx, nir_def *, src_num_tiles);
      for (unsigned t = 0; t < src_num_tiles; t++) {
         nir_deref_instr *src_tile_deref =
            build_tile_array_deref(b, state, src_slice, t);
         preloaded_src_vecs[t] = nir_load_deref(b, src_tile_deref);
      }
   }

   if (INTEL_DEBUG(DEBUG_CMAT_CONVERT)) {
      lower_cmat_convert_gather(b, state, dst_slice, src_slice, dst_info,
                                src_info, preloaded_src_vecs, src_type,
                                dst_type, transpose, true);
   } else if (!transpose &&
              cmat_convert_can_use_aligned_repack(src_info->tile, dst_info->tile,
                                                  src_type, dst_type)) {
      lower_cmat_convert_aligned_repack(b, state, dst_slice, src_slice,
                                        dst_info, src_info, preloaded_src_vecs,
                                        src_type, dst_type);
   } else if (!transpose &&
              cmat_convert_can_use_vnni(src_info->tile, dst_info->tile,
                                        src_type, dst_type,
                                        state->subgroup_size)) {
      lower_cmat_convert_vnni(b, state, dst_slice, src_slice, dst_info,
                              src_info, preloaded_src_vecs);
   } else {
      lower_cmat_convert_gather(b, state, dst_slice, src_slice, dst_info,
                                src_info, preloaded_src_vecs, src_type,
                                dst_type, transpose, false);
   }

   b->fp_math_ctrl = nir_fp_fast_math;
}

static void
lower_cmat_unary_op(nir_builder *b, nir_intrinsic_instr *intrin,
                    struct lower_cmat_state *state)
{
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intrin);
   nir_deref_instr *dst_slice = nir_src_as_deref(intrin->src[0]);
   nir_deref_instr *src_slice = nir_src_as_deref(intrin->src[1]);

   const slice_info *info = get_slice_info(state, dst_slice);
   ASSERTED const slice_info *src_info = get_slice_info(state, src_slice);
   assert(cmat_descriptions_are_equal(src_info->tile, info->tile));
   assert(info->num_row_tiles == src_info->num_row_tiles);
   assert(info->num_col_tiles == src_info->num_col_tiles);

   const unsigned bits = glsl_base_type_bit_size(info->tile.element_type);
   const unsigned num_components = glsl_get_vector_elements(info->type);

   const unsigned num_tiles = info->num_row_tiles * info->num_col_tiles;
   for (unsigned t = 0; t < num_tiles; t++) {
      nir_deref_instr *dst_tile = build_tile_array_deref(b, state, dst_slice, t);
      nir_deref_instr *src_tile = build_tile_array_deref(b, state, src_slice, t);

      nir_def *src = nir_load_deref(b, src_tile);
      nir_def *results[NIR_MAX_VEC_COMPONENTS];

      for (unsigned i = 0; i < num_components; i++) {
         nir_def *val = nir_channel(b, src, i);
         results[i] =
            nir_pack_bits(b, nir_build_alu1(b, nir_intrinsic_alu_op(intrin),
                                            nir_unpack_bits(b, val, bits)),
                          info->packing_factor * bits);
      }

      nir_store_deref(b, dst_tile, nir_vec(b, results, num_components),
                      nir_component_mask(num_components));
   }
   b->fp_math_ctrl = nir_fp_fast_math;
}

static void
lower_cmat_binary_op(nir_builder *b, nir_intrinsic_instr *intrin,
                     struct lower_cmat_state *state)
{
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intrin);
   nir_deref_instr *dst_slice = nir_src_as_deref(intrin->src[0]);
   nir_deref_instr *src_a_slice = nir_src_as_deref(intrin->src[1]);
   nir_deref_instr *src_b_slice = nir_src_as_deref(intrin->src[2]);

   const slice_info *info = get_slice_info(state, dst_slice);
   ASSERTED const slice_info *src_a_info = get_slice_info(state, src_a_slice);
   ASSERTED const slice_info *src_b_info = get_slice_info(state, src_b_slice);

   assert(cmat_descriptions_are_equal(info->full, src_a_info->full));
   assert(cmat_descriptions_are_equal(info->full, src_b_info->full));

   const unsigned bits = glsl_base_type_bit_size(info->tile.element_type);
   const unsigned num_components = glsl_get_vector_elements(info->type);

   const unsigned num_tiles = info->num_row_tiles * info->num_col_tiles;
   for (unsigned t = 0; t < num_tiles; t++) {
      nir_deref_instr *dst_tile = build_tile_array_deref(b, state, dst_slice, t);
      nir_deref_instr *src_a_tile = build_tile_array_deref(b, state, src_a_slice, t);
      nir_deref_instr *src_b_tile = build_tile_array_deref(b, state, src_b_slice, t);

      nir_def *src_a = nir_load_deref(b, src_a_tile);
      nir_def *src_b = nir_load_deref(b, src_b_tile);
      nir_def *results[NIR_MAX_VEC_COMPONENTS];

      for (unsigned i = 0; i < num_components; i++) {
         nir_def *val_a = nir_channel(b, src_a, i);
         nir_def *val_b = nir_channel(b, src_b, i);

         results[i] =
            nir_pack_bits(b, nir_build_alu2(b, nir_intrinsic_alu_op(intrin),
                                            nir_unpack_bits(b, val_a, bits),
                                            nir_unpack_bits(b, val_b, bits)),
                          info->packing_factor * bits);
      }

      nir_store_deref(b, dst_tile, nir_vec(b, results, num_components),
                      nir_component_mask(num_components));
   }
   b->fp_math_ctrl = nir_fp_fast_math;
}

static void
lower_cmat_scalar_op(nir_builder *b, nir_intrinsic_instr *intrin,
                     struct lower_cmat_state *state)
{
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intrin);
   nir_deref_instr *dst_slice = nir_src_as_deref(intrin->src[0]);
   nir_deref_instr *src_slice = nir_src_as_deref(intrin->src[1]);
   nir_def *scalar = intrin->src[2].ssa;

   const slice_info *info = get_slice_info(state, dst_slice);
   ASSERTED const slice_info *src_info = get_slice_info(state, src_slice);
   assert(cmat_descriptions_are_equal(info->full, src_info->full));

   const unsigned bits = glsl_base_type_bit_size(info->tile.element_type);
   const unsigned num_components = glsl_get_vector_elements(info->type);

   const unsigned num_tiles = info->num_row_tiles * info->num_col_tiles;
   for (unsigned t = 0; t < num_tiles; t++) {
      nir_deref_instr *dst_tile = build_tile_array_deref(b, state, dst_slice, t);
      nir_deref_instr *src_tile = build_tile_array_deref(b, state, src_slice, t);

      nir_def *src = nir_load_deref(b, src_tile);
      nir_def *results[NIR_MAX_VEC_COMPONENTS];

      for (unsigned i = 0; i < num_components; i++) {
         nir_def *val = nir_channel(b, src, i);

         results[i] =
            nir_pack_bits(b, nir_build_alu2(b, nir_intrinsic_alu_op(intrin),
                                            nir_unpack_bits(b, val, bits),
                                            scalar),
                          info->packing_factor * bits);
      }

      nir_store_deref(b, dst_tile, nir_vec(b, results, num_components),
                      nir_component_mask(num_components));
   }
   b->fp_math_ctrl = nir_fp_fast_math;
}

/* Reduce helpers.
 *
 * Reductions operate on Accumulator matrices.  The Acc storage tile layout
 * (Intel non-B, row-major-register):
 *   cp        = tile.cols / packing
 *   row_step  = sg / cp
 *   for lane L:
 *     lane_row   = L / cp
 *     packed_col = L % cp
 *   for component i, packing elem j:
 *     matrix_row = lane_row + i * row_step
 *     matrix_col = packed_col * packing + j
 *
 * The user-provided combine function takes two scalar element-typed inputs
 * and writes the combined scalar to an out-parameter.  We call it for each
 * pair we want to combine (both within a lane and across lanes).
 */

static nir_def *
call_combine(nir_builder *b, nir_function *fnptr,
             nir_deref_instr *tmp_deref,
             nir_def *a, nir_def *b_val)
{
   nir_call(b, fnptr, &tmp_deref->def, a, b_val);
   return nir_load_deref(b, tmp_deref);
}

/* Reduce a single Acc storage tile slice according to the reduce flags.
 * Returns a slice vec of the same shape with the reduced result replicated
 * along the reduced dimension(s).
 */
static nir_def *
reduce_single_tile(nir_builder *b, struct lower_cmat_state *state,
                   const slice_info *info, nir_cmat_reduce reduce,
                   nir_function *fnptr, nir_deref_instr *tmp_deref,
                   nir_def *src_vec)
{
   const unsigned packing = info->packing_factor;
   const unsigned num_components = glsl_get_vector_elements(info->type);
   const unsigned bits = glsl_base_type_bit_size(info->tile.element_type);
   const unsigned cols = (unsigned)info->tile.cols;
   const unsigned cp = cols / packing;

   assert(info->tile.use == GLSL_CMAT_USE_ACCUMULATOR);

   nir_def *elems[NIR_MAX_VEC_COMPONENTS][INTEL_CMAT_MAX_PACKING_FACTOR];
   for (unsigned c = 0; c < num_components; c++) {
      nir_def *chan = nir_channel(b, src_vec, c);
      if (packing > 1) {
         nir_def *unpacked = nir_unpack_bits(b, chan, bits);
         for (unsigned j = 0; j < packing; j++)
            elems[c][j] = nir_channel(b, unpacked, j);
      } else {
         elems[c][0] = chan;
      }
   }

   /* COLUMN reduce: combine across components (within a lane) and across
    * lane_row groups (stride cp), then replicate to all components.
    */
   if (reduce & NIR_CMAT_REDUCE_COLUMN) {
      for (unsigned j = 0; j < packing; j++) {
         nir_def *acc = elems[0][j];
         for (unsigned c = 1; c < num_components; c++)
            acc = call_combine(b, fnptr, tmp_deref, acc, elems[c][j]);

         for (unsigned mask = cp; mask < state->subgroup_size; mask *= 2) {
            nir_def *other = nir_shuffle(b, acc,
                                         nir_ixor(b,
                                                  nir_load_subgroup_invocation(b),
                                                  nir_imm_int(b, mask)));
            acc = call_combine(b, fnptr, tmp_deref, acc, other);
         }

         for (unsigned c = 0; c < num_components; c++)
            elems[c][j] = acc;
      }
   }

   /* ROW reduce: combine packed elements within each dword, then across
    * the cp lanes holding the row, and replicate across packed elements.
    */
   if (reduce & NIR_CMAT_REDUCE_ROW) {
      /* If COLUMN reduction already ran, every component holds the same
       * column-reduced values, so reduce component 0 and broadcast.
       */
      const unsigned row_comps =
         (reduce & NIR_CMAT_REDUCE_COLUMN) ? 1 : num_components;
      for (unsigned c = 0; c < row_comps; c++) {
         nir_def *acc = elems[c][0];
         for (unsigned j = 1; j < packing; j++)
            acc = call_combine(b, fnptr, tmp_deref, acc, elems[c][j]);

         for (unsigned mask = 1; mask < cp; mask *= 2) {
            nir_def *other = nir_shuffle(b, acc,
                                         nir_ixor(b,
                                                  nir_load_subgroup_invocation(b),
                                                  nir_imm_int(b, mask)));
            acc = call_combine(b, fnptr, tmp_deref, acc, other);
         }

         for (unsigned j = 0; j < packing; j++)
            elems[c][j] = acc;
      }

      if (reduce & NIR_CMAT_REDUCE_COLUMN) {
         for (unsigned c = 1; c < num_components; c++) {
            for (unsigned j = 0; j < packing; j++)
               elems[c][j] = elems[0][j];
         }
      }
   }

   nir_def *result_comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < num_components; c++) {
      if (packing > 1) {
         nir_def *parts[INTEL_CMAT_MAX_PACKING_FACTOR];
         for (unsigned j = 0; j < packing; j++)
            parts[j] = elems[c][j];
         result_comps[c] = nir_pack_bits(b, nir_vec(b, parts, packing),
                                         packing * bits);
      } else {
         result_comps[c] = elems[c][0];
      }
   }
   return nir_vec(b, result_comps, num_components);
}

/* Combine two partial reductions tile-by-tile into one.
 *
 * For COLUMN reduce, all components hold identical column-reduced values, so
 * we only combine component 0 and replicate across components.  For ROW
 * reduce, all packed elements within a dword hold identical row-reduced
 * values, so we only combine element 0 and replicate across packed elements.
 */
static nir_def *
combine_tiles(nir_builder *b, const slice_info *info, nir_cmat_reduce reduce,
              nir_function *fnptr, nir_deref_instr *tmp_deref,
              nir_def *src0, nir_def *src1)
{
   const unsigned packing = info->packing_factor;
   const unsigned num_components = glsl_get_vector_elements(info->type);
   const unsigned bits = glsl_base_type_bit_size(info->tile.element_type);
   const unsigned active_comps =
      (reduce & NIR_CMAT_REDUCE_COLUMN) ? 1 : num_components;
   const unsigned active_elems =
      (reduce & NIR_CMAT_REDUCE_ROW) ? 1 : packing;

   nir_def *result_comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < active_comps; c++) {
      nir_def *a_chan = nir_channel(b, src0, c);
      nir_def *b_chan = nir_channel(b, src1, c);
      if (packing > 1) {
         nir_def *a_unpacked = nir_unpack_bits(b, a_chan, bits);
         nir_def *b_unpacked = nir_unpack_bits(b, b_chan, bits);
         nir_def *parts[INTEL_CMAT_MAX_PACKING_FACTOR];
         for (unsigned j = 0; j < active_elems; j++) {
            parts[j] = call_combine(b, fnptr, tmp_deref,
                                    nir_channel(b, a_unpacked, j),
                                    nir_channel(b, b_unpacked, j));
         }
         for (unsigned j = active_elems; j < packing; j++)
            parts[j] = parts[0];
         result_comps[c] = nir_pack_bits(b, nir_vec(b, parts, packing),
                                         packing * bits);
      } else {
         result_comps[c] = call_combine(b, fnptr, tmp_deref, a_chan, b_chan);
      }
   }
   for (unsigned c = active_comps; c < num_components; c++)
      result_comps[c] = result_comps[0];
   return nir_vec(b, result_comps, num_components);
}

static nir_def *
reduce_2x2_fast_pick_dword(nir_builder *b, nir_def *left_tile,
                           nir_def *right_tile, nir_def *lane,
                           nir_def *col_hi, nir_def *comp_hi)
{
   nir_def *picked = NULL;
   for (unsigned c = 0; c < 2; c++) {
      nir_def *left = nir_shuffle(b, nir_channel(b, left_tile, c), lane);
      nir_def *right = nir_shuffle(b, nir_channel(b, right_tile, c), lane);
      nir_def *col_picked = nir_bcsel(b, col_hi, right, left);
      if (c == 0)
         picked = col_picked;
      else
         picked = nir_bcsel(b, comp_hi, col_picked, picked);
   }
   return picked;
}

/* Fast path for the common 16-bit Acc 2x2 downsample case where source and
 * destination use the same 8x16 storage tile and source has twice as many
 * row and column tiles as the destination.  Each destination component maps
 * to a fixed source row-tile half and each destination packed column maps to
 * one of two source column tiles, so we only need to shuffle the two possible
 * source components from the two possible column tiles.  The generic fallback
 * below scans neighboring source tiles/components per scalar.
 */
static bool
lower_cmat_reduce_2x2_fast(nir_builder *b, struct lower_cmat_state *state,
                           const slice_info *dst_info,
                           const slice_info *src_info,
                           nir_function *fnptr,
                           nir_deref_instr *tmp_deref,
                           nir_deref_instr *dst_slice,
                           nir_deref_instr *src_slice)
{
   if (state->subgroup_size != 32 ||
       !cmat_descriptions_are_equal(src_info->tile, dst_info->tile) ||
       glsl_base_type_bit_size(src_info->tile.element_type) != 16 ||
       src_info->tile.rows != 8 || src_info->tile.cols != 16 ||
       src_info->num_row_tiles != 2 * dst_info->num_row_tiles ||
       src_info->num_col_tiles != 2 * dst_info->num_col_tiles)
      return false;

   assert(src_info->packing_factor == 2 && dst_info->packing_factor == 2);
   assert(glsl_get_vector_elements(src_info->type) == 2 &&
          glsl_get_vector_elements(dst_info->type) == 2);

   const unsigned cp = 8;
   const unsigned row_step = 4;

   nir_def *invocation = nir_load_subgroup_invocation(b);
   nir_def *dst_lane_row = nir_udiv_imm(b, invocation, cp);
   nir_def *dst_packed_col = nir_umod_imm(b, invocation, cp);

   nir_def *col_hi = nir_ine_imm(b, nir_iand_imm(b, dst_packed_col, 4), 0);
   nir_def *comp_hi = nir_ine_imm(b, nir_iand_imm(b, dst_lane_row, 2), 0);
   nir_def *src_lane_row0 =
      nir_iand_imm(b, nir_ishl_imm(b, dst_lane_row, 1), row_step - 1);
   nir_def *src_lane_row1 = nir_iadd_imm(b, src_lane_row0, 1);
   nir_def *src_packed_col_base =
      nir_ishl_imm(b, nir_iand_imm(b, dst_packed_col, 3), 1);

   for (unsigned dst_t_r = 0; dst_t_r < dst_info->num_row_tiles; dst_t_r++) {
   for (unsigned dst_t_c = 0; dst_t_c < dst_info->num_col_tiles; dst_t_c++) {
      nir_def *dst_components_arr[2] = {};

      for (unsigned dst_comp = 0; dst_comp < 2; dst_comp++) {
         nir_def *packed_elems[2] = {};

         const unsigned src_t_r = 2 * dst_t_r + dst_comp;
         const unsigned src_t_c0 = 2 * dst_t_c;
         const unsigned src_t_c1 = src_t_c0 + 1;
         nir_def *left_tile = nir_load_deref(
            b, build_tile_array_deref(
               b, state, src_slice,
               tile_slice_index(src_info, src_t_r, src_t_c0)));
         nir_def *right_tile = nir_load_deref(
            b, build_tile_array_deref(
               b, state, src_slice,
               tile_slice_index(src_info, src_t_r, src_t_c1)));

         for (unsigned dst_elem = 0; dst_elem < 2; dst_elem++) {
            nir_def *src_packed_col =
               nir_iadd_imm(b, src_packed_col_base, dst_elem);
            nir_def *src_lane0 =
               nir_iadd(b, nir_imul_imm(b, src_lane_row0, cp),
                        src_packed_col);
            nir_def *src_lane1 =
               nir_iadd(b, nir_imul_imm(b, src_lane_row1, cp),
                        src_packed_col);

            nir_def *dword0 =
               reduce_2x2_fast_pick_dword(b, left_tile, right_tile,
                                          src_lane0, col_hi, comp_hi);
            nir_def *dword1 =
               reduce_2x2_fast_pick_dword(b, left_tile, right_tile,
                                          src_lane1, col_hi, comp_hi);

            nir_def *src0 = nir_unpack_bits(b, dword0, 16);
            nir_def *src1 = nir_unpack_bits(b, dword1, 16);
            nir_def *combined = call_combine(b, fnptr, tmp_deref,
                                             nir_channel(b, src0, 0),
                                             nir_channel(b, src0, 1));
            combined = call_combine(b, fnptr, tmp_deref, combined,
                                    nir_channel(b, src1, 0));
            combined = call_combine(b, fnptr, tmp_deref, combined,
                                    nir_channel(b, src1, 1));
            packed_elems[dst_elem] = combined;
         }

         dst_components_arr[dst_comp] =
            nir_pack_bits(b, nir_vec(b, packed_elems, 2), 32);
      }

      const unsigned dst_t = dst_t_r * dst_info->num_col_tiles + dst_t_c;
      nir_deref_instr *dt = build_tile_array_deref(b, state, dst_slice, dst_t);
      nir_store_deref(b, dt, nir_vec(b, dst_components_arr, 2),
                      nir_component_mask(2));
   }
   }

   return true;
}

/* 2x2 reduce: dst[r][c] = combine(src[2r][2c], src[2r][2c+1],
 *                                 src[2r+1][2c], src[2r+1][2c+1]).
 * src has 2x dimensions of dst in each direction.
 *
 * Per dst (lane, comp, elem), compute the matrix (row, col) in dst, then
 * the 4 source positions, and shuffle them to the current lane via
 * shuffle_intel.  Combine with the user's function.
 */
static void
lower_cmat_reduce_2x2_inline(nir_builder *b, struct lower_cmat_state *state,
                             const slice_info *dst_info,
                             const slice_info *src_info,
                             nir_function *fnptr,
                             nir_deref_instr *tmp_deref,
                             nir_deref_instr *dst_slice,
                             nir_deref_instr *src_slice)
{
   if (lower_cmat_reduce_2x2_fast(b, state, dst_info, src_info, fnptr,
                                  tmp_deref, dst_slice, src_slice))
      return;

   assert(src_info->tile.rows == dst_info->tile.rows);
   assert(src_info->tile.cols == dst_info->tile.cols);
   assert(src_info->num_row_tiles == 2 * dst_info->num_row_tiles);
   assert(src_info->num_col_tiles == 2 * dst_info->num_col_tiles);

   const unsigned subgroup_size = state->subgroup_size;
   const unsigned src_packing = src_info->packing_factor;
   const unsigned dst_packing = dst_info->packing_factor;
   const unsigned src_bits = glsl_base_type_bit_size(src_info->tile.element_type);
   const unsigned dst_bits = glsl_base_type_bit_size(dst_info->tile.element_type);
   const unsigned dst_components =
      glsl_get_vector_elements(dst_info->type);

   nir_def *invocation = nir_load_subgroup_invocation(b);

   const unsigned dst_cp = (unsigned)dst_info->tile.cols / dst_packing;
   const unsigned dst_row_step = subgroup_size / dst_cp;
   const unsigned src_cp = (unsigned)src_info->tile.cols / src_packing;
   const unsigned src_row_step = subgroup_size / src_cp;
   assert(subgroup_size % dst_cp == 0 && subgroup_size % src_cp == 0);

   nir_def *dst_lane_row = nir_udiv_imm(b, invocation, dst_cp);
   nir_def *dst_packed_col = nir_umod_imm(b, invocation, dst_cp);

   for (unsigned dst_t_r = 0; dst_t_r < dst_info->num_row_tiles; dst_t_r++) {
   for (unsigned dst_t_c = 0; dst_t_c < dst_info->num_col_tiles; dst_t_c++) {
      const unsigned dst_t = tile_slice_index(dst_info, dst_t_r, dst_t_c);
      const unsigned dst_tile_base_row = dst_t_r * dst_info->tile.rows;
      const unsigned dst_tile_base_col = dst_t_c * dst_info->tile.cols;

      /* Each destination tile covers a disjoint 2x2 block of source tiles. */
      nir_def *src_block[4];
      for (unsigned i = 0; i < 4; i++) {
         const unsigned t = tile_slice_index(src_info,
                                             2 * dst_t_r + i / 2,
                                             2 * dst_t_c + i % 2);
         src_block[i] =
            nir_load_deref(b, build_tile_array_deref(b, state, src_slice, t));
      }

      nir_def *dst_components_arr[NIR_MAX_VEC_COMPONENTS] = {};

      for (unsigned dst_comp = 0; dst_comp < dst_components; dst_comp++) {
         nir_def *packed_elems[INTEL_CMAT_MAX_PACKING_FACTOR] = {};

         for (unsigned dst_elem = 0; dst_elem < dst_packing; dst_elem++) {
            nir_def *matrix_row =
               nir_iadd_imm(b, dst_lane_row,
                            dst_comp * dst_row_step + dst_tile_base_row);
            nir_def *matrix_col =
               nir_iadd_imm(b,
                            nir_imul_imm(b, dst_packed_col, dst_packing),
                            dst_elem + dst_tile_base_col);

            nir_def *combined = NULL;
            for (unsigned dr = 0; dr < 2; dr++) {
               for (unsigned dc = 0; dc < 2; dc++) {
                  nir_def *src_row =
                     nir_iadd_imm(b,
                                  nir_imul_imm(b, matrix_row, 2), dr);
                  nir_def *src_col =
                     nir_iadd_imm(b,
                                  nir_imul_imm(b, matrix_col, 2), dc);

                  nir_def *src_tile_r =
                     nir_udiv_imm(b, src_row, src_info->tile.rows);
                  nir_def *src_tile_c =
                     nir_udiv_imm(b, src_col, src_info->tile.cols);
                  nir_def *src_in_row =
                     nir_umod_imm(b, src_row, src_info->tile.rows);
                  nir_def *src_in_col =
                     nir_umod_imm(b, src_col, src_info->tile.cols);

                  nir_def *src_packed_col =
                     nir_udiv_imm(b, src_in_col, src_packing);
                  nir_def *src_elem_def =
                     nir_umod_imm(b, src_in_col, src_packing);
                  nir_def *src_comp_def =
                     nir_udiv_imm(b, src_in_row, src_row_step);
                  nir_def *src_lane_row =
                     nir_umod_imm(b, src_in_row, src_row_step);
                  nir_def *src_lane_def =
                     nir_iadd(b,
                              nir_imul_imm(b, src_lane_row, src_cp),
                              src_packed_col);
                  nir_def *byte_off = nir_u2u16(b, nir_ishl_imm(b,
                     nir_iadd(b, src_lane_def,
                              nir_imul_imm(b, src_comp_def, subgroup_size)), 2));

                  nir_def *dword = NULL;
                  for (unsigned i = 0; i < 4; i++) {
                     const unsigned tr = 2 * dst_t_r + i / 2;
                     const unsigned tc = 2 * dst_t_c + i % 2;
                     nir_def *picked =
                        nir_shuffle_intel(b, src_block[i], byte_off);

                     if (i == 0) {
                        dword = picked;
                     } else {
                        nir_def *pred =
                           nir_iand(b,
                                    nir_ieq_imm(b, src_tile_r, tr),
                                    nir_ieq_imm(b, src_tile_c, tc));
                        dword = nir_bcsel(b, pred, picked, dword);
                     }
                  }

                  nir_def *value = dword;
                  if (src_packing > 1) {
                     nir_def *unpacked = nir_unpack_bits(b, dword, src_bits);
                     value = nir_vector_extract(b, unpacked, src_elem_def);
                  }

                  if (combined == NULL)
                     combined = value;
                  else
                     combined = call_combine(b, fnptr, tmp_deref, combined, value);
               }
            }

            packed_elems[dst_elem] = combined;
         }

         if (dst_packing > 1) {
            dst_components_arr[dst_comp] =
               nir_pack_bits(b, nir_vec(b, packed_elems, dst_packing),
                             dst_packing * dst_bits);
         } else {
            dst_components_arr[dst_comp] = packed_elems[0];
         }
      }

      nir_def *dst_vec = nir_vec(b, dst_components_arr, dst_components);
      nir_deref_instr *dt = build_tile_array_deref(b, state, dst_slice, dst_t);
      nir_store_deref(b, dt, dst_vec,
                      nir_component_mask(dst_components));
   }
   }
}

static void
lower_cmat_reduce(nir_builder *b, nir_cmat_call_instr *call,
                  struct lower_cmat_state *state)
{
   nir_deref_instr *dst_slice = nir_src_as_deref(call->params[0]);
   nir_deref_instr *src_slice = nir_src_as_deref(call->params[1]);
   const slice_info *dst_info = get_slice_info(state, dst_slice);
   const slice_info *src_info = get_slice_info(state, src_slice);
   const nir_cmat_reduce reduce = nir_cmat_call_reduce_flags(call);
   nir_function *fnptr = call->callee;

   /* Only Accumulator reductions are supported in the spec. */
   assert(src_info->tile.use == GLSL_CMAT_USE_ACCUMULATOR);
   assert(dst_info->tile.use == GLSL_CMAT_USE_ACCUMULATOR);
   assert(cmat_descriptions_are_equal(dst_info->tile, src_info->tile));

   nir_deref_instr *tmp_deref = nir_build_deref_var(
      b, nir_local_variable_create(b->impl,
                                   glsl_get_bare_type(fnptr->params[0].type),
                                   "reduce_tmp"));

   if (reduce & NIR_CMAT_REDUCE_2X2) {
      assert(reduce == NIR_CMAT_REDUCE_2X2);
      lower_cmat_reduce_2x2_inline(b, state, dst_info, src_info,
                                   fnptr, tmp_deref, dst_slice, src_slice);
      return;
   }

   const unsigned src_row_tiles = src_info->num_row_tiles;
   const unsigned src_col_tiles = src_info->num_col_tiles;
   const unsigned dst_row_tiles = dst_info->num_row_tiles;
   const unsigned dst_col_tiles = dst_info->num_col_tiles;

   const unsigned src_num_tiles = src_row_tiles * src_col_tiles;
   nir_def **reduced = ralloc_array(state->temp_ctx, nir_def *, src_num_tiles);

   for (unsigned t = 0; t < src_num_tiles; t++) {
      nir_deref_instr *st = build_tile_array_deref(b, state, src_slice, t);
      nir_def *src_tile_vec = nir_load_deref(b, st);
      reduced[t] = reduce_single_tile(b, state, src_info, reduce, fnptr,
                                      tmp_deref, src_tile_vec);
   }

   const bool combine_rows = (reduce & NIR_CMAT_REDUCE_COLUMN) != 0;
   const bool combine_cols = (reduce & NIR_CMAT_REDUCE_ROW) != 0;
   assert(combine_rows || dst_row_tiles == src_row_tiles);
   assert(combine_cols || dst_col_tiles == src_col_tiles);
   const unsigned combined_row_tiles = combine_rows ? 1 : src_row_tiles;
   const unsigned combined_col_tiles = combine_cols ? 1 : src_col_tiles;

   /* Combine partial reductions across the reduced tile dimension(s), then
    * replicate the combined result to every destination tile.
    */
   for (unsigned dr = 0; dr < combined_row_tiles; dr++) {
      for (unsigned dc = 0; dc < combined_col_tiles; dc++) {
         const unsigned src_r_start = combine_rows ? 0 : dr;
         const unsigned src_r_end   = combine_rows ? src_row_tiles : dr + 1;
         const unsigned src_c_start = combine_cols ? 0 : dc;
         const unsigned src_c_end   = combine_cols ? src_col_tiles : dc + 1;

         nir_def *acc = NULL;
         for (unsigned sr = src_r_start; sr < src_r_end; sr++) {
            for (unsigned sc = src_c_start; sc < src_c_end; sc++) {
               const unsigned t = sr * src_col_tiles + sc;
               if (acc == NULL)
                  acc = reduced[t];
               else
                  acc = combine_tiles(b, src_info, reduce, fnptr, tmp_deref,
                                      acc, reduced[t]);
            }
         }

         /* The result replaces the first partial tile in this range. */
         reduced[dr * src_col_tiles + dc] = acc;
      }
   }

   for (unsigned dr = 0; dr < dst_row_tiles; dr++) {
      for (unsigned dc = 0; dc < dst_col_tiles; dc++) {
         const unsigned sr = combine_rows ? 0 : dr;
         const unsigned sc = combine_cols ? 0 : dc;
         nir_def *acc = reduced[sr * src_col_tiles + sc];
         const unsigned dst_t = dr * dst_col_tiles + dc;
         nir_deref_instr *dt = build_tile_array_deref(b, state, dst_slice, dst_t);
         nir_store_deref(b, dt, acc, nir_component_mask(acc->num_components));
      }
   }
}

/* Return the logical matrix coordinate represented by one packed element of
 * one slice component for this subgroup invocation.  tile_index follows the
 * same row-major tile order used by cmat insert/extract.
 */
static nir_def *
build_cmat_element_coordinate(nir_builder *b,
                              struct lower_cmat_state *state,
                              const slice_info *info,
                              nir_def *invocation,
                              nir_def *tile_index,
                              nir_def *component,
                              nir_def *packed_element)
{
   const struct glsl_cmat_description desc = info->tile;
   const unsigned packing_factor = info->packing_factor;
   const unsigned packed_cols = desc.use == GLSL_CMAT_USE_B
      ? desc.cols : desc.cols / packing_factor;

   assert(state->subgroup_size % packed_cols == 0);
   const unsigned row_step = state->subgroup_size / packed_cols;

   nir_def *row = nir_iadd(b,
      nir_udiv_imm(b, invocation, packed_cols),
      nir_imul_imm(b, component, row_step));
   nir_def *col = nir_umod_imm(b, invocation, packed_cols);

   if (desc.use == GLSL_CMAT_USE_B) {
      row = nir_iadd(b, nir_imul_imm(b, row, packing_factor),
                     packed_element);
   } else {
      col = nir_iadd(b, nir_imul_imm(b, col, packing_factor),
                     packed_element);
   }

   nir_def *tile_row = nir_udiv_imm(b, tile_index, info->num_col_tiles);
   nir_def *tile_col = nir_umod_imm(b, tile_index, info->num_col_tiles);
   row = nir_iadd(b, row, nir_imul_imm(b, tile_row, desc.rows));
   col = nir_iadd(b, col, nir_imul_imm(b, tile_col, desc.cols));

   nir_def *coords[2] = { row, col };
   return nir_vec(b, coords, ARRAY_SIZE(coords));
}

static void
lower_cmat_per_element_op(nir_builder *b, nir_cmat_call_instr *call,
                          struct lower_cmat_state *state)
{
   nir_deref_instr *dst_slice = nir_src_as_deref(call->params[0]);
   nir_deref_instr *src_slice = nir_src_as_deref(call->params[3]);
   const slice_info *dst_info = get_slice_info(state, dst_slice);
   const slice_info *src_info = get_slice_info(state, src_slice);
   assert(cmat_descriptions_are_equal(dst_info->full, src_info->full));

   nir_def *row_offset = call->params[1].ssa;
   nir_def *col_offset = call->params[2].ssa;

   struct extra_param {
      nir_def *def;
      const slice_info *slice_info;
   };

   const unsigned extra_params_count = call->num_params - 4;
   struct extra_param *extra_params =
      rzalloc_array(state->temp_ctx, struct extra_param, extra_params_count);

   for (unsigned p = 0; p < extra_params_count; p++) {
      const nir_src param_src = call->params[4 + p];
      struct extra_param *extra = &extra_params[p];
      extra->def = param_src.ssa;

      nir_deref_instr *deref = nir_src_as_deref(param_src);
      if (deref) {
         nir_variable *var = nir_deref_instr_get_variable(deref);
         struct hash_entry *entry =
            _mesa_hash_table_search(state->slice_var_to_slice_info, var);
         if (entry) {
            extra->slice_info = entry->data;
            assert(cmat_descriptions_are_equal(src_info->full,
                                               extra->slice_info->full));
         }
      }
   }

   const struct glsl_cmat_description desc = dst_info->tile;
   const unsigned bits = glsl_base_type_bit_size(desc.element_type);
   const unsigned num_components = glsl_get_vector_elements(dst_info->type);
   const unsigned packing_factor = dst_info->packing_factor;

   nir_def *invocation = nir_load_subgroup_invocation(b);

   nir_deref_instr *elem_deref =
      nir_build_deref_var(b, nir_local_variable_create(b->impl, glsl_scalar_type(desc.element_type),
                                                       "cmat_per_element_tmp"));

   for (unsigned mi = 0; mi < dst_info->num_row_tiles; mi++) {
   for (unsigned ni = 0; ni < dst_info->num_col_tiles; ni++) {
      const unsigned tile_idx = tile_slice_index(dst_info, mi, ni);

      nir_deref_instr *dst_tile = build_tile_array_deref(b, state, dst_slice, tile_idx);
      nir_deref_instr *src_tile = build_tile_array_deref(b, state, src_slice, tile_idx);

      nir_def *src = nir_load_deref(b, src_tile);

      nir_deref_instr *result_deref =
         nir_build_deref_var(b, nir_local_variable_create(b->impl, dst_info->type,
                                                          "cmat_per_element_result"));
      nir_store_deref(b, result_deref,
                      nir_undef(b, num_components, glsl_get_bit_size(dst_info->type)),
                      nir_component_mask(num_components));

      nir_deref_instr *iter_deref =
         nir_build_deref_var(b, nir_local_variable_create(b->impl, glsl_uint_type(),
                                                          "cmat_per_element_iter"));
      nir_store_deref(b, iter_deref, nir_imm_int(b, 0), 0x1);

      nir_loop *loop = nir_push_loop(b);
      {
         nir_def *iter = nir_load_deref(b, iter_deref);
         nir_break_if(b, nir_uge_imm(b, iter, num_components));

         nir_def *packed = nir_vector_extract(b, src, iter);
         nir_def *unpacked = packing_factor > 1 ? nir_unpack_bits(b, packed, bits) : packed;
         nir_def *vals[INTEL_CMAT_MAX_PACKING_FACTOR] = {0};

         for (unsigned j = 0; j < packing_factor; j++) {
            nir_def *coord = build_cmat_element_coordinate(
               b, state, dst_info, invocation, nir_imm_int(b, tile_idx), iter,
               nir_imm_int(b, j));
            nir_def *row_val = nir_iadd(b, nir_channel(b, coord, 0),
                                        row_offset);
            nir_def *col_val = nir_iadd(b, nir_channel(b, coord, 1),
                                        col_offset);

            nir_def *src_elem = packing_factor > 1 ? nir_channel(b, unpacked, j) : unpacked;

            nir_call_instr *new_call = nir_call_instr_create(b->shader, call->callee);
            new_call->params[0] = nir_src_for_ssa(&elem_deref->def);
            new_call->params[1] = nir_src_for_ssa(row_val);
            new_call->params[2] = nir_src_for_ssa(col_val);
            new_call->params[3] = nir_src_for_ssa(src_elem);

            for (unsigned p = 0; p < extra_params_count; p++) {
               nir_def *def = extra_params[p].def;

               /* Any additional cooperative matrix operands have the corresponding
                * matrix element passed to the function.  Their per-tile slice is
                * loaded for this tile_idx.
                */
               const slice_info *einfo = extra_params[p].slice_info;
               if (einfo) {
                  nir_deref_instr *extra_deref =
                     nir_src_as_deref(call->params[4 + p]);
                  nir_deref_instr *extra_tile =
                     build_tile_array_deref(b, state, extra_deref, tile_idx);
                  def = nir_load_deref(b, extra_tile);
                  def = nir_vector_extract(b, def, iter);
                  if (einfo->packing_factor > 1) {
                     const unsigned param_bit_size =
                        glsl_base_type_bit_size(einfo->tile.element_type);
                     def = nir_channel(b, nir_unpack_bits(b, def, param_bit_size), j);
                  }
               }

               new_call->params[4 + p] = nir_src_for_ssa(def);
            }

            nir_builder_instr_insert(b, &new_call->instr);
            vals[j] = nir_load_deref(b, elem_deref);
         }

         packed =
            packing_factor > 1 ? nir_pack_bits(b, nir_vec(b, vals, packing_factor),
                                               packing_factor * bits)
                               : vals[0];
         nir_def *new_vec = nir_vector_insert(b, nir_load_deref(b, result_deref),
                                              packed, iter);
         nir_store_deref(b, result_deref, new_vec, nir_component_mask(num_components));

         nir_store_deref(b, iter_deref, nir_iadd_imm(b, iter, 1), 0x1);
      }
      nir_pop_loop(b, loop);

      nir_store_deref(b, dst_tile, nir_load_deref(b, result_deref),
                      nir_component_mask(num_components));
   }
   }
}

static nir_deref_instr *
lower_cmat_deref(nir_builder *b, nir_deref_instr *deref,
                 struct lower_cmat_state *state)
{
   nir_deref_instr *parent = nir_deref_instr_parent(deref);
   if (parent) {
      assert(deref->deref_type == nir_deref_type_array);
      parent = lower_cmat_deref(b, parent, state);
      return nir_build_deref_array(b, parent, deref->arr.index.ssa);
   } else {
      assert(deref->deref_type == nir_deref_type_var);
      assert(deref->var);
      assert(glsl_type_is_cmat(glsl_without_array(deref->var->type)));

      struct hash_entry *entry = _mesa_hash_table_search(state->mat_var_to_slice_info, deref->var);
      assert(entry);
      const slice_info *info = entry->data;
      return nir_build_deref_var(b, info->tile_vars[0]);
   }
}

#define INTEL_CMAT_MAX_COPY_CHAIN 16

static bool
instr_references_cmat_vars(nir_instr *instr,
                           nir_variable **vars, unsigned num_vars);

static nir_intrinsic_instr *
find_following_cmat_store(struct lower_cmat_state *state,
                          nir_intrinsic_instr *muladd,
                          nir_deref_instr *dst_slice,
                          nir_intrinsic_instr **copies_out,
                          unsigned *num_copies_out);

static bool can_clone_instr_for_cmat_fusion(nir_instr *instr);

struct cmat_remat_preflight {
   struct hash_table *seen;
};

static bool
can_rematerialize_def_for_cmat_fusion(struct cmat_remat_preflight *state,
                                      nir_def *def);

static bool
can_rematerialize_src_for_cmat_fusion(nir_src *src, void *data)
{
   return !src->ssa ||
          can_rematerialize_def_for_cmat_fusion(data, src->ssa);
}

static bool
can_rematerialize_def_for_cmat_fusion(struct cmat_remat_preflight *state,
                                      nir_def *def)
{
   if (_mesa_hash_table_search(state->seen, def))
      return true;

   nir_instr *instr = nir_def_instr(def);
   if (!can_clone_instr_for_cmat_fusion(instr))
      return false;

   _mesa_hash_table_insert(state->seen, def, (void *)1);
   return nir_foreach_src(instr, can_rematerialize_src_for_cmat_fusion, state);
}

static bool
cmat_load_store_proven_nonalias(nir_shader *shader,
                                nir_intrinsic_instr *load,
                                nir_intrinsic_instr *store)
{
   nir_deref_instr *load_ptr = nir_src_as_deref(load->src[1]);
   nir_deref_instr *store_ptr = nir_src_as_deref(store->src[0]);

   /* Distinct address spaces (e.g. shared memory vs SSBO/global) cannot alias. */
   if (!nir_modes_may_alias(load_ptr->modes, store_ptr->modes))
      return true;

   if (!nir_deref_mode_is(load_ptr, nir_var_mem_ssbo) ||
       !nir_deref_mode_is(store_ptr, nir_var_mem_ssbo))
      return false;

   nir_binding load_res = nir_chase_binding(load->src[1]);
   nir_binding store_res = nir_chase_binding(store->src[0]);
   if (!load_res.success || !store_res.success)
      return false;

   bool different_bindings = load_res.num_indices != store_res.num_indices ||
                             load_res.desc_set != store_res.desc_set ||
                             load_res.binding != store_res.binding;
   for (unsigned i = 0; !different_bindings && i < load_res.num_indices; i++) {
      if (nir_src_is_const(load_res.indices[i]) &&
          nir_src_is_const(store_res.indices[i]) &&
          nir_src_as_uint(load_res.indices[i]) !=
             nir_src_as_uint(store_res.indices[i]))
         different_bindings = true;
   }
   if (!different_bindings)
      return false;

   nir_variable *load_var = nir_get_binding_variable(shader, load_res);
   nir_variable *store_var = nir_get_binding_variable(shader, store_res);
   unsigned load_access =
      nir_intrinsic_access(load) | (load_var ? load_var->data.access : 0);
   unsigned store_access =
      nir_intrinsic_access(store) | (store_var ? store_var->data.access : 0);
   return ((load_access | store_access) & ACCESS_RESTRICT) != 0;
}

struct cmat_operand_load_chain {
   nir_intrinsic_instr *load;
   nir_intrinsic_instr *copies[8];
   unsigned num_copies;
   nir_variable *vars[9];
   unsigned num_vars;
};

static bool
cmat_block_is_in_loop(nir_block *block)
{
   for (nir_cf_node *parent = block->cf_node.parent;
        parent && parent->type != nir_cf_node_function;
        parent = parent->parent) {
      if (parent->type == nir_cf_node_loop)
         return true;
   }

   return false;
}

static bool
cmat_bitcast_layout_compatible(struct lower_cmat_state *state,
                               nir_variable *dst_var, nir_variable *src_var)
{
   struct hash_entry *dst_entry =
      _mesa_hash_table_search(state->mat_var_to_slice_info, dst_var);
   struct hash_entry *src_entry =
      _mesa_hash_table_search(state->mat_var_to_slice_info, src_var);
   if (!dst_entry || !src_entry)
      return false;

   const slice_info *dst_info = dst_entry->data;
   const slice_info *src_info = src_entry->data;
   return dst_info->tile.use == src_info->tile.use &&
          dst_info->tile.rows == src_info->tile.rows &&
          dst_info->tile.cols == src_info->tile.cols &&
          dst_info->full.rows == src_info->full.rows &&
          dst_info->full.cols == src_info->full.cols &&
          dst_info->packing_factor == src_info->packing_factor &&
          glsl_base_type_get_bit_size(dst_info->tile.element_type) ==
             glsl_base_type_get_bit_size(src_info->tile.element_type);
}

static bool
find_unique_cmat_operand_load(struct lower_cmat_state *state,
                              nir_intrinsic_instr *muladd,
                              nir_deref_instr *operand,
                              struct cmat_operand_load_chain *chain)
{
   nir_block *block = muladd->instr.block;
   if (cmat_block_is_in_loop(block))
      return false;

   memset(chain, 0, sizeof(*chain));
   nir_deref_instr *current = operand;
   nir_variable *operand_var = nir_deref_instr_get_variable(current);
   if (!operand_var || operand_var->data.mode != nir_var_function_temp)
      return false;
   chain->vars[chain->num_vars++] = operand_var;

   for (nir_instr *scan = nir_instr_prev(&muladd->instr); scan;
        scan = nir_instr_prev(scan)) {
      if (scan->type == nir_instr_type_call)
         return false;

      const bool references_chain =
         instr_references_cmat_vars(scan, chain->vars, chain->num_vars);
      if (!references_chain) {
         if (scan->type == nir_instr_type_cmat_call)
            return false;
         if (scan->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *other = nir_instr_as_intrinsic(scan);
            const bool harmless_cmat_local =
               (other->intrinsic == nir_intrinsic_cmat_load &&
                !(nir_intrinsic_access(other) & ACCESS_VOLATILE)) ||
               other->intrinsic == nir_intrinsic_cmat_construct ||
               other->intrinsic == nir_intrinsic_cmat_copy ||
               other->intrinsic == nir_intrinsic_cmat_bitcast;
            if (!harmless_cmat_local && !nir_intrinsic_can_reorder(other))
               return false;
         }
         continue;
      }

      if (scan->type != nir_instr_type_intrinsic)
         return false;

      nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(scan);
      if (intrin->intrinsic == nir_intrinsic_cmat_copy ||
          intrin->intrinsic == nir_intrinsic_cmat_bitcast) {
         if (chain->num_copies >= ARRAY_SIZE(chain->copies))
            return false;

         nir_deref_instr *dst = nir_src_as_deref(intrin->src[0]);
         nir_deref_instr *src = nir_src_as_deref(intrin->src[1]);
         if (!(nir_compare_derefs(dst, current) & nir_derefs_equal_bit))
            return false;

         nir_variable *dst_var = nir_deref_instr_get_variable(dst);
         nir_variable *src_var = nir_deref_instr_get_variable(src);
         if (!dst_var || !src_var ||
             src_var->data.mode != nir_var_function_temp)
            return false;
         if (intrin->intrinsic == nir_intrinsic_cmat_bitcast &&
             !cmat_bitcast_layout_compatible(state, dst_var, src_var))
            return false;
         for (unsigned i = 0; i < chain->num_vars; i++) {
            if (chain->vars[i] == src_var)
               return false;
         }

         chain->copies[chain->num_copies++] = intrin;
         chain->vars[chain->num_vars++] = src_var;
         current = src;
         continue;
      }

      if (intrin->intrinsic != nir_intrinsic_cmat_load)
         return false;

      nir_deref_instr *dst = nir_src_as_deref(intrin->src[0]);
      if (!(nir_compare_derefs(dst, current) & nir_derefs_equal_bit) ||
          nir_intrinsic_matrix_layout(intrin) !=
             GLSL_MATRIX_LAYOUT_ROW_MAJOR)
         return false;

      chain->load = intrin;
      break;
   }

   if (!chain->load)
      return false;

   /* Variables discovered while walking backward may have uses that were
    * already passed before they entered the tracked set.  Recheck the entire
    * interval with the complete chain and allow only its recorded copies.
    */
   for (nir_instr *scan = nir_instr_next(&chain->load->instr);
        scan && scan != &muladd->instr; scan = nir_instr_next(scan)) {
      bool recorded_copy = false;
      for (unsigned i = 0; i < chain->num_copies; i++) {
         if (scan == &chain->copies[i]->instr) {
            recorded_copy = true;
            break;
         }
      }
      if (!recorded_copy &&
          instr_references_cmat_vars(scan, chain->vars, chain->num_vars))
         return false;
   }

   /* Skipping the load and copy chain is only valid if the muladd is their
    * unique terminal use.  Reject later same-block references and any
    * cross-block reference rather than attempting reaching-definition and
    * control-flow analysis here.
    */
   for (nir_instr *scan = nir_instr_next(&muladd->instr); scan;
        scan = nir_instr_next(scan)) {
      if (instr_references_cmat_vars(scan, chain->vars, chain->num_vars))
         return false;
   }

   nir_function_impl *impl = nir_cf_node_get_function(&block->cf_node);
   nir_foreach_block(other_block, impl) {
      if (other_block == block)
         continue;

      nir_foreach_instr(instr, other_block) {
         if (instr_references_cmat_vars(instr, chain->vars, chain->num_vars))
            return false;
      }
   }

   return true;
}

static const struct cmat_matmul_split_params cmat_matmul_eager_params = {
   .block_m = 1,
   .block_n = 1,
};

static const struct cmat_matmul_split_params cmat_matmul_stream_params = {
   .block_m = 1,
   .block_n = 1,
   .deferred_inputs = true,
   .k_loop = true,
};

struct cmat_pressure {
   unsigned *sizes;
   struct u_sparse_bitset live;
   uint64_t bytes;
   nir_instr *cursor;
};

static unsigned *
cmat_def_sizes(struct lower_cmat_state *state, nir_function_impl *impl)
{
   nir_metadata_require(impl, nir_metadata_block_index |
                              nir_metadata_live_defs | nir_metadata_divergence);

   unsigned *sizes = rzalloc_array(state->temp_ctx, unsigned, impl->ssa_alloc);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         nir_def *def = nir_instr_def(instr);
         if (!def || instr->type == nir_instr_type_deref ||
             instr->type == nir_instr_type_load_const)
            continue;

         unsigned bits = def->num_components * def->bit_size;
         unsigned lanes = def->divergent ? state->subgroup_size : 1;
         sizes[def->index] = 4 * DIV_ROUND_UP(bits, 32) * lanes;
      }
   }
   return sizes;
}

static bool
cmat_set_src_live(nir_src *src, void *data)
{
   struct cmat_pressure *pressure = data;
   unsigned i = src->ssa->index;
   if (!nir_src_is_undef(*src) && !u_sparse_bitset_test(&pressure->live, i)) {
      u_sparse_bitset_set(&pressure->live, i);
      pressure->bytes += pressure->sizes[i];
   }
   return true;
}

/* Visit muladds in reverse order so we only walk each block once. */
static uint64_t
cmat_live_bytes_after(struct lower_cmat_state *state,
                      struct cmat_pressure *pressure, nir_instr *instr)
{
   if (!pressure->cursor) {
      nir_block *block = instr->block;
      pressure->cursor = nir_block_last_instr(block);
      u_sparse_bitset_dup_with_ctx(&pressure->live, &block->live_out,
                                   state->temp_ctx);
      pressure->bytes = 0;
      U_SPARSE_BITSET_FOREACH_SET(&pressure->live, i)
         pressure->bytes += pressure->sizes[i];

      nir_if *following_if = nir_block_get_following_if(block);
      if (following_if)
         cmat_set_src_live(&following_if->condition, pressure);
   }

   while (pressure->cursor != instr) {
      nir_def *def = nir_instr_def(pressure->cursor);
      if (def && u_sparse_bitset_test(&pressure->live, def->index)) {
         u_sparse_bitset_clear(&pressure->live, def->index);
         pressure->bytes -= pressure->sizes[def->index];
      }
      nir_foreach_src(pressure->cursor, cmat_set_src_live, pressure);
      pressure->cursor = nir_instr_prev(pressure->cursor);
   }

   return pressure->bytes;
}

static struct cmat_matmul_split_params
choose_cmat_matmul_split_params(struct lower_cmat_state *state,
                                const slice_info *a, const slice_info *b,
                                const slice_info *dst, uint64_t extra)
{
   const unsigned num_m = dst->num_row_tiles;
   const unsigned num_n = dst->num_col_tiles;
   const uint64_t temporary_bytes = 24 * state->devinfo->grf_size;
   const uint64_t reserve = temporary_bytes + extra;
   const uint64_t budget = 128 * state->devinfo->grf_size;
   const uint64_t full_a_bytes = cmat_storage_bytes(a->full);
   const uint64_t full_b_bytes = cmat_storage_bytes(b->full);

   /* With one M tile, small B operands benefit from straight-line loads. */
   if ((num_m == 1 && full_b_bytes <= 2 * budget &&
        extra <= budget / 4) ||
       full_a_bytes + full_b_bytes + reserve <= budget) {
      return cmat_matmul_eager_params;
   }

   const uint64_t a_bytes = cmat_storage_bytes(a->tile);
   const uint64_t b_bytes = cmat_storage_bytes(b->tile);
   const uint64_t c_bytes = (uint64_t)dst->tile.rows * dst->tile.cols *
      MAX2(glsl_base_type_get_bit_size(dst->tile.element_type), 32) / 8;
   struct cmat_matmul_split_params params = cmat_matmul_stream_params;
   params.k_loop = a->num_col_tiles > 1;
   uint64_t best_cost = UINT64_MAX;

   /* Keep the current block's accumulators and A/B tiles resident.  Other
    * live SSA values are not used inside the K loop, so charge for one
    * spill/reload instead of reserving registers for them across the loop.
    */
   for (unsigned tiles = 1; tiles <= 16; tiles *= 2) {
   for (unsigned m = 1; m <= tiles; m *= 2) {
      const unsigned bm = MIN2(m, num_m);
      const unsigned bn = MIN2(tiles / m, num_n);
      const uint64_t working = c_bytes * bm * bn + a_bytes * bm + b_bytes * bn;
      if (working + temporary_bytes > budget)
         continue;
      const uint64_t spilled = working + reserve > budget ?
         working + reserve - budget : 0;
      /* B's sub-dword loads expand to dwords; A is loaded packed. */
      const uint64_t cost = full_a_bytes * DIV_ROUND_UP(num_n, bn) +
                            full_b_bytes * b->packing_factor *
                               DIV_ROUND_UP(num_m, bm) +
                            2 * spilled;
      if (cost < best_cost) {
         best_cost = cost;
         params.block_m = bm;
         params.block_n = bn;
      }
   }
   }

   return params;
}

static void
prepare_cmat_matmul_fusion(nir_shader *shader, struct lower_cmat_state *state)
{
   nir_foreach_function_impl(impl, shader) {
      struct cmat_pressure pressure = {0};
      nir_foreach_block(block, impl) {
         pressure.cursor = NULL;
         nir_foreach_instr_reverse(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_cmat_muladd)
               continue;

            nir_deref_instr *operands[] = {
               nir_src_as_deref(intrin->src[1]),
               nir_src_as_deref(intrin->src[2]),
            };
            nir_variable *vars[] = {
               nir_deref_instr_get_variable(operands[0]),
               nir_deref_instr_get_variable(operands[1]),
            };

            nir_variable *dst_var = nir_deref_instr_get_variable(
               nir_src_as_deref(intrin->src[0]));
            if (!vars[0] || !vars[1] || !dst_var)
               continue;

            struct hash_entry *a_info_entry =
               _mesa_hash_table_search(state->mat_var_to_slice_info, vars[0]);
            struct hash_entry *b_info_entry =
               _mesa_hash_table_search(state->mat_var_to_slice_info, vars[1]);
            struct hash_entry *dst_info_entry =
               _mesa_hash_table_search(state->mat_var_to_slice_info, dst_var);
            if (!a_info_entry || !b_info_entry || !dst_info_entry)
               continue;

            const slice_info *a_info = a_info_entry->data;
            const slice_info *b_info = b_info_entry->data;
            const slice_info *dst_info = dst_info_entry->data;

            /* Both streamed and straight-line matmul store fusion require a
             * terminal following store with rematerializable address/stride.
             */
            nir_intrinsic_instr *store_copies[INTEL_CMAT_MAX_COPY_CHAIN];
            unsigned num_store_copies;
            nir_intrinsic_instr *store =
               find_following_cmat_store(
                  state, intrin, nir_src_as_deref(intrin->src[0]),
                  store_copies, &num_store_copies);
            if (!store)
               continue;

            struct cmat_remat_preflight preflight = {
               .seen = _mesa_pointer_hash_table_create(state->temp_ctx),
            };
            nir_deref_instr *store_pointer =
               nir_src_as_deref(store->src[0]);
            if (!can_rematerialize_def_for_cmat_fusion(
                   &preflight, &store_pointer->def) ||
                !can_rematerialize_def_for_cmat_fusion(
                   &preflight, store->src[2].ssa))
               continue;

            struct cmat_matmul_split_params params = cmat_matmul_eager_params;
            if (dst_info->num_row_tiles * dst_info->num_col_tiles > 1 ||
                a_info->num_col_tiles > 1) {
               if (!pressure.sizes)
                  pressure.sizes = cmat_def_sizes(state, impl);
               const uint64_t extra =
                  cmat_live_bytes_after(state, &pressure, instr);
               params = choose_cmat_matmul_split_params(
                  state, a_info, b_info, dst_info, extra);
            }

            /* The blocked path stores each completed output tile before
             * loading operands for the next tile, and may reload A for each N
             * tile and B for each M tile.  Require unique non-volatile operand
             * loads whose pointers are proven not to alias the store
             * (typically through a Restrict decoration).
             */
            bool use_deferred = params.deferred_inputs;
            struct cmat_operand_load_chain chains[ARRAY_SIZE(operands)];
            if (use_deferred) {
               for (unsigned i = 0; i < ARRAY_SIZE(operands); i++) {
                  if (!find_unique_cmat_operand_load(state, intrin, operands[i],
                                                     &chains[i]) ||
                      (nir_intrinsic_access(chains[i].load) & ACCESS_VOLATILE) ||
                      !cmat_load_store_proven_nonalias(shader, chains[i].load,
                                                       store)) {
                     use_deferred = false;
                     break;
                  }
               }
            }

            struct cmat_matmul_fusion *fusion =
               rzalloc(state->temp_ctx, struct cmat_matmul_fusion);
            fusion->params = use_deferred ? params : cmat_matmul_eager_params;
            fusion->store = store;

            assert(!_mesa_set_search(state->instrs_to_delete, &store->instr));
            _mesa_set_add(state->instrs_to_delete, &store->instr);
            for (unsigned c = 0; c < num_store_copies; c++)
               _mesa_set_add(state->instrs_to_delete, &store_copies[c]->instr);

            if (use_deferred) {
               for (unsigned i = 0; i < ARRAY_SIZE(operands); i++) {
                  assert(!_mesa_set_search(state->instrs_to_delete,
                                           &chains[i].load->instr));
                  _mesa_set_add(state->instrs_to_delete,
                                &chains[i].load->instr);
                  for (unsigned c = 0; c < chains[i].num_copies; c++) {
                     _mesa_set_add(state->instrs_to_delete,
                                   &chains[i].copies[c]->instr);
                  }
               }
               fusion->a_load = chains[0].load;
               fusion->b_load = chains[1].load;
            }

            _mesa_hash_table_insert(state->matmul_fusions, intrin, fusion);
         }
         if (pressure.cursor)
            u_sparse_bitset_free(&pressure.live);
      }
      ralloc_free(pressure.sizes);
   }
}

static nir_def *clone_def_for_cmat_fusion(struct cmat_clone_def_state *state,
                                          nir_def *def);

static bool
clone_src_for_cmat_fusion(nir_src *src, void *data)
{
   if (src->ssa)
      clone_def_for_cmat_fusion(data, src->ssa);

   return true;
}

static bool
can_clone_instr_for_cmat_fusion(nir_instr *instr)
{
   if (lower_cmat_filter(instr, NULL))
      return false;

   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
   case nir_instr_type_alu:
   case nir_instr_type_deref:
      return true;
   case nir_instr_type_intrinsic:
      return nir_instr_can_speculate(instr);
   default:
      return false;
   }
}

static nir_def *
clone_def_for_cmat_fusion(struct cmat_clone_def_state *state, nir_def *def)
{
   struct hash_entry *entry = _mesa_hash_table_search(state->remap, def);
   if (entry)
      return entry->data;

   nir_instr *instr = nir_def_instr(def);

   /* Callers must check with can_rematerialize_def_for_cmat_fusion() first. */
   assert(can_clone_instr_for_cmat_fusion(instr));

   nir_foreach_src(instr, clone_src_for_cmat_fusion, state);

   nir_instr *clone = nir_instr_clone_deep(state->b->shader, instr,
                                           state->remap);
   nir_builder_instr_insert(state->b, clone);

   return nir_instr_def(clone);
}

struct cmat_var_reference_state {
   nir_variable **vars;
   unsigned num_vars;
};

static bool
src_does_not_reference_cmat_vars(nir_src *src, void *data)
{
   struct cmat_var_reference_state *state = data;

   if (!src->ssa || !nir_def_is_deref(src->ssa))
      return true;

   nir_variable *var =
      nir_deref_instr_get_variable(nir_src_as_deref(*src));
   for (unsigned i = 0; i < state->num_vars; i++) {
      if (state->vars[i] == var)
         return false;
   }

   return true;
}

#define INTEL_CMAT_MAX_COPY_CHAIN 16

static bool
instr_references_cmat_vars(nir_instr *instr,
                           nir_variable **vars, unsigned num_vars)
{
   struct cmat_var_reference_state state = {
      .vars = vars,
      .num_vars = num_vars,
   };

   return !nir_foreach_src(instr, src_does_not_reference_cmat_vars, &state);
}

static bool
cmat_copy_chain_is_terminal(nir_intrinsic_instr *store,
                            nir_variable **vars, unsigned num_vars)
{
   nir_block *store_block = store->instr.block;

   /* Reject loop-contained chains rather than requiring reaching-definition
    * analysis.
    */
   if (cmat_block_is_in_loop(store_block))
      return false;

   for (nir_instr *scan = nir_instr_next(&store->instr); scan;
        scan = nir_instr_next(scan)) {
      if (instr_references_cmat_vars(scan, vars, num_vars))
         return false;
   }

   /* The fusion search only follows a straight-line chain in one block.  Be
    * equally conservative about control flow: reject the chain if any of its
    * variables is referenced in another block, even if that reference may
    * precede the muladd.
    */
   nir_function_impl *impl =
      nir_cf_node_get_function(&store_block->cf_node);
   nir_foreach_block(block, impl) {
      if (block == store_block)
         continue;

      nir_foreach_instr(instr, block) {
         if (instr_references_cmat_vars(instr, vars, num_vars))
            return false;
      }
   }

   return true;
}

static nir_intrinsic_instr *
find_following_cmat_store(struct lower_cmat_state *state,
                          nir_intrinsic_instr *muladd,
                          nir_deref_instr *dst_slice,
                          nir_intrinsic_instr **copies_out,
                          unsigned *num_copies_out)
{
   nir_deref_instr *current_slice = dst_slice;
   nir_variable *current_var = nir_deref_instr_get_variable(dst_slice);
   nir_intrinsic_instr *copies[INTEL_CMAT_MAX_COPY_CHAIN];
   nir_variable *chain_vars[ARRAY_SIZE(copies) + 1];
   unsigned num_copies = 0;
   unsigned num_chain_vars = 1;

   *num_copies_out = 0;

   if (!current_var || current_var->data.mode != nir_var_function_temp ||
       cmat_block_is_in_loop(muladd->instr.block))
      return NULL;

   chain_vars[0] = current_var;

   for (nir_instr *scan = nir_instr_next(&muladd->instr); scan;
        scan = nir_instr_next(scan)) {
      if (scan->type == nir_instr_type_call ||
          scan->type == nir_instr_type_cmat_call)
         return NULL;

      if (scan->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(scan);
         if (intrin->intrinsic == nir_intrinsic_cmat_copy ||
             intrin->intrinsic == nir_intrinsic_cmat_bitcast) {
            nir_deref_instr *copy_dst = nir_src_as_deref(intrin->src[0]);
            nir_deref_instr *copy_src = nir_src_as_deref(intrin->src[1]);
            if (nir_deref_instr_get_variable(copy_src) == current_var) {
               if (!(nir_compare_derefs(copy_src, current_slice) &
                     nir_derefs_equal_bit))
                  return NULL;
               if (num_copies >= ARRAY_SIZE(copies))
                  return NULL;

               nir_variable *next_var =
                  nir_deref_instr_get_variable(copy_dst);
               if (!next_var || next_var->data.mode != nir_var_function_temp)
                  return NULL;
               if (intrin->intrinsic == nir_intrinsic_cmat_bitcast &&
                   !cmat_bitcast_layout_compatible(state, next_var,
                                                   current_var))
                  return NULL;

               for (unsigned i = 0; i < num_chain_vars; i++) {
                  if (chain_vars[i] == next_var)
                     return NULL;
               }

               copies[num_copies++] = intrin;
               chain_vars[num_chain_vars++] = next_var;
               current_var = next_var;
               current_slice = copy_dst;
               continue;
            }

            if (nir_deref_instr_get_variable(copy_dst) == current_var)
               return NULL;
         }

         if (intrin->intrinsic == nir_intrinsic_cmat_store) {
            nir_deref_instr *store_slice = nir_src_as_deref(intrin->src[1]);
            if (nir_deref_instr_get_variable(store_slice) == current_var &&
                nir_intrinsic_matrix_layout(intrin) == GLSL_MATRIX_LAYOUT_ROW_MAJOR) {
               if (!(nir_compare_derefs(store_slice, current_slice) &
                     nir_derefs_equal_bit))
                  return NULL;
               /* Tile-store fusion splits and advances portions of the
                * cooperative store, which is not valid for Volatile access.
                */
               if ((nir_intrinsic_access(intrin) & ACCESS_VOLATILE) ||
                   !cmat_copy_chain_is_terminal(intrin, chain_vars,
                                                num_chain_vars))
                  return NULL;

               memcpy(copies_out, copies, num_copies * sizeof(*copies));
               *num_copies_out = num_copies;
               return intrin;
            }
         }

         if (!nir_intrinsic_can_reorder(intrin))
            return NULL;
      }

      /* Once a variable version has been forwarded through a copy, any later
       * reference to an earlier variable also makes the chain non-terminal.
       */
      if (instr_references_cmat_vars(scan, chain_vars, num_chain_vars))
         return NULL;
   }

   return NULL;
}

static nir_def *
lower_cmat_instr(nir_builder *b, nir_instr *instr, void *_state)
{
   struct lower_cmat_state *state = _state;

   if (_mesa_set_search(state->instrs_to_delete, instr))
      return NULL;

   if (instr->type == nir_instr_type_deref) {
      nir_deref_instr *deref = lower_cmat_deref(b, nir_instr_as_deref(instr), state);
      return &deref->def;
   }

   if (instr->type == nir_instr_type_cmat_call) {
      nir_cmat_call_instr *call = nir_instr_as_cmat_call(instr);
      switch (call->op) {
      case nir_cmat_call_op_per_element_op:
         lower_cmat_per_element_op(b, call, state);
         return NIR_LOWER_INSTR_PROGRESS_REPLACE;
      case nir_cmat_call_op_reduce:
         lower_cmat_reduce(b, call, state);
         return NIR_LOWER_INSTR_PROGRESS_REPLACE;
      case nir_cmat_call_op_reduce_finish:
      case nir_cmat_call_op_reduce_2x2:
         /* Used only by the generic flex-dim pass. */
         UNREACHABLE("split cooperative matrix reduction");
      default:
         UNREACHABLE("invalid cooperative matrix call");
      }
   }

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   switch (intrin->intrinsic) {
   case nir_intrinsic_cmat_load:
   case nir_intrinsic_cmat_store:
      lower_cmat_load_store(b, intrin, state);
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;

   case nir_intrinsic_cmat_construct: {
      nir_deref_instr *slice = nir_src_as_deref(intrin->src[0]);
      nir_def *src = intrin->src[1].ssa;

      const slice_info *info = get_slice_info(state, slice);

      if (info->packing_factor > 1) {
         src = nir_pack_bits(b, nir_replicate(b, src, info->packing_factor),
                             info->packing_factor * glsl_base_type_get_bit_size(info->tile.element_type));
      }

      const unsigned num_components = glsl_get_vector_elements(info->type);
      nir_def *vec = nir_replicate(b, src, num_components);

      const unsigned num_tiles = info->num_row_tiles * info->num_col_tiles;
      for (unsigned t = 0; t < num_tiles; t++) {
         nir_deref_instr *tile = build_tile_array_deref(b, state, slice, t);
         nir_store_deref(b, tile, vec, nir_component_mask(num_components));
      }
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   }

   case nir_intrinsic_cmat_convert:
      lower_cmat_convert_or_transpose(b, intrin, state, false);
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;

   case nir_intrinsic_cmat_transpose:
      lower_cmat_convert_or_transpose(b, intrin, state, true);
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;

   case nir_intrinsic_cmat_unary_op:
      lower_cmat_unary_op(b, intrin, state);
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;

   case nir_intrinsic_cmat_binary_op:
      lower_cmat_binary_op(b, intrin, state);
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;

   case nir_intrinsic_cmat_scalar_op:
      lower_cmat_scalar_op(b, intrin, state);
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;

   case nir_intrinsic_cmat_get_coordinate: {
      slice_info info;
      init_slice_info(state, nir_intrinsic_cmat_desc(intrin), &info);

      nir_def *index = intrin->src[0].ssa;
      const unsigned num_components = glsl_get_vector_elements(info.type);
      const unsigned tile_slice_elements =
         num_components * info.packing_factor;

      nir_def *tile_index =
         nir_udiv_imm(b, index, tile_slice_elements);
      nir_def *inner = nir_umod_imm(b, index, tile_slice_elements);
      nir_def *component =
         nir_udiv_imm(b, inner, info.packing_factor);
      nir_def *packed_element =
         nir_umod_imm(b, inner, info.packing_factor);

      return build_cmat_element_coordinate(
         b, state, &info, nir_load_subgroup_invocation(b), tile_index,
         component, packed_element);
   }

   case nir_intrinsic_cmat_length: {
      /* Full per-lane element count is the total elements / subgroup_size
       * regardless of tile granularity.  Compute directly from the full
       * descriptor.
       */
      struct glsl_cmat_description full = nir_intrinsic_cmat_desc(intrin);
      const unsigned total = (unsigned)full.rows * (unsigned)full.cols;
      assert(total % state->subgroup_size == 0);
      return nir_imm_intN_t(b, total / state->subgroup_size, 32);
   }

   case nir_intrinsic_cmat_muladd: {
      nir_deref_instr *dst_slice = nir_src_as_deref(intrin->src[0]);
      nir_deref_instr *A_slice = nir_src_as_deref(intrin->src[1]);
      nir_deref_instr *B_slice = nir_src_as_deref(intrin->src[2]);
      nir_deref_instr *accum_slice = nir_src_as_deref(intrin->src[3]);

      const slice_info *dst_info = get_slice_info(state, dst_slice);
      const slice_info *A_info = get_slice_info(state, A_slice);
      const slice_info *B_info = get_slice_info(state, B_slice);
      ASSERTED const slice_info *C_info = get_slice_info(state, accum_slice);

      struct hash_entry *fusion_entry =
         _mesa_hash_table_search(state->matmul_fusions, intrin);
      const struct cmat_matmul_fusion *fusion =
         fusion_entry ? fusion_entry->data : NULL;
      const struct cmat_matmul_split_params params = fusion ?
         fusion->params : cmat_matmul_eager_params;
      nir_intrinsic_instr *fused_a_load = fusion ? fusion->a_load : NULL;
      nir_intrinsic_instr *fused_b_load = fusion ? fusion->b_load : NULL;
      nir_intrinsic_instr *fused_store = fusion ? fusion->store : NULL;

      nir_deref_instr *fused_store_pointer = NULL;
      nir_def *fused_store_stride = NULL;
      unsigned fused_store_layout = 0;
      enum gl_access_qualifier fused_store_access = 0;
      if (fused_store) {
         struct hash_table *remap =
            _mesa_pointer_hash_table_create(state->temp_ctx);
         struct cmat_clone_def_state clone_state = {
            .b = b,
            .remap = remap,
         };
         nir_deref_instr *store_pointer =
            nir_src_as_deref(fused_store->src[0]);
         nir_def *cloned_pointer =
            clone_def_for_cmat_fusion(&clone_state, &store_pointer->def);
         fused_store_stride =
            clone_def_for_cmat_fusion(&clone_state, fused_store->src[2].ssa);
         assert(cloned_pointer && fused_store_stride);
         fused_store_pointer =
            nir_instr_as_deref(nir_def_instr(cloned_pointer));
         fused_store_layout = nir_intrinsic_matrix_layout(fused_store);
         fused_store_access = nir_intrinsic_access(fused_store);
      }

      const unsigned num_components = glsl_get_vector_elements(dst_info->type);

      const nir_cmat_signed cmat_signed_mask =
         nir_intrinsic_cmat_signed_mask(intrin);

      assert(((cmat_signed_mask & NIR_CMAT_A_SIGNED) == 0) ==
             ((cmat_signed_mask & NIR_CMAT_B_SIGNED) == 0));
      assert(((cmat_signed_mask & NIR_CMAT_A_SIGNED) == 0) ==
             ((cmat_signed_mask & NIR_CMAT_C_SIGNED) == 0));
      assert(((cmat_signed_mask & NIR_CMAT_A_SIGNED) == 0) ==
             ((cmat_signed_mask & NIR_CMAT_RESULT_SIGNED) == 0));

      enum glsl_base_type src_type = A_info->tile.element_type;
      enum glsl_base_type dst_type = dst_info->tile.element_type;

      /* For integer types, the signedness is determined by flags on the
       * muladd instruction. The types of the sources play no role. Adjust the
       * types passed to the dpas_intel intrinsic to match.
       */
      if (glsl_base_type_is_integer(src_type)) {
         if ((cmat_signed_mask & NIR_CMAT_A_SIGNED) == 0) {
            src_type = glsl_unsigned_base_type_of(src_type);
            dst_type = glsl_unsigned_base_type_of(dst_type);
         } else {
            src_type = glsl_signed_base_type_of(src_type);
            dst_type = glsl_signed_base_type_of(dst_type);
         }
      }

      /* Tile-loop dimensions: A is MxK, B is KxN, C/dst is MxN tiles. */
      const unsigned num_m = dst_info->num_row_tiles;
      const unsigned num_n = dst_info->num_col_tiles;
      const unsigned num_k = A_info->num_col_tiles;

      assert(A_info->num_row_tiles == num_m);
      assert(B_info->num_col_tiles == num_n);
      assert(B_info->num_row_tiles == num_k);
      assert(C_info->num_row_tiles == num_m);
      assert(C_info->num_col_tiles == num_n);

      if (fused_a_load || fused_b_load) {
         assert(fused_a_load && fused_b_load);
         assert(num_k > 0);
      }
      nir_deref_instr *fused_a_pointer = NULL;
      nir_deref_instr *fused_b_pointer = NULL;
      nir_def *fused_a_stride = NULL;
      nir_def *fused_b_stride = NULL;
      unsigned fused_a_layout = 0;
      unsigned fused_b_layout = 0;
      enum gl_access_qualifier fused_a_access = 0;
      enum gl_access_qualifier fused_b_access = 0;

      if (fused_a_load) {
         fused_a_pointer = nir_src_as_deref(fused_a_load->src[1]);
         fused_a_stride = fused_a_load->src[2].ssa;
         fused_a_layout = nir_intrinsic_matrix_layout(fused_a_load);
         fused_a_access = nir_intrinsic_access(fused_a_load);
      }
      if (fused_b_load) {
         fused_b_pointer = nir_src_as_deref(fused_b_load->src[1]);
         fused_b_stride = fused_b_load->src[2].ssa;
         fused_b_layout = nir_intrinsic_matrix_layout(fused_b_load);
         fused_b_access = nir_intrinsic_access(fused_b_load);
      }

      assert(params.deferred_inputs == (fused_a_load && fused_b_load));
      assert(!params.deferred_inputs || fused_store != NULL);
      assert(params.block_m > 0 && params.block_n > 0);
      assert(params.deferred_inputs || !params.k_loop);

      const unsigned max_block_m = MIN2(params.block_m, num_m);
      const unsigned max_block_n = MIN2(params.block_n, num_n);
      const unsigned block_tiles = max_block_m * max_block_n;
      nir_def **accums = ralloc_array(state->temp_ctx, nir_def *, block_tiles);
      /* A and B tile strips loaded once per K step and reused across the
       * block_m x block_n output block.
       */
      nir_def **a_tiles = ralloc_array(state->temp_ctx, nir_def *, max_block_m);
      nir_def **b_tiles = ralloc_array(state->temp_ctx, nir_def *, max_block_n);
      nir_deref_instr **dst_tiles = fused_store ? NULL :
         ralloc_array(state->temp_ctx, nir_deref_instr *, block_tiles);
      nir_variable **block_accum_vars = NULL;
      nir_variable *block_iter_var = NULL;
      if (params.k_loop) {
         block_accum_vars =
            ralloc_array(state->temp_ctx, nir_variable *, block_tiles);
         for (unsigned t = 0; t < block_tiles; t++) {
            const char *name = block_tiles == 1 ? "cmat_muladd_block_accum" :
               ralloc_asprintf(state->temp_ctx, "cmat_muladd_block_accum_%u", t);
            block_accum_vars[t] =
               nir_local_variable_create(b->impl, dst_info->type, name);
         }
         block_iter_var =
            nir_local_variable_create(b->impl, glsl_uint_type(),
                                      "cmat_muladd_k_iter");
      }

      for (unsigned mi = 0; mi < num_m; mi += params.block_m) {
         for (unsigned ni = 0; ni < num_n; ni += params.block_n) {
            const unsigned block_m = MIN2(params.block_m, num_m - mi);
            const unsigned block_n = MIN2(params.block_n, num_n - ni);
            for (unsigned i = 0; i < block_m; i++) {
               for (unsigned j = 0; j < block_n; j++) {
                  const unsigned t = i * block_n + j;
                  const unsigned cd_idx =
                     tile_slice_index(dst_info, mi + i, ni + j);
                  nir_deref_instr *c_tile =
                     build_tile_array_deref(b, state, accum_slice, cd_idx);
                  accums[t] = nir_load_deref(b, c_tile);
                  if (!fused_store) {
                     dst_tiles[t] =
                        build_tile_array_deref(b, state, dst_slice, cd_idx);
                  }
                  if (params.k_loop) {
                     nir_store_var(b, block_accum_vars[t], accums[t],
                                   nir_component_mask(num_components));
                  }
               }
            }

            nir_deref_instr *iter_deref = NULL;
            nir_loop *loop = NULL;
            nir_def *k_index = NULL;
            if (params.k_loop) {
               iter_deref = nir_build_deref_var(b, block_iter_var);
               nir_store_deref(b, iter_deref, nir_imm_int(b, 0), 0x1);
               loop = nir_push_loop(b);
               loop->control = nir_loop_control_dont_unroll;
               k_index = nir_load_deref(b, iter_deref);
               nir_break_if(b, nir_uge_imm(b, k_index, num_k));
            }

            /* Emit one K step inside a NIR loop, or expand all steps here. */
            const unsigned k_steps = params.k_loop ? 1 : num_k;
            for (unsigned ki = 0; ki < k_steps; ki++) {
               if (!params.k_loop)
                  k_index = nir_imm_int(b, ki);

               for (unsigned i = 0; i < block_m; i++) {
                  if (params.deferred_inputs) {
                     nir_def *tile_base_row =
                        (mi + i) ? nir_imm_int(b, (mi + i) * A_info->tile.rows)
                                 : NULL;
                     a_tiles[i] = lower_one_tile_load_store(
                        b, true, fused_a_layout, fused_a_stride,
                        state, A_info, NULL, fused_a_pointer,
                        tile_base_row,
                        nir_imul_imm(b, k_index, A_info->tile.cols),
                        fused_a_access, NULL);
                  } else {
                     nir_deref_instr *a_tile =
                        build_tile_array_deref(b, state, A_slice,
                                               (mi + i) * num_k + ki);
                     a_tiles[i] = nir_load_deref(b, a_tile);
                  }
               }
               for (unsigned j = 0; j < block_n; j++) {
                  if (params.deferred_inputs) {
                     nir_def *tile_base_col =
                        (ni + j) ? nir_imm_int(b, (ni + j) * B_info->tile.cols)
                                 : NULL;
                     b_tiles[j] = lower_one_tile_load_store(
                        b, true, fused_b_layout, fused_b_stride,
                        state, B_info, NULL, fused_b_pointer,
                        nir_imul_imm(b, k_index, B_info->tile.rows),
                        tile_base_col,
                        fused_b_access, NULL);
                  } else {
                     nir_deref_instr *b_tile =
                        build_tile_array_deref(b, state, B_slice,
                                               ki * num_n + ni + j);
                     b_tiles[j] = nir_load_deref(b, b_tile);
                  }
               }

               for (unsigned i = 0; i < block_m; i++) {
                  for (unsigned j = 0; j < block_n; j++) {
                     const unsigned t = i * block_n + j;
                     nir_def *accum = params.k_loop ?
                        nir_load_var(b, block_accum_vars[t]) : accums[t];
                     accum = nir_dpas_intel(
                        b, dst_info->packing_factor *
                           glsl_base_type_get_bit_size(dst_info->tile.element_type),
                        accum, b_tiles[j], a_tiles[i],
                        .dest_base_type = dst_type,
                        .src_base_type = src_type,
                        .saturate = nir_intrinsic_saturate(intrin),
                        .systolic_depth = 8,
                        .repeat_count = 8);
                     if (params.k_loop) {
                        nir_store_var(b, block_accum_vars[t], accum,
                                      nir_component_mask(num_components));
                     } else {
                        accums[t] = accum;
                     }
                  }
               }
            }

            if (params.k_loop) {
               nir_store_deref(b, iter_deref,
                               nir_iadd_imm(b, k_index, 1), 0x1);
               nir_pop_loop(b, loop);
            }

            for (unsigned i = 0; i < block_m; i++) {
               for (unsigned j = 0; j < block_n; j++) {
                  const unsigned t = i * block_n + j;
                  nir_def *accum = params.k_loop ?
                     nir_load_var(b, block_accum_vars[t]) : accums[t];
                  if (fused_store) {
                     nir_def *tile_base_row =
                        (mi + i) ? nir_imm_int(b, (mi + i) * dst_info->tile.rows)
                                 : NULL;
                     nir_def *tile_base_col =
                        (ni + j) ? nir_imm_int(b, (ni + j) * dst_info->tile.cols)
                                 : NULL;
                     lower_one_tile_load_store(
                        b, false, fused_store_layout, fused_store_stride,
                        state, dst_info, NULL, fused_store_pointer,
                        tile_base_row, tile_base_col,
                        fused_store_access, accum);
                  } else {
                     nir_store_deref(b, dst_tiles[t], accum,
                                     nir_component_mask(num_components));
                  }
               }
            }
         }
      }

      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   }

   case nir_intrinsic_cmat_bitcast: {
      nir_deref_instr *dst_slice = nir_src_as_deref(intrin->src[0]);
      nir_deref_instr *src_slice = nir_src_as_deref(intrin->src[1]);

      const slice_info *dst_info = get_slice_info(state, dst_slice);
      const slice_info *src_info = get_slice_info(state, src_slice);

      if (dst_info->num_row_tiles != src_info->num_row_tiles ||
          dst_info->num_col_tiles != src_info->num_col_tiles ||
          glsl_get_vector_elements(dst_info->type) !=
             glsl_get_vector_elements(src_info->type)) {
         UNREACHABLE("TODO: mismatched cmat bitcast tile grids");
      }

      const unsigned num_components = glsl_get_vector_elements(dst_info->type);
      const unsigned num_tiles =
         dst_info->num_row_tiles * dst_info->num_col_tiles;
      for (unsigned t = 0; t < num_tiles; t++) {
         nir_deref_instr *dst_tile = build_tile_array_deref(b, state, dst_slice, t);
         nir_deref_instr *src_tile = build_tile_array_deref(b, state, src_slice, t);
         nir_store_deref(b, dst_tile, nir_load_deref(b, src_tile),
                         nir_component_mask(num_components));
      }
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   }

   case nir_intrinsic_cmat_copy: {
      nir_deref_instr *dst_slice = nir_src_as_deref(intrin->src[0]);
      nir_deref_instr *src_slice = nir_src_as_deref(intrin->src[1]);
      const slice_info *info = get_slice_info(state, dst_slice);
      const unsigned num_tiles = info->num_row_tiles * info->num_col_tiles;
      for (unsigned t = 0; t < num_tiles; t++) {
         nir_copy_deref(b,
                        build_tile_array_deref(b, state, dst_slice, t),
                        build_tile_array_deref(b, state, src_slice, t));
      }
      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   }

   case nir_intrinsic_cmat_insert: {
      nir_deref_instr *dst_slice = nir_src_as_deref(intrin->src[0]);
      nir_def *scalar = intrin->src[1].ssa;
      nir_deref_instr *src_slice = nir_src_as_deref(intrin->src[2]);
      const nir_src dst_index = intrin->src[3];

      const slice_info *info = get_slice_info(state, dst_slice);
      ASSERTED const slice_info *src_info = get_slice_info(state, src_slice);
      assert(cmat_descriptions_are_equal(info->full, src_info->full));

      const unsigned bits = glsl_base_type_bit_size(info->tile.element_type);
      const unsigned num_components = glsl_get_vector_elements(info->type);
      const unsigned tile_slice_elems = num_components * info->packing_factor;
      const unsigned num_tiles = info->num_row_tiles * info->num_col_tiles;

      /* tile_index  = idx / tile_slice_elems
       * inner_elem  = idx % tile_slice_elems
       * component   = inner_elem / packing_factor
       * packed_elem = inner_elem % packing_factor
       */
      const bool is_const = nir_src_is_const(dst_index);
      const uint64_t const_idx = is_const ? nir_src_as_uint(dst_index) : 0;

      for (unsigned t = 0; t < num_tiles; t++) {
         nir_deref_instr *src_tile = build_tile_array_deref(b, state, src_slice, t);
         nir_deref_instr *dst_tile = build_tile_array_deref(b, state, dst_slice, t);
         nir_def *src_vec = nir_load_deref(b, src_tile);

         const bool tile_active =
            !is_const || (const_idx / tile_slice_elems) == t;

         if (!tile_active) {
            nir_store_deref(b, dst_tile, src_vec,
                            nir_component_mask(num_components));
            continue;
         }

         nir_def *inner_elem;
         if (is_const) {
            inner_elem = nir_imm_int(b, const_idx % tile_slice_elems);
         } else {
            inner_elem = nir_umod_imm(b, dst_index.ssa, tile_slice_elems);
         }
         nir_def *slice_index =
            nir_udiv_imm(b, inner_elem, info->packing_factor);
         nir_def *vector_index =
            nir_umod_imm(b, inner_elem, info->packing_factor);

         const int slice_constant_index = is_const
            ? (int)((const_idx % tile_slice_elems) / info->packing_factor)
            : -1;

         nir_def *results[NIR_MAX_VEC_COMPONENTS];
         for (unsigned i = 0; i < num_components; i++) {
            nir_def *val = nir_channel(b, src_vec, i);
            nir_def *insert;

            if (slice_constant_index < 0 || slice_constant_index == (int)i) {
               if (info->packing_factor == 1) {
                  insert = scalar;
               } else {
                  nir_def *unpacked = nir_unpack_bits(b, val, bits);
                  nir_def *v = nir_vector_insert(b, unpacked, scalar,
                                                 vector_index);

                  insert = nir_pack_bits(b, v, bits * info->packing_factor);
               }
            } else {
               insert = val;
            }

            results[i] = slice_constant_index < 0
               ? nir_bcsel(b, nir_ieq_imm(b, slice_index, i), insert, val)
               : insert;
         }

         /* For runtime index across tiles, only this tile may carry the
          * insert; gate by tile_index == t.
          */
         nir_def *new_vec = nir_vec(b, results, num_components);
         if (!is_const && num_tiles > 1) {
            nir_def *tile_index =
               nir_udiv_imm(b, dst_index.ssa, tile_slice_elems);
            new_vec = nir_bcsel(b,
                                nir_ieq_imm(b, tile_index, t),
                                new_vec, src_vec);
         }

         nir_store_deref(b, dst_tile, new_vec,
                         nir_component_mask(num_components));
      }

      return NIR_LOWER_INSTR_PROGRESS_REPLACE;
   }

   case nir_intrinsic_cmat_extract: {
      nir_deref_instr *slice = nir_src_as_deref(intrin->src[0]);
      const slice_info *info = get_slice_info(state, slice);
      nir_def *index = intrin->src[1].ssa;

      const unsigned bits = glsl_base_type_bit_size(info->tile.element_type);
      const unsigned num_components = glsl_get_vector_elements(info->type);
      const unsigned tile_slice_elems = num_components * info->packing_factor;
      const unsigned num_tiles = info->num_row_tiles * info->num_col_tiles;

      if (nir_src_is_const(intrin->src[1])) {
         const uint64_t const_idx = nir_src_as_uint(intrin->src[1]);
         const uint64_t t = const_idx / tile_slice_elems;
         if (t >= num_tiles)
            return nir_undef(b, 1, bits);

         const unsigned inner_const = const_idx % tile_slice_elems;
         nir_deref_instr *tile = build_tile_array_deref(b, state, slice, t);
         nir_def *src =
            nir_vector_extract(b, nir_load_deref(b, tile),
                               nir_imm_int(b, inner_const / info->packing_factor));
         if (info->packing_factor == 1)
            return src;
         return nir_vector_extract(b, nir_unpack_bits(b, src, bits),
                                   nir_imm_int(b, inner_const % info->packing_factor));
      }

      /* Runtime index: bcsel-chain over tiles. */
      nir_def *tile_index = nir_udiv_imm(b, index, tile_slice_elems);
      nir_def *inner = nir_umod_imm(b, index, tile_slice_elems);
      nir_def *result = nir_undef(b, 1, bits);
      for (unsigned t = 0; t < num_tiles; t++) {
         nir_deref_instr *tile = build_tile_array_deref(b, state, slice, t);
         nir_def *src =
            nir_vector_extract(b, nir_load_deref(b, tile),
                               nir_udiv_imm(b, inner, info->packing_factor));
         nir_def *cand = info->packing_factor == 1
            ? src
            : nir_vector_extract(b, nir_unpack_bits(b, src, bits),
                                 nir_umod_imm(b, inner, info->packing_factor));
         result = nir_bcsel(b, nir_ieq_imm(b, tile_index, t), cand, result);
      }
      return result;
   }

   default:
      UNREACHABLE("invalid cooperative matrix intrinsic");
   }
}

static const glsl_type *
make_aoa_slice_type(const glsl_type *t, const glsl_type *slice_type)
{
   if (glsl_type_is_array(t)) {
      const glsl_type *s = make_aoa_slice_type(glsl_get_array_element(t), slice_type);
      return glsl_array_type(s, glsl_array_size(t), 0);
   }

   assert(glsl_type_is_cmat(t));
   return slice_type;
}

static void
create_slice_var(struct lower_cmat_state *state, nir_variable *var,
                 nir_function_impl *impl)
{
   const struct glsl_type *mat_type = glsl_without_array(var->type);

   assert(glsl_type_is_cmat(mat_type));
   assert((!impl && var->data.mode == nir_var_shader_temp) ||
          ( impl && var->data.mode == nir_var_function_temp));

   slice_info *info = rzalloc(state->temp_ctx, slice_info);
   init_slice_info(state, *glsl_get_cmat_description(mat_type), info);

   const unsigned num_tiles = info->num_row_tiles * info->num_col_tiles;
   const glsl_type *aoa_slice_type = make_aoa_slice_type(var->type, info->type);

   info->tile_vars = ralloc_array(state->temp_ctx, nir_variable *, num_tiles);
   for (unsigned t = 0; t < num_tiles; t++) {
      const char *slice_name =
         ralloc_asprintf(state->shader, "%s_slice_%u", var->name, t);
      info->tile_vars[t] = impl ?
         nir_local_variable_create(impl, aoa_slice_type, slice_name) :
         nir_variable_create(state->shader, var->data.mode, aoa_slice_type,
                             slice_name);
      _mesa_hash_table_insert(state->slice_var_to_slice_info,
                              info->tile_vars[t], info);
   }

   _mesa_hash_table_insert(state->mat_var_to_slice_info, var, info);
}

bool
intel_nir_lower_cmat(nir_shader *shader,
                     const struct intel_device_info *devinfo)
{
   assert(shader->info.stage == MESA_SHADER_COMPUTE);

   unsigned subgroup_size = shader->info.api_subgroup_size;
   assert(subgroup_size != 0);

   void *temp_ctx = ralloc_context(NULL);

   struct lower_cmat_state state = {
      .temp_ctx = temp_ctx,
      .shader = shader,
      .slice_var_to_slice_info = _mesa_pointer_hash_table_create(temp_ctx),
      .mat_var_to_slice_info = _mesa_pointer_hash_table_create(temp_ctx),
      .instrs_to_delete = _mesa_pointer_set_create(temp_ctx),
      .matmul_fusions = _mesa_pointer_hash_table_create(temp_ctx),
      .subgroup_size = subgroup_size,
      .devinfo = devinfo,
   };

   /* Create a slice array for each variable and add a map from the original
    * variable back to it, so it can be reached during lowering.
    *
    * TODO: Cooperative matrix inside struct?
    */
   nir_foreach_variable_in_shader(var, shader) {
      if (glsl_type_is_cmat(glsl_without_array(var->type)))
         create_slice_var(&state, var, NULL);
   }
   nir_foreach_function(func, shader) {
      nir_foreach_function_temp_variable(var, func->impl) {
         if (glsl_type_is_cmat(glsl_without_array(var->type)))
            create_slice_var(&state, var, func->impl);
      }
   }

   prepare_cmat_matmul_fusion(shader, &state);

   bool progress = nir_shader_lower_instructions(shader,
                                                 lower_cmat_filter,
                                                 lower_cmat_instr,
                                                 &state);

   progress |= state.instrs_to_delete->entries > 0;
   set_foreach(state.instrs_to_delete, entry)
      nir_instr_free_and_dce((nir_instr *)entry->key);

   if (progress) {
      /* Loops inserted during lowering are not detected by the pass helper. */
      nir_foreach_function_impl(impl, shader)
         nir_progress(true, impl, nir_metadata_none);
   }

   ralloc_free(temp_ctx);

   return progress;
}
