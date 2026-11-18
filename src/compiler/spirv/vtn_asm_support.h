/*
 * Copyright (c) Qualcomm Technologies, Inc. and/or its susidiaries.
 * SPDX-License-Identifier: MIT
 */

#include "nir.h"
#include "nir_builder.h"
#include "nir_opcodes.h"
#include "vtn_asm.y.h"

/*
 * Helper code for lexer/parser, split out into header for better code
 * editor QoL
 */

void *vtn_asm_yy_scan_string(const char *src);
void vtn_asm_yy_delete_buffer(void *);

NORETURN void
vtn_asm_fatal(const char *fmt, ...)
{
   char error[128];
   va_list va;
   va_start(va, fmt);
   vsnprintf(error, sizeof(error), fmt, va);
   va_end(va);

   struct vtn_builder *b = state.vb;
   vtn_fail("error at asm line %d: %s\n%s\n", state.lineno, error, state.src);
}

void
vtn_asm_yyerror(const char *error)
{
   vtn_asm_fatal("%s", error);
}

struct vtn_asm_state state = {0};

int
vtn_asm_parse(struct vtn_builder *vb, nir_builder *b, const char *src,
              nir_def **params, unsigned num_params,
              const struct glsl_type *result_type)
{
   static simple_mtx_t mtx = SIMPLE_MTX_INITIALIZER;

   simple_mtx_lock(&mtx);

   state.b = b;
   state.vb = vb;
   state.result_type = result_type;
   state.lineno = 1;
   state.src = src;
   state.params = params;
   state.num_params = num_params;
   state.dead_ctx = ralloc_context(NULL);

   void *buffer = vtn_asm_yy_scan_string(src);
   int ret = yyparse();
   vtn_asm_yy_delete_buffer(buffer);

   ralloc_free(state.dead_ctx);
   memset(&state, 0, sizeof(state));

   simple_mtx_unlock(&mtx);

   return ret;
}

/* helper for lexer: */
void
vtn_asm_parse_swizzle(const char *buf)
{
   /* the pattern for T_SWIZZLE would need to be adjusted if this changes: */
   STATIC_ASSERT(NIR_MAX_VEC_COMPONENTS == 16);

   memset(vtn_asm_yylval.swizzle, 0, sizeof(vtn_asm_yylval.swizzle));

   for (unsigned i = 0; i < NIR_MAX_VEC_COMPONENTS; i++) {
      if (!*buf)
         break;
      char c = *(buf++);
      if (c > 'p') {
         const char *comps = "xyzw";
         vtn_asm_yylval.swizzle[i] = strchr(comps, c) - comps;
      } else {
         vtn_asm_yylval.swizzle[i] = c - 'a';
      }
   }
}

static const swizzle_t NATURAL_SWIZZLE = {
   0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
};

/*
 * src/dst ssa/param arg helpers, returns nir_def** since in the case of
 * instruction dst, it is an lval rather than rval.
 *
 * ssa args are any intermediate value used within the inline asm (in cases
 * where the inline asm consists of multiple instructions), and param
 * args are inputs/outputs of the __asm__() statement.
 */
static nir_def **
param_arg(unsigned n)
{
   if (n >= state.num_params)
      vtn_asm_fatal("Invalid param: %u", n);
   return &state.params[n];
}

static nir_def **
ssa_arg(unsigned n)
{
   /* Grow the table on-demand: */
   if (n >= state.num_vals) {
      unsigned new_sz = state.num_vals + 5;
      state.vals = rerzalloc(state.dead_ctx, state.vals, nir_def *,
                             state.num_vals, new_sz);
      state.num_vals = new_sz;
   }
   return &state.vals[n];
}

static nir_alu_type
parse_type(const char *typename)
{
   static const struct {
      const char *name;
      nir_alu_type type;
   } types[] = {
#define T(n) { #n, nir_type_ ## n }
      T(int),
      T(uint),
      T(bool),
      T(float),
      T(bool1),
      T(bool32),
      T(int1),
      T(int8),
      T(int16),
      T(int32),
      T(int64),
      T(uint1),
      T(uint8),
      T(uint16),
      T(uint32),
      T(uint64),
      T(float16),
      T(float32),
      T(float64),
#undef T
   };

   /* We could be clever and parse size separately, but there are enough
    * special cases (no bool64 or float1, etc):
    */
   for (unsigned i = 0; i < ARRAY_SIZE(types); i++)
      if (!strcmp(typename, types[i].name))
         return types[i].type;

   vtn_asm_fatal("invalid type: %s", typename);
   return nir_type_invalid;
}

/*
 * Helpers for building ALU instructions:
 */

static nir_op
__alu_op(const char *opname)
{
   for (unsigned i = 0; i < nir_num_opcodes; i++)
      if (!strcmp(opname, nir_op_infos[i].name))
         return i;
   return nir_num_opcodes;
}

static nir_op
alu_op(const char *opname)
{
   nir_op op = __alu_op(opname);
   if (op == nir_num_opcodes)
      vtn_asm_fatal("no such alu op: %s", opname);
   return op;
}

static void
alu_start(const char *opname)
{
   state.src_num = 0;
   state.alu = nir_alu_instr_create(state.b->shader, alu_op(opname));
}

static void
alu_arg(nir_def *src, const swizzle_t swizzle)
{
   const nir_op_info *info = &nir_op_infos[state.alu->op];
   unsigned n = state.src_num++;
   if (n >= info->num_inputs)
      vtn_asm_fatal("too many sources for %s", info->name);
   state.alu->src[n].src = nir_src_for_ssa(src);
   memcpy(state.alu->src[n].swizzle, swizzle, sizeof(state.alu->src[n].swizzle));
}

static void
alu_finish(nir_def **dst)
{
   const nir_op_info *info = &nir_op_infos[state.alu->op];
   if (state.src_num < info->num_inputs)
      vtn_asm_fatal("too few sources for %s", info->name);
   *dst = nir_builder_alu_instr_finish_and_insert(state.b, state.alu);
}

/*
 * Helpers for building intrinsic instructions:
 */

static nir_intrinsic_op
__intr_op(const char *opname)
{
   for (unsigned i = 0; i < nir_num_intrinsics; i++)
      if (!strcmp(opname, nir_intrinsic_infos[i].name))
         return i;
   return nir_num_intrinsics;
}

static nir_intrinsic_op
intr_op(const char *opname)
{
   nir_intrinsic_op op = __intr_op(opname);
   if (op == nir_num_intrinsics)
      vtn_asm_fatal("no such intrinsic op: %s", opname);
   return op;
}

static void
intr_start(const char *opname, unsigned num_components, unsigned bit_size)
{
   nir_intrinsic_op op = intr_op(opname);
   const nir_intrinsic_info *info = &nir_intrinsic_infos[op];
   nir_intrinsic_instr *intr =
      nir_intrinsic_instr_create(state.b->shader, intr_op(opname));

   intr->def.bit_size = bit_size;
   intr->num_components = num_components;

   state.src_num = 0;

   /* If the instruction doesn't have a dst, then the dst position is
    * actually src0.. we'll fix that up in intr_finish():
    */
   if (!info->has_dest)
      state.src_num++;

   state.intr = intr;
}

static void
intr_arg(nir_def *src)
{
   nir_intrinsic_instr * intr = state.intr;
   const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
   unsigned n = state.src_num++;
   if (n >= info->num_srcs)
      vtn_asm_fatal("too many sources for %s", info->name);
   intr->src[n] = nir_src_for_ssa(src);
}

static nir_intrinsic_index_flag
intr_index_flag(const char *flagname)
{
   for (unsigned i = 0; i < NIR_INTRINSIC_NUM_INDEX_FLAGS; i++)
      if (!strcmp(flagname, nir_intrinsic_index_names[i]))
         return i;
   vtn_asm_fatal("no such intrinsic flag: %s", flagname);
}

static void
intr_set_const_index(const char *flagname, unsigned val)
{
   nir_intrinsic_instr *intr = state.intr;
   const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
   nir_intrinsic_index_flag flag = intr_index_flag(flagname);
   unsigned idx = info->index_map[flag];

   if (!idx)
      vtn_asm_fatal("invalid intrinsic flag: %s", flagname);

   intr->const_index[idx - 1] = val;
}

static void
intr_finish(nir_def **dst)
{
   nir_intrinsic_instr *intr = state.intr;
   const nir_intrinsic_info *info = &nir_intrinsic_infos[intr->intrinsic];
   unsigned bit_size = intr->def.bit_size;

   if (info->bit_size_src >= 0)
      bit_size = intr->src[info->bit_size_src].ssa->bit_size;

   /* Some intrinsics must infer num_components from a particular source. */
   for (unsigned s = 0; s < info->num_srcs; ++s) {
      if (info->src_components[s] == 0) {
         intr->num_components = intr->src[s].ssa->num_components;
         break;
      }
   }

   if (nir_intrinsic_infos[intr->intrinsic].has_dest) {
      /* allow nir_builder.cl wrappers to omit the ".4:b32" stuff by inferring
       * from the asm return type.  This won't work if the intrinsic instruction
       * is not storing to %0, but that case does not matter for nir_builder.cl
       * wrappers (which have a single nir instruction per __asm__())
       */
      if (!bit_size || !intr->num_components) {
         bit_size = glsl_get_bit_size(state.result_type);
         intr->num_components = MAX2(glsl_get_length(state.result_type), 1);
      }
      nir_def_init(&intr->instr, &intr->def, intr->num_components, bit_size);
      *dst = &intr->def;
   } else {
      /* dst is actually a src: */
      intr->src[0] = nir_src_for_ssa(*dst);
   }

   if (state.src_num < info->num_srcs)
      vtn_asm_fatal("too few sources for %s", info->name);

   nir_builder_instr_insert(state.b, &intr->instr);
}

/*
 * Helpers for building TEX instructions:
 */

static void
tex_start(const char *opname, const char *typename)
{
   nir_texop op = nir_texop_from_name(opname);
   if (op == nir_texop_count)
      vtn_asm_fatal("no such tex op: %s", opname);

   nir_alu_type type = parse_type(typename);
   nir_tex_instr *tex = nir_tex_instr_create(state.b->shader, 0);

   tex->op = op;
   tex->dest_type = type;

   nir_def_init(&tex->instr, &tex->def, nir_tex_instr_dest_size(tex),
                nir_alu_type_get_type_size(tex->dest_type));
   nir_builder_instr_insert(state.b, &tex->instr);

   state.tex = tex;
}

static void
tex_arg(nir_def *src, const char *typename)
{
   nir_tex_instr *tex = state.tex;
   nir_tex_src_type type = nir_tex_src_type_from_name(typename);
   if (type == nir_num_tex_src_types)
      vtn_asm_fatal("invalid tex src type: %s", typename);
   if (type == nir_tex_src_coord)
      tex->coord_components = src->num_components;
   nir_tex_instr_add_src(tex, type, src);
}

static void
tex_finish(nir_def **dst, enum glsl_sampler_dim dim)
{
   nir_tex_instr *tex = state.tex;

   tex->sampler_dim = dim;

   unsigned num_coords = glsl_get_sampler_dim_coordinate_components(dim);
   if (num_coords == (tex->coord_components - 1)) {
      tex->is_array = true;
   } else if (num_coords != tex->coord_components) {
      vtn_asm_fatal("invalid sampler dim: %u", dim);
   }

   *dst = &tex->def;
}

/* Figure out identifier type, an identifier could be an alu/tex/intrinsic
 * instruction name, or it could be a plain identifier.  It is not allowed
 * to be more than one thing, so on the nir side care must be taking not
 * to have name conflicts between:
 *
 *    - alu instruction names
 *    - tex instruction names
 *    - intrinsic instruction names
 */
int
vtn_asm_identifier_type(const char *str)
{
   if (__alu_op(str) != nir_num_opcodes)
      return T_ALU;
   if (__intr_op(str) != nir_num_intrinsics)
      return T_INTRINSIC;
   if (nir_texop_from_name(str) != nir_texop_count)
      return T_TEX;
   return T_IDENTIFIER;
}
