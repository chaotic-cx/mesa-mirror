/*
 * Copyright (c) Qualcomm Technologies, Inc. and/or its susidiaries.
 * SPDX-License-Identifier: MIT
 */

%code requires {
#include <stdarg.h>
#include "nir.h"
#include "nir_builder.h"
#include "vtn_private.h"

int vtn_asm_parse(struct vtn_builder *vb, nir_builder *b, const char *src,
                  nir_def **params, unsigned num_params,
                  const struct glsl_type *result_type);
void vtn_asm_parse_swizzle(const char *swiz);
int vtn_asm_yylex(void);
void vtn_asm_fatal(const char *fmt, ...) PRINTFLIKE(1, 2);
void vtn_asm_yyerror(const char *error);
int vtn_asm_identifier_type(const char *str);

struct vtn_asm_state {
   nir_builder *b;
   struct vtn_builder *vb;
   const struct glsl_type *result_type;
   unsigned lineno;
   const char *src;
   /* pre-setup based on # of in/out params: */
   nir_def **params;
   unsigned num_params;
   /* dynamically grows to store ssa values created in the asm: */
   nir_def **vals;
   unsigned num_vals;
   /* memctx for anything dynamically allocated by parser, freed
    * when parser exits:
    */
   void *dead_ctx;
   /* current instruction being built: */
   union {
      nir_alu_instr *alu;
      nir_tex_instr *tex;
      nir_intrinsic_instr *intr;
   };
   /* current instruction src: */
   unsigned src_num;
};

#define state vtn_asm_state
extern struct vtn_asm_state state;

typedef uint8_t swizzle_t[NIR_MAX_VEC_COMPONENTS];
}

%{
#define YYDEBUG 0
%}

%union {
   int tok;
   int num;
   const char *str;
   swizzle_t swizzle;
   nir_def **def;
   enum glsl_sampler_dim dim;
}

%{
#if YYDEBUG
static void
print_token(FILE *file, int type, YYSTYPE value)
{
   fprintf(file, "\ntype: %d\n", type);
}

#define YYPRINT(file, type, value) print_token(file, type, value)
#endif

#include "vtn_asm_support.h"
%}

%token <num> T_PARAM_ARG
%token <num> T_PARAM_SSA

%token <swizzle> T_SWIZZLE

%token <str> T_ALU
%token <str> T_INTRINSIC
%token <str> T_TEX

%token <tok> T_B8
%token <tok> T_B16
%token <tok> T_B32
%token <tok> T_B64

%token <tok> T_DIM_1D
%token <tok> T_DIM_2D
%token <tok> T_DIM_3D
%token <tok> T_DIM_CUBE
%token <tok> T_DIM_RECT
%token <tok> T_DIM_BUF
%token <tok> T_DIM_EXTERNAL
%token <tok> T_DIM_EXTERNAL_2D_Y2Y
%token <tok> T_DIM_MS
%token <tok> T_DIM_SUBPASS
%token <tok> T_DIM_SUBPASS_MS

%token <str> T_IDENTIFIER

%token <num> T_INT
%token <num> T_HEX

%type <def>  arg
%type <dim>  sampler_dim
%type <str>  alu_type
%type <str>  tex_src_type
%type <str>  intr_cidx_type
%type <str>  flex_identifier
%type <num>  intr_bsize
%type <num>  intr_ncomp
%type <num>  intr_cidx_val
%type <num>  uinteger
%type <num>  integer

%define parse.error verbose

%start asm

%%

asm:               instruction ';' asm
|                  instruction ';'
|                  instruction

instruction:       alu_instruction
|                  intr_instruction
|                  tex_instruction

alu_instruction:   T_ALU arg { alu_start($1); } ',' alu_args { alu_finish($2); }

alu_args:          alu_arg ',' alu_args
|                  alu_arg

alu_arg:           arg T_SWIZZLE { alu_arg(*$1, $2); }
|                  arg { alu_arg(*$1, NATURAL_SWIZZLE); }

intr_instruction:  T_INTRINSIC intr_ncomp intr_bsize arg { intr_start($1, $2, $3); }
                               ',' intr_args intr_cidx { intr_finish($4); }

intr_args:         intr_arg ',' intr_args
|                  intr_arg

intr_arg:          arg { intr_arg(*$1); }

intr_bsize:        ':' T_B8  { $$ =  8; }
|                  ':' T_B16 { $$ = 16; }
|                  ':' T_B32 { $$ = 32; }
|                  ':' T_B64 { $$ = 64; }
|                  { $$ = 0; }

intr_ncomp:        '.' integer { $$ = $2; }
|                  { $$ = 0; }

/* const_index intrinsic info: */
intr_cidx:         '(' intr_cidx_args ')'
|

intr_cidx_args:    intr_cidx_arg ',' intr_cidx_args
|                  intr_cidx_arg
|

intr_cidx_arg:     intr_cidx_type '=' intr_cidx_val { intr_set_const_index($1, $3); }

intr_cidx_val:     integer
|                  alu_type { $$ = parse_type($1); }
|                  sampler_dim { $$ = $1; }

tex_instruction:   T_TEX '(' tex_src_type ')' arg { tex_start($1, $3); }
                         ',' tex_args sampler_dim { tex_finish($5, $9); }

tex_args:          tex_arg ',' tex_args
|                  tex_arg

tex_arg:           arg '(' alu_type ')' { tex_arg(*$1, $3); }

sampler_dim:       T_DIM_1D              { $$ = GLSL_SAMPLER_DIM_1D; }
|                  T_DIM_2D              { $$ = GLSL_SAMPLER_DIM_2D; }
|                  T_DIM_3D              { $$ = GLSL_SAMPLER_DIM_3D; }
|                  T_DIM_CUBE            { $$ = GLSL_SAMPLER_DIM_CUBE; }
|                  T_DIM_RECT            { $$ = GLSL_SAMPLER_DIM_RECT; }
|                  T_DIM_BUF             { $$ = GLSL_SAMPLER_DIM_BUF; }
|                  T_DIM_EXTERNAL        { $$ = GLSL_SAMPLER_DIM_EXTERNAL; }
|                  T_DIM_EXTERNAL_2D_Y2Y { $$ = GLSL_SAMPLER_DIM_EXTERNAL_2D_Y2Y; }
|                  T_DIM_MS              { $$ = GLSL_SAMPLER_DIM_MS; }
|                  T_DIM_SUBPASS         { $$ = GLSL_SAMPLER_DIM_SUBPASS; }
|                  T_DIM_SUBPASS_MS      { $$ = GLSL_SAMPLER_DIM_SUBPASS_MS; }

arg:               T_PARAM_ARG { $$ = param_arg($1); }
|                  T_PARAM_SSA { $$ = ssa_arg($1); }

/* Just giving some names to various places identifiers are used in hopes
 * of making the grammar more readable:
 */
alu_type:          flex_identifier
tex_src_type:      flex_identifier
intr_cidx_type:    flex_identifier

/* A bit of a hack, mainly to deal with conflicts between tex instruction
 * names and tex_src_type names, by allowing some conflicts.  Each of the
 * token types maps to <str> so this works out:
 */
flex_identifier:   T_IDENTIFIER
|                  T_ALU
|                  T_TEX
|                  T_INTRINSIC

uinteger:          T_INT        { $$ = $1; }
|                  T_HEX        { $$ = $1; }

integer:           uinteger     { $$ = $1; }
|                  '-' uinteger { $$ = -$2; }
