/*
 * Copyright (c) Qualcomm Technologies, Inc. and/or its susidiaries.
 * SPDX-License-Identifier: MIT
 */

%{
#include <stdlib.h>
#include "nir.h"
#include "nir_builder.h"
#include "vtn_asm.y.h"

#define YY_NO_INPUT
#define YY_NO_UNPUT
#define TOKEN(t)   (vtn_asm_yylval.tok = t)
#define TYPE(n)    (vtn_asm_yylval.type = nir_type_ ## n)
extern YYSTYPE vtn_asm_yylval;
%}

%option noyywrap
%option prefix="vtn_asm_yy"

%%
"\n"                              state.lineno++;
[ \t]                             ; /* ignore whitespace */
";"[^\n]*"\n"                     state.lineno++; /* ignore comments */

 /* Base parameter types:
  *
  * Note that clang does some re-writing, so that %n becomes $n and $n
  * becomes $$n.  So this differs slightly from the syntax used in the
  * __asm__() statement.
  */
"$$"[0-9]+                        vtn_asm_yylval.num = strtol(yytext+2, NULL, 10); return T_PARAM_SSA;
"$"[0-9]+                         vtn_asm_yylval.num = strtol(yytext+1, NULL, 10); return T_PARAM_ARG;

[0-9]*                            vtn_asm_yylval.num = strtoul(yytext, NULL, 0);    return T_INT;
"0x"[0-9a-fA-F]*                  vtn_asm_yylval.num = strtoul(yytext, NULL, 0);    return T_HEX;

 /* Swizzles for alu srcs.  This pattern should match NIR_MAX_VEC_COMPONENTS: */
"."[a-pxyzw]+                     vtn_asm_parse_swizzle(yytext+1); return T_SWIZZLE;

 /* Possible intrinsic bitsizes: */
"b8"                              return TOKEN(T_B8);
"b16"                             return TOKEN(T_B16);
"b32"                             return TOKEN(T_B32);
"b64"                             return TOKEN(T_B64);

 /* Texture sampler "dimensions": */
"1D"                              return TOKEN(T_DIM_1D);
"2D"                              return TOKEN(T_DIM_2D);
"3D"                              return TOKEN(T_DIM_3D);
"Cube"                            return TOKEN(T_DIM_CUBE);
"Rect"                            return TOKEN(T_DIM_RECT);
"Buf"                             return TOKEN(T_DIM_BUF);
"External"                        return TOKEN(T_DIM_EXTERNAL);
"External-2D-Y2Y"                 return TOKEN(T_DIM_EXTERNAL_2D_Y2Y);
"2D-MSAA"                         return TOKEN(T_DIM_MS);
"Subpass"                         return TOKEN(T_DIM_SUBPASS);
"Subpass-MSAA"                    return TOKEN(T_DIM_SUBPASS_MS);

 /* Instructions are specified with a raw string, so we don't have to update
  * the parser when nir instructions are added/removed/renamed:
  */
[a-zA-Z_][a-zA-Z_0-9]*            vtn_asm_yylval.str = ralloc_strdup(state.dead_ctx, yytext); return vtn_asm_identifier_type(yytext);

":"                               return ':';
";"                               return ';';
","                               return ',';
"."                               return '.';
"("                               return '(';
")"                               return ')';
"="                               return '=';

.                                 vtn_asm_fatal("Unknown token: %s", yytext);
%%
