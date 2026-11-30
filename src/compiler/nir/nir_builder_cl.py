template = """\
/*
 * Copyright (c) Qualcomm Technologies, Inc. and/or its susidiaries.
 * SPDX-License-Identifier: MIT
 */

#ifndef _NIR_BUILDER_CL_
#define _NIR_BUILDER_CL_

<%
def src_decl_list(num_srcs, comma=False):
   if num_srcs == 0:
      return '';
   ret = ', '.join('_src' + str(i) for i in range(num_srcs))
   if comma:
      ret += ', '
   return ret;

def instr_arg_list(num_srcs):
   return ', '.join('%' + str(i) for i in range(num_srcs))

def asm_arg_list(num_srcs):
   return ', '.join('"r" (_src' + str(i) + ')' for i in range(num_srcs))
%>

% for name, opcode in sorted(ALU_OPCODES.items()):
#define nir_${name}(_dst, ${src_decl_list(opcode.num_inputs)})  \\\\\n
   __asm__("${name} ${instr_arg_list(opcode.num_inputs + 1)}"   \\\\\n
           : "=r" (*(_dst))                                     \\\\\n
           : ${asm_arg_list(opcode.num_inputs)})
% endfor

% for name, opcode in sorted(INTR_OPCODES.items()):
% if opcode.has_dest:
#define nir_${name}(_dst, ${src_decl_list(opcode.num_srcs, True)}...) \\\\\n
   __asm__("${name} ${instr_arg_list(opcode.num_srcs + 1)} (" #__VA_ARGS__ ")" \\\\\n
           : "=r" (*(_dst))                                     \\\\\n
           : ${asm_arg_list(opcode.num_srcs)})
% else:
#define nir_${name}(${src_decl_list(opcode.num_srcs, True)}...) \\\\\n
   __asm__("${name} ${instr_arg_list(opcode.num_srcs)} (" #__VA_ARGS__ ")" \\\\\n
           : : ${asm_arg_list(opcode.num_srcs)})
% endif
% endfor

#endif /* _NIR_BUILDER_CL_ */"""

from nir_opcodes import opcodes
from nir_intrinsics import INTR_OPCODES
from mako.template import Template

print(Template(template).render(ALU_OPCODES=opcodes, INTR_OPCODES=INTR_OPCODES))
