/*
 * Copyright (c) 2026 Broadcom. All Rights Reserved.
 * The term “Broadcom” refers to Broadcom Inc.
 * and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */

#ifndef SVGA_DXBC_EMIT_H
#define SVGA_DXBC_EMIT_H

#include <stdbool.h>

#include "compiler/shader_enums.h"
#include "svga3d_reg.h"
#include "svga_ureg.h"
#include "VGPU10ShaderTokens.h"

struct svga_context;
struct svga_compile_key;

/**
 * The VGPU10 token emitter, see svga_dxbc_emit.c. It owns the token
 * buffer and the shader signature being built, and knows nothing of NIR.
 */
struct svga_dxbc_emitter;


/* Module lifetime and output: svga_dxbc_module_init() emits the header,
 * svga_dxbc_module_complete() the final RET and the shader length.
 * The token buffer passes to the shader variant through
 * svga_dxbc_get_tokens() and svga_dxbc_module_release().
 */

struct svga_dxbc_emitter *
svga_dxbc_module_init(struct svga_context *svga,
                      mesa_shader_stage unit,
                      unsigned version);

void
svga_dxbc_module_complete(struct svga_dxbc_emitter *emit);

bool
svga_dxbc_out_of_memory(const struct svga_dxbc_emitter *emit);

void
svga_dxbc_get_tokens(struct svga_dxbc_emitter *emit,
                     unsigned *num_tokens, unsigned **tokens);

void
svga_dxbc_get_signature(struct svga_dxbc_emitter *emit, unsigned *retLen,
                        SVGA3dDXShaderSignatureHeader **retSgn);

void
svga_dxbc_module_release(struct svga_dxbc_emitter *emit);

void
svga_dxbc_module_destroy(struct svga_dxbc_emitter *emit);


/* Instructions */

bool
svga_dxbc_emit_instruction_opn(struct svga_dxbc_emitter *emit,
                               unsigned opcode,
                               unsigned num_dsts,
                               const struct svga_ureg_dst *dsts,
                               unsigned num_srcs,
                               const struct svga_ureg_src *srcs);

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
                               const int offsets[3]);

void
svga_dxbc_emit_tg4_instruction(struct svga_dxbc_emitter *emit,
                               VGPU10_OPCODE_TYPE opcode,
                               const struct svga_ureg_dst *dst,
                               const struct svga_ureg_src *texcoord,
                               unsigned resource_index,
                               const struct svga_ureg_src *sampler,
                               const struct svga_ureg_src *ref,
                               const struct svga_ureg_src *offset);

void
svga_dxbc_emit_vmware_double_instruction(struct svga_dxbc_emitter *emit,
                                         VGPU10_VMWARE_OPCODE_TYPE sub_opcode,
                                         const struct svga_ureg_dst *dst,
                                         const struct svga_ureg_src *src);

void
svga_dxbc_emit_resinfo_instruction(struct svga_dxbc_emitter *emit,
                                   const struct svga_ureg_dst *dst,
                                   const struct svga_ureg_src *resource,
                                   const struct svga_ureg_src *lod);

void
svga_dxbc_emit_if_instruction(struct svga_dxbc_emitter *emit,
                              const struct svga_ureg_src *src);

void
svga_dxbc_emit_discard_instruction(struct svga_dxbc_emitter *emit,
                                   const struct svga_ureg_src *src);

void
svga_dxbc_emit_stream_instruction(struct svga_dxbc_emitter *emit,
                                  VGPU10_OPCODE_TYPE opcode, unsigned stream);


/* Temporaries, constants and resources */

void
svga_dxbc_emit_temp_declaration(struct svga_dxbc_emitter *emit,
                                unsigned num_temps);

void
svga_dxbc_emit_temp_count(struct svga_dxbc_emitter *emit, unsigned num_temps);

void
svga_dxbc_emit_indexable_temp_declaration(struct svga_dxbc_emitter *emit,
                                          unsigned index, unsigned size);

void
svga_dxbc_emit_constbuf_declaration(struct svga_dxbc_emitter *emit,
                                    unsigned index, unsigned count);

void
svga_dxbc_emit_immediate_constbuf(struct svga_dxbc_emitter *emit,
                                  unsigned num_immediates,
                                  const union svga_ureg_immediate_data *imm);

void
svga_dxbc_emit_rawbuf_declaration(struct svga_dxbc_emitter *emit,
                                  unsigned index);

void
svga_dxbc_emit_sampler_declaration(struct svga_dxbc_emitter *emit,
                                   unsigned sampler_declared);

void
svga_dxbc_emit_resource_declaration(struct svga_dxbc_emitter *emit,
                                    unsigned resource_declared,
                                    const VGPU10_RESOURCE_DIMENSION *dim,
                                    const VGPU10_RESOURCE_RETURN_TYPE
                                       *return_type,
                                    const unsigned *num_samples);


/* Inputs, outputs and the shader signature */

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
                                 SVGA3dDXSignatureSemanticName sgnName);

void
svga_dxbc_emit_output_declaration(struct svga_dxbc_emitter *emit,
                                  VGPU10_OPCODE_TYPE type, unsigned index,
                                  VGPU10_SYSTEM_NAME name,
                                  unsigned writemask,
                                  unsigned count,
                                  bool addIndexRange,
                                  bool addSignature,
                                  SVGA3dDXSignatureSemanticName sgnName);

void
svga_dxbc_add_shader_output_signature(struct svga_dxbc_emitter *emit,
                                      unsigned index,
                                      unsigned writemask,
                                      SVGA3dDXSignatureSemanticName sgnName);

void
svga_dxbc_add_patch_constant_signature(struct svga_dxbc_emitter *emit,
                                       unsigned index,
                                       unsigned writemask,
                                       SVGA3dDXSignatureSemanticName sgnName);

void
svga_dxbc_emit_fragdepth_output_declaration(struct svga_dxbc_emitter *emit);

void
svga_dxbc_emit_samplemask_output_declaration(struct svga_dxbc_emitter *emit);


/* Per-stage properties */

void
svga_dxbc_emit_gs_property(struct svga_dxbc_emitter *emit,
                           VGPU10_PRIMITIVE prim_type,
                           unsigned out_vertex_count,
                           unsigned invocations);

void
svga_dxbc_emit_gs_prim_topology_property(
   struct svga_dxbc_emitter *emit, VGPU10_PRIMITIVE_TOPOLOGY prim_topology);

void
svga_dxbc_emit_stream_declaration(struct svga_dxbc_emitter *emit,
                                  unsigned stream);

void
svga_dxbc_emit_cs_thread_group_decl(struct svga_dxbc_emitter *emit,
                                    unsigned width,
                                    unsigned height,
                                    unsigned depth);

void
svga_dxbc_emit_hull_shader_declarations(struct svga_dxbc_emitter *emit,
                                        const struct svga_compile_key *key);

void
svga_dxbc_emit_hull_shader_phase(struct svga_dxbc_emitter *emit,
                                 VGPU10_OPCODE_TYPE opcode);

void
svga_dxbc_emit_domain_shader_declarations(struct svga_dxbc_emitter *emit,
                                          unsigned vertices_per_patch,
                                          enum mesa_prim prim_mode);

void
svga_dxbc_set_force_early_depth_stencil(struct svga_dxbc_emitter *emit);

void
svga_dxbc_emit_cs_memory_decl(struct svga_dxbc_emitter *emit,
                              unsigned byte_count,
                              bool globally_coherent);
void
svga_dxbc_emit_sync_instruction(struct svga_dxbc_emitter *emit,
                                bool threads_in_group,
                                bool thread_group_shared,
                                bool uav_memory_group,
                                bool uav_memory_global);

void
svga_dxbc_emit_uav_typed_declaration(struct svga_dxbc_emitter *emit,
                                     unsigned uav_index,
                                     VGPU10_RESOURCE_DIMENSION dim,
                                     VGPU10_RESOURCE_RETURN_TYPE return_type,
                                     bool globally_coherent);

void
svga_dxbc_emit_uav_raw_declaration(struct svga_dxbc_emitter *emit,
                                   unsigned uav_index,
                                   VGPU10_RESOURCE_DIMENSION dim,
                                   bool globally_coherent,
                                   bool has_counter);
#endif /* SVGA_DXBC_EMIT_H */
