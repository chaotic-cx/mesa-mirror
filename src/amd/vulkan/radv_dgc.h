/*
 * Copyright © 2024 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef RADV_DGC_H
#define RADV_DGC_H

#include "compiler/shader_enums.h"

#include "radv_constants.h"

#include "vk_device_generated_commands.h"

struct radv_cmd_buffer;
struct radv_device;

struct radv_indirect_command_layout {
   struct vk_indirect_command_layout vk;

   uint64_t push_constant_mask;
   uint32_t push_constant_offsets[MAX_PUSH_CONSTANTS_SIZE / 4];
   uint64_t sequence_index_mask;

   VkPipelineLayout pipeline_layout;
   VkPipeline pipeline;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(radv_indirect_command_layout, vk.base, VkIndirectCommandsLayoutEXT,
                               VK_OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT)

struct radv_indirect_execution_set {
   struct vk_object_base base;

   struct radeon_winsys_bo *bo;
   uint64_t va;
   uint8_t *mapped_ptr;

   uint32_t stride;

   uint32_t cs_num_dw;
   bool uses_grid_base_sgpr;
   bool uses_upload_sgpr;
   bool uses_indirect_descriptors_sgpr;
   bool uses_cs_state_sgpr;
   uint16_t push_constant_size;

   uint32_t compute_scratch_size_per_wave;
   uint32_t compute_scratch_waves;

   bool descriptor_heap;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(radv_indirect_execution_set, base, VkIndirectExecutionSetEXT,
                               VK_OBJECT_TYPE_INDIRECT_EXECUTION_SET_EXT);

#define RADV_DGC_EIV2_MAX_MEMCPY 7 /* the counts are 3-bit fields */

enum radv_dgc_eiv2_stage {
   RADV_DGC_EIV2_STAGE_GS_OR_CS,
   RADV_DGC_EIV2_STAGE_PS,
   RADV_DGC_EIV2_STAGE_COUNT,
};

struct radv_dgc_eiv2_memcpy {
   uint16_t src_offset; /* bytes */
   uint16_t dst_offset; /* bytes */
   uint16_t size;       /* dwords */
};

/* How a DGC execution maps to PKT3_EXECUTE_INDIRECT_V2. User SGPRs are dword offsets from
 * SI_SH_REG_OFFSET, 0 means unused.
 */
struct radv_dgc_eiv2_info {
   bool compute;
   uint8_t operation;
   uint32_t args_offset;

   bool fetch_index_attributes;
   uint32_t index_attributes_offset;

   /* Sequence dwords copied to user SGPRs, with one table of destinations per HW stage. */
   uint32_t userdata_offset;
   uint32_t userdata_dw_count;
   uint32_t userdata_stage_mask;
   uint16_t userdata_regs[RADV_DGC_EIV2_STAGE_COUNT][32];

   /* Push constants in memory: the CP copies them for every sequence, updates the copy with the
    * dwords of the sequence and points the push constant SGPRs to it.
    */
   uint32_t pc_size;
   uint32_t num_spill_regs;
   uint16_t spill_regs[RADV_DGC_EIV2_STAGE_COUNT];
   uint32_t init_count;
   uint32_t update_count;
   struct radv_dgc_eiv2_memcpy init[RADV_DGC_EIV2_MAX_MEMCPY];
   struct radv_dgc_eiv2_memcpy update[RADV_DGC_EIV2_MAX_MEMCPY];

   /* SGPRs that receive the sequence index. */
   uint32_t command_index_stage_mask;
   uint16_t command_index_regs[RADV_DGC_EIV2_STAGE_COUNT];

   uint16_t start_vertex_reg;
   uint16_t start_instance_reg;
   uint16_t draw_id_reg;
   bool wave32;
};

uint32_t radv_dgc_get_buffer_alignment(const struct radv_device *device);

uint32_t radv_get_indirect_main_cmdbuf_offset(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);
uint32_t radv_get_indirect_ace_cmdbuf_offset(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);

uint32_t radv_get_indirect_main_cmdbuf_size(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);
uint32_t radv_get_indirect_ace_cmdbuf_size(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);

uint32_t radv_get_indirect_main_trailer_offset(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);
uint32_t radv_get_indirect_ace_trailer_offset(const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);

void radv_prepare_dgc(struct radv_cmd_buffer *cmd_buffer, const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo,
                      struct radv_cmd_buffer *state_cmd_buffer, bool cond_render_enabled);

bool radv_use_dgc_predication(struct radv_cmd_buffer *cmd_buffer,
                              const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo);

bool radv_dgc_get_eiv2_info(const struct radv_cmd_buffer *cmd_buffer,
                            const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo, struct radv_dgc_eiv2_info *eiv2);

void radv_dgc_emit_eiv2(struct radv_cmd_buffer *cmd_buffer, const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo,
                        const struct radv_dgc_eiv2_info *eiv2, uint64_t pc_va, bool bop_after_draw);

struct radv_shader *radv_dgc_get_shader(const VkGeneratedCommandsPipelineInfoEXT *pipeline_info,
                                        const VkGeneratedCommandsShaderInfoEXT *eso_info, mesa_shader_stage stage);

#endif /* RADV_DGC_H */
