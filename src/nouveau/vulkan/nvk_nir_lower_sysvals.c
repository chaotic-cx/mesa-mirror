/*
 * Copyright © 2026 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include "nvk_cmd_buffer.h"
#include "nvk_device.h"
#include "nvk_physical_device.h"
#include "nvk_shader.h"

#include "nir_builder.h"

struct lower_sysvals_ctx {
   const struct nv_device_info *dev_info;
   bool has_task_shader;
};

static nir_def *
load_root_table(nir_builder *b,
                unsigned num_components, unsigned bit_size,
                uint32_t root_table_offset,
                const struct lower_sysvals_ctx *ctx)
{
   unsigned align_mul = bit_size / 8;
   uint32_t base, cbuf;
   if (nvk_use_hw_root_table(ctx->dev_info,
                             b->shader->info.stage != MESA_SHADER_COMPUTE)) {
      cbuf = NVK_HW_ROOT_TABLE_FIRST_CB +
             root_table_offset / NVK_HW_ROOT_TABLE_SIZE;
      base = root_table_offset % NVK_HW_ROOT_TABLE_SIZE;
   } else {
      cbuf = 0; /* Root table */
      base = root_table_offset;
   }
   return nir_ldc_nv(b, num_components, bit_size,
                     nir_imm_int(b, cbuf),
                     nir_imm_int(b, 0),
                     .align_mul = align_mul,
                     .align_offset = 0,
                     .base = base);
}

static bool
_lower_sysval_to_root_table(nir_builder *b, nir_intrinsic_instr *intrin,
                            uint32_t root_table_offset,
                            const struct lower_sysvals_ctx *ctx)
{
   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *val = load_root_table(b, intrin->def.num_components,
                                  intrin->def.bit_size,
                                  root_table_offset, ctx);

   nir_def_rewrite_uses(&intrin->def, val);

   return true;
}

#define lower_sysval_to_root_table(b, intrin, member, ctx)           \
   _lower_sysval_to_root_table(b, intrin,                            \
                               nvk_root_descriptor_offset(member),   \
                               ctx)

static bool
lower_sysavl_intrin(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   const struct lower_sysvals_ctx *ctx = data;
   mesa_shader_stage stage = b->shader->info.stage;

   switch (intrin->intrinsic) {
   case nir_intrinsic_load_num_workgroups:
      /* We use ISBE.ATTR to pass this from task. */
      if (stage == MESA_SHADER_MESH && ctx->has_task_shader)
         return false;

      if (stage == MESA_SHADER_MESH || stage == MESA_SHADER_TASK)
         return lower_sysval_to_root_table(b, intrin, draw.mesh.group_count, ctx);

      return lower_sysval_to_root_table(b, intrin, cs.group_count, ctx);

   case nir_intrinsic_load_base_workgroup_id:
      if (stage == MESA_SHADER_COMPUTE)
         return lower_sysval_to_root_table(b, intrin, cs.base_group, ctx);

      return false;

   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_first_vertex:
      return lower_sysval_to_root_table(b, intrin, draw.vs.base_vertex, ctx);

   case nir_intrinsic_load_base_instance:
      return lower_sysval_to_root_table(b, intrin, draw.vs.base_instance, ctx);

   case nir_intrinsic_load_draw_id:
      return lower_sysval_to_root_table(b, intrin, draw.draw_index, ctx);

   case nir_intrinsic_load_view_index:
      return lower_sysval_to_root_table(b, intrin, draw.view_index, ctx);

   default:
      return false;
   }
}

bool
nvk_nir_lower_sysvals(nir_shader *nir,
                      const struct nvk_physical_device *pdev,
                      const struct nak_mesh_key *mesh_key)
{
   const struct lower_sysvals_ctx ctx = {
      .dev_info = &pdev->info,
      .has_task_shader = mesh_key && mesh_key->has_task_shader,
   };
   return nir_shader_intrinsics_pass(nir, lower_sysavl_intrin,
                                     nir_metadata_control_flow,
                                     (void *)&ctx);
}
