/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pdsc_vertex.h"

#include "pdsc/pdsc.h"
#include "pdsc/pdsc_internal.h"
#include "pdsc/pdsc_isa.h"
#include "pdsc/pdsc_isa_pack.h"

#include "common/pvr_iface.h"

#include <stdbool.h>
#include <stdint.h>

/* PDSC vertex_shader patch IDs */
enum pvr_vertex_shader_id {
   PVR_VERTEX_SHADER_ID_DOUTU,

   /** For writing out the Vertex Index or Instance ID when requested */
   PVR_VERTEX_SHADER_ID_VERT_INSTANCE_DOUTW,

   PVR_VERTEX_SHADER_ID_INSTANCE_ID_MODIFIER,
   PVR_VERTEX_SHADER_ID_BASE_INSTANCE,

   PVR_VERTEX_SHADER_ID_STREAM_STRIDE,
   PVR_VERTEX_SHADER_ID_STREAM_ADDR,
   PVR_VERTEX_SHADER_ID_STREAM_DDMAD_CTRL,
};

enum pvr_vertex_shader_sa_id {
   PVR_VERTEX_SHADER_SA_ID_DOUTU,
   PVR_VERTEX_SHADER_SA_ID_DMA_CTRL,
   PVR_VERTEX_SHADER_SA_ID_DMA_ADDR,
};

pdsc_program *pdsc_vertex_shader_gen(void *mem_ctx, enum pdsc_feature features)
{
   /* assumes we have ddmadt support and a single stream and a single element */
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "vertex_shader");

   ALLOC_CONST32(p,
                 instance_id_modifier,
                 PVR_VERTEX_SHADER_ID_INSTANCE_ID_MODIFIER);

   ALLOC_CONST32(p, stride, PVR_VERTEX_SHADER_ID_STREAM_STRIDE);
   ALLOC_CONST64(p, addr, PVR_VERTEX_SHADER_ID_STREAM_ADDR);
   ALLOC_CONST64(p, ctrl, PVR_VERTEX_SHADER_ID_STREAM_DDMAD_CTRL);

   DECL_TEMP32_ALIAS(p, vertex_id, PDSC_PRE_TEMP_VS_VERTEX_ID);
   DECL_TEMP32_ALIAS(p, instance_id, PDSC_PRE_TEMP_VS_INSTANCE_ID);

   ALLOC_TEMP64(p, tzero64);
   pdsc_limm(p, pdsc_ref_lo32(tzero64), pdsc_ref_imm(0));
   pdsc_limm(p, pdsc_ref_hi32(tzero64), pdsc_ref_imm(0));

   pdsc_add32(p, instance_id, instance_id, instance_id_modifier);

   pdsc_ddmad(p, stride, vertex_id, addr, ctrl);

   pdsc_ref vert_instance = pdsc_ref_64_2x32(vertex_id, instance_id);
   pdsc_doutw(p,
              vert_instance,
              PVR_VERTEX_SHADER_ID_VERT_INSTANCE_DOUTW,
              pdsc_ref_null(),
              false);
   pdsc_doutu(p,
              PVR_VERTEX_SHADER_ID_DOUTU,
              false,
              .mods.cc = true,
              .mods.end = true);

   pdsc_halt(p);

   return p;
}

void pdsc_patch_vertex_shader(pdsc_program *p,
                              uint32_t stream_count,
                              uint64_t stream_addr,
                              uint32_t stride,
                              bool writeout,
                              uint16_t reg,
                              uint32_t temps,
                              uint64_t addr,
                              uint32_t *const_buffer)
{
   struct pdsc_ddmad_src3 ddmad = {
      .last_issue = false,
      .store_dest = PDSC_STORE_DEST_UNIFIED,
      .cmode = PDSC_CMODE_LD_CACHED,
      .bsize = stream_count,
   };

   struct pdsc_doutw_src1 doutw = {
      .last_issue = true,
      .store_dest = PDSC_STORE_DEST_UNIFIED,
      .cmode = PDSC_CMODE_LD_BYPASS,
      .ao = reg,
      .bsize = writeout ? PDSC_DOUTW_BSIZE_UPPER : PDSC_DOUTW_BSIZE_NONE,
   };

   struct pdsc_doutu_src0 doutu = {
      .dual_phase = false,
      .temps = temps,
      .sample_rate = PDSC_DOUTU_SAMPLE_RATE_INSTANCE,
      .exe_off = addr,
   };

   pdsc_patch patches[] = {
      {
         .patch_id = PVR_VERTEX_SHADER_ID_STREAM_DDMAD_CTRL,
         .value = pdsc_ddmad_src3_pack(p, &ddmad),
      },
      {
         .patch_id = PVR_VERTEX_SHADER_ID_STREAM_ADDR,
         .value = stream_addr,
      },
      {
         .patch_id = PVR_VERTEX_SHADER_ID_STREAM_STRIDE,
         .value = stride,
      },
      {
         .patch_id = PVR_VERTEX_SHADER_ID_VERT_INSTANCE_DOUTW,
         .value = pdsc_doutw_src1_pack(p, &doutw),
      },
      {
         .patch_id = PVR_VERTEX_SHADER_ID_DOUTU,
         .value = pdsc_doutu_src0_pack(p, &doutu),
      },
   };

   pdsc_patch_program(p, ARRAY_SIZE(patches), patches, const_buffer);
}

pdsc_program *pdsc_vertex_shader_sa_gen(void *mem_ctx,
                                        enum pdsc_feature features)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "vertex_shader");

   /* we assume we have ERN 45493 */
   pdsc_doutd(p,
              PVR_VERTEX_SHADER_SA_ID_DMA_ADDR,
              PVR_VERTEX_SHADER_SA_ID_DMA_CTRL,
              false);
   pdsc_doutu(p, PVR_VERTEX_SHADER_SA_ID_DOUTU, false, .mods.end = true);
   return p;
}

void pdsc_patch_vertex_shader_sa(pdsc_program *p,
                                 uint32_t shareds,
                                 uint64_t shareds_addr,
                                 uint32_t temps,
                                 uint64_t addr,
                                 uint32_t *const_buffer)
{
   struct pdsc_doutd_src0 doutd_addr = {
      .slcmode = PDSC_SLC_MODE_LD_CACHED,
      .ccpri = 0,
      .ccslc = PDSC_CCSLC_LD_NORMAL,
      .ccmcu = PDSC_CCMCU_LD_NORMAL,
      .doffset = 0,
      .sbase = shareds_addr,
   };

   struct pdsc_doutd_src1 doutd = {
      .last_issue = true,
      .store_dest = PDSC_STORE_DEST_COMMON,
      .cmode = PDSC_CMODE_LD_CACHED,
      .ao = 0,
      .bsize = shareds,
   };

   struct pdsc_doutu_src0 doutu = {
      .dual_phase = false,
      .temps = temps,
      .sample_rate = PDSC_DOUTU_SAMPLE_RATE_INSTANCE,
      .exe_off = addr,
   };

   pdsc_patch patches[] = {
      {
         .patch_id = PVR_VERTEX_SHADER_SA_ID_DOUTU,
         .value = pdsc_doutu_src0_pack(p, &doutu),
      },
      {
         .patch_id = PVR_VERTEX_SHADER_SA_ID_DMA_ADDR,
         .value = pdsc_doutd_src0_pack(p, &doutd_addr),
      },
      {
         .patch_id = PVR_VERTEX_SHADER_SA_ID_DMA_CTRL,
         .value = pdsc_doutd_src1_pack(p, &doutd),
      },
   };

   pdsc_patch_program(p, ARRAY_SIZE(patches), patches, const_buffer);
}
