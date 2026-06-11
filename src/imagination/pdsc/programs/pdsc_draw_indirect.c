/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#include "pdsc_draw_indirect.h"

#include "pdsc/pdsc.h"
#include "pdsc/pdsc_internal.h"
#include "pdsc/pdsc_isa_pack.h"

#include "common/pvr_iface.h"

#include <stdbool.h>
#include <stdint.h>

enum pvr_draw_indirect_patch_id {
   PVR_DRAW_INDIRECT_PATCH_ID_NUM_VIEWS,

   /* Draw programs reset or increment the current draw ID. If we want to reset
    * the draw id, (first draw) we set this to 0, otherwise 0xffffffff.
    */
   PVR_DRAW_INDIRECT_PATCH_ID_DRAW_ID_STORE_MASK,

   PVR_DRAW_INDIRECT_PATCH_ID_BUFFER_LOAD,
   PVR_DRAW_INDIRECT_PATCH_ID_VDM_STORE,
   PVR_DRAW_INDIRECT_PATCH_ID_FLUSH_LOAD,
};

enum pvr_draw_indirect_ref_id {
   PVR_DRAW_INDIRECT_REF_ID_BUFFER_LOAD,
   PVR_DRAW_INDIRECT_REF_ID_VDM_STORE,
   PVR_DRAW_INDIRECT_REF_ID_FLUSH_LOAD,
};

#define PVR_DRAW_ID_STORE_MASK_RESET (0)
#define PVR_DRAW_ID_STORE_MASK_INCREMENT (UINT32_MAX)

enum pvr_draw_indexed_indirect_patch_id {
   PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_HEADER,
   PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_INDEX_BUFFER,
   PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_STRIDE,

   PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_NUM_VIEWS,

   /* Draw programs reset or increment the current draw ID. If we want to reset
    * the draw id, (first draw) we set this to 0, otherwise 0xffffffff.
    */
   PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_DRAW_ID_STORE_MASK,

   PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_BUFFER_LOAD,
   PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_VDM_STORE,
   PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_FLUSH_LOAD,
};

enum pvr_draw_indexed_indirect_ref_id {
   PVR_DRAW_INDEXED_INDIRECT_REF_ID_BUFFER_LOAD,
   PVR_DRAW_INDEXED_INDIRECT_REF_ID_VDM_STORE,
   PVR_DRAW_INDEXED_INDIRECT_REF_ID_FLUSH_LOAD,
};

/* we only ever emit the following index list words:
 * word 0: the header (this is always emitted but not by PDS for arrays variant)
 * word 1: index addr lo (this is emitted only for the draw elements variant)
 * word 2: index count (this is always emitted)
 * word 3: instance count (this is always emitted)
 * word 4: index offset (this is only emitted for indirect variants?)
 *
 * first instance and vertex are not handled by the VDM state. They are instead
 * handled in PDS in order to deal with multiview as simply a product of more
 * instances for every view index. (TODO: investigate using the HW state)
 *
 * each PDS program handles the two different vulkan draw command variants.
 * The draw arrays program handles the arrays variant:
 * word 0: vertex count
 * word 1: instance count
 * word 2: first vertex
 * word 3: first instance
 *
 * The draw elements program handles the indexed variant:
 * word 0: index count
 * word 1: instance count
 * word 2: first index
 * word 3: vertex offset (notably signed)
 * word 4: first instance
 */

static pdsc_program *
pdsc_draw_indirect_gen(void *mem_ctx, enum pdsc_feature features, uint8_t align)
{
   pdsc_program *p = pdsc_program_create(mem_ctx, features, "draw_indirect");
   ALLOC_CONST32(p, num_views, PVR_DRAW_INDIRECT_PATCH_ID_NUM_VIEWS);
   ALLOC_CONST32(p,
                 draw_id_mask,
                 PVR_DRAW_INDIRECT_PATCH_ID_DRAW_ID_STORE_MASK);
   ALLOC_TEMP64(p, zero);
   ALLOC_TEMP32(p, one);
   /* Generic 64bit temporary used by ops that need a 64bit temp src or dst */
   ALLOC_TEMP64(p, temp64);

   pdsc_zero64(p, zero);
   pdsc_limm(p, one, pdsc_ref_imm(1));

   DECL_PTEMP32(p, first_vertex_ptemp, PVR_VDM_PTEMP_BASE_VERTEX);
   DECL_PTEMP32(p, first_instance_ptemp, PVR_VDM_PTEMP_BASE_INSTANCE);
   DECL_PTEMP32(p, draw_id, PVR_VDM_PTEMP_DRAW_INDEX);

   /* The vulkan draw indirect command is a 4 word struct containing the
    * draw information. This structure has a single word alignment. The PDS
    * Can only handle 4 word alignments. We need to handle unaligned loads
    * by making extra space in the load buffer.
    *
    * When performing the load itself we want the command to always be loaded
    * at the same point. If the load is missaligned by 0 words. we need to
    * offset the load location by nothing, if the load is missaligned by 1
    * then we must use the base temporary - 1 to get the base to match up.
    *
    * draw_indirect_command[0..3] = void;
    * draw_indirect_command[3..7] = VkDrawIndirectCommand;
    */
   ALLOC_TEMP64_ARRAY(p, draw_indirect_command, 4);
   pdsc_ref refs[] = {
      pdsc_ref_lo32(pdsc_ref_elem64(draw_indirect_command, 0)),
      pdsc_ref_hi32(pdsc_ref_elem64(draw_indirect_command, 0)),
      pdsc_ref_lo32(pdsc_ref_elem64(draw_indirect_command, 1)),
      pdsc_ref_hi32(pdsc_ref_elem64(draw_indirect_command, 1)),
      pdsc_ref_lo32(pdsc_ref_elem64(draw_indirect_command, 2)),
      pdsc_ref_hi32(pdsc_ref_elem64(draw_indirect_command, 2)),
      pdsc_ref_lo32(pdsc_ref_elem64(draw_indirect_command, 3)),
      pdsc_ref_hi32(pdsc_ref_elem64(draw_indirect_command, 3)),
   };

   /* The temp offset to counter the alignment happens when packing src0 of the
    * load. The src0.dest field is adjusted by the offset:
    *    src0.dest = buffer_base_ref - (srcaddr & 0b1111)
    */
   pdsc_ld(p,
           draw_indirect_command,
           PVR_DRAW_INDIRECT_REF_ID_BUFFER_LOAD,
           PVR_DRAW_INDIRECT_PATCH_ID_BUFFER_LOAD,
           false);
   pdsc_wdf(p);

   pdsc_ref vertex_count = refs[0 + align];
   pdsc_ref instance_count = refs[1 + align];
   pdsc_ref first_vertex = refs[2 + align];
   pdsc_ref first_instance = refs[3 + align];

   /* These are read by the vertex input PDS programs */
   pdsc_mov32(p, first_vertex_ptemp, first_vertex);
   pdsc_mov32(p, first_instance_ptemp, first_instance);

   pdsc_add32(p, draw_id, draw_id, one);
   /* First of a batch needs to reset the draw id */
   pdsc_mov32(p, pdsc_ref_lo32(temp64), draw_id_mask);
   pdsc_and32(p, pdsc_ref_lo32(temp64), pdsc_ref_lo32(temp64), draw_id);
   pdsc_mov32(p, draw_id, pdsc_ref_lo32(temp64));

   /* Since indexing starts at one on the hardware, if the instance count is 0
    * then we must set the vertex count to 0 to prevent that one instance from
    * doing anything.
    */
   pdsc_setc(p, PDSC_PRED_P0);
   pdsc_limm(p, pdsc_ref_hi32(temp64), pdsc_ref_imm(0));
   pdsc_mov32(p, pdsc_ref_lo32(temp64), instance_count);
   pdsc_cmp(p, temp64, pdsc_ref_imm(0), .cop = PDSC_COP_EQ);
   pdsc_limm(p, vertex_count, pdsc_ref_imm(0), .cc = true);

   /* The output buffer to be written to the VDM */
   /* Since this is not indexed, we can skip writing any aditional information
    * into the first two words of the VDM,
    * index_list[2..3] : vdm[0..3]
    */
   ALLOC_TEMP32_ARRAY(p, vdm, 3);
   pdsc_ref vdm_index_count = pdsc_ref_elem32(vdm, 0);
   pdsc_ref vdm_instance_count = pdsc_ref_elem32(vdm, 1);
   pdsc_ref vdm_index_offset = pdsc_ref_elem32(vdm, 2);

   pdsc_mov32(p, vdm_index_count, vertex_count);

   /* instance count starts at 1, we need to repeat for all the views:
    * vdm[3] = instance_count * num_views - 1
    */
   pdsc_mad(p, temp64, instance_count, num_views, zero);
   pdsc_add32(p, vdm_instance_count, pdsc_ref_lo32(temp64), one, .sna = true);
   pdsc_mov32(p, vdm_index_offset, first_vertex);

   pdsc_st(p,
           vdm,
           PVR_DRAW_INDIRECT_REF_ID_VDM_STORE,
           PVR_DRAW_INDIRECT_PATCH_ID_VDM_STORE,
           false);

   /* In order to flush the VDM write, we read back the data from the VDM stream
    * into this buffer. The contents is discarded.
    */
   ALLOC_TEMP64_ARRAY(p, flush_buffer, 2);
   pdsc_ld(p,
           flush_buffer,
           PVR_DRAW_INDIRECT_REF_ID_FLUSH_LOAD,
           PVR_DRAW_INDIRECT_PATCH_ID_FLUSH_LOAD,
           false);
   pdsc_wdf(p);
   pdsc_doutv(p, pdsc_ref_lo32(zero), .end = true);
   return p;
}

static pdsc_program *pdsc_draw_indexed_indirect_gen(void *mem_ctx,
                                                    enum pdsc_feature features,
                                                    uint8_t align)
{
   pdsc_program *p =
      pdsc_program_create(mem_ctx, features, "draw_indexed_indirect");

   /* TODO: do not handle view count like this. Surely it's better to do more
    * draws than increase the index count
    */
   ALLOC_CONST32(p, num_views, PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_NUM_VIEWS);
   ALLOC_CONST32(p,
                 draw_id_mask,
                 PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_DRAW_ID_STORE_MASK);
   ALLOC_CONST64(p,
                 index_buffer,
                 PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_INDEX_BUFFER);
   ALLOC_CONST32(p, index_stride, PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_STRIDE);
   ALLOC_CONST32(p, header, PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_HEADER);
   ALLOC_TEMP64(p, zero);
   ALLOC_TEMP32(p, one);
   pdsc_limm(p, one, pdsc_ref_imm(1));
   pdsc_zero64(p, zero);

   DECL_PTEMP32(p, first_vertex_ptemp, PVR_VDM_PTEMP_BASE_VERTEX);
   DECL_PTEMP32(p, first_instance_ptemp, PVR_VDM_PTEMP_BASE_INSTANCE);
   DECL_PTEMP32(p, draw_id, PVR_VDM_PTEMP_DRAW_INDEX);

   ALLOC_TEMP64(p, temp64);

   ALLOC_TEMP64_ARRAY(p, draw_indirect_command, 4);
   pdsc_ref refs[] = {
      pdsc_ref_lo32(pdsc_ref_elem64(draw_indirect_command, 0)),
      pdsc_ref_hi32(pdsc_ref_elem64(draw_indirect_command, 0)),
      pdsc_ref_lo32(pdsc_ref_elem64(draw_indirect_command, 1)),
      pdsc_ref_hi32(pdsc_ref_elem64(draw_indirect_command, 1)),
      pdsc_ref_lo32(pdsc_ref_elem64(draw_indirect_command, 2)),
      pdsc_ref_hi32(pdsc_ref_elem64(draw_indirect_command, 2)),
      pdsc_ref_lo32(pdsc_ref_elem64(draw_indirect_command, 3)),
      pdsc_ref_hi32(pdsc_ref_elem64(draw_indirect_command, 3)),
   };

   pdsc_ld(p,
           draw_indirect_command,
           PVR_DRAW_INDEXED_INDIRECT_REF_ID_BUFFER_LOAD,
           PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_BUFFER_LOAD,
           false);
   pdsc_wdf(p);

   pdsc_ref index_count = refs[0 + align];
   pdsc_ref instance_count = refs[1 + align];
   pdsc_ref first_index = refs[2 + align];
   pdsc_ref vertex_offset = refs[3 + align];
   pdsc_ref first_instance = refs[4 + align];

   /* These are read by the vertex input PDS programs */
   pdsc_mov32(p, first_vertex_ptemp, vertex_offset);
   pdsc_mov32(p, first_instance_ptemp, first_instance);

   pdsc_add32(p, draw_id, draw_id, one);
   /* First of a batch needs to reset the draw id */
   pdsc_mov32(p, pdsc_ref_lo32(temp64), draw_id_mask);
   pdsc_and32(p, pdsc_ref_lo32(temp64), pdsc_ref_lo32(temp64), draw_id);
   pdsc_mov32(p, draw_id, pdsc_ref_lo32(temp64));

   /* header is what dictates policy not us so why are we implementing the
    * mechanism behind that policy?
    */

   /* for the indexed indirect command we need to write the following:
    * word 0: the header. this is needed since it contains the index buffer
    * high bits which change (to what?)
    */
   ALLOC_TEMP32_ARRAY(p, vdm, 5);
   pdsc_ref vdm_header = pdsc_ref_elem32(vdm, 0);
   pdsc_ref vdm_index_buf_lo = pdsc_ref_elem32(vdm, 1);
   pdsc_ref vdm_index_count = pdsc_ref_elem32(vdm, 2);
   pdsc_ref vdm_instance_count = pdsc_ref_elem32(vdm, 3);
   pdsc_ref vdm_index_offset = pdsc_ref_elem32(vdm, 4);

   pdsc_mad(p, temp64, index_stride, first_index, index_buffer);

   pdsc_mov32(p, vdm_header, header);
   pdsc_or32(p, vdm_header, vdm_header, pdsc_ref_hi32(temp64));
   pdsc_mov32(p, vdm_index_buf_lo, pdsc_ref_lo32(temp64));
   pdsc_mov32(p, vdm_index_count, index_count);

   pdsc_mad(p, temp64, instance_count, num_views, zero);
   pdsc_add32(p, vdm_instance_count, pdsc_ref_lo32(temp64), one, .sna = true);

   pdsc_setc(p, PDSC_PRED_P0);
   pdsc_cmp(p, temp64, zero, PDSC_COP_EQ);
   pdsc_limm(p, vdm_index_buf_lo, pdsc_ref_imm(0), .cc = true);
   pdsc_limm(p, vdm_index_count, pdsc_ref_imm(0), .cc = true);

   pdsc_mov32(p, vdm_index_offset, vertex_offset);

   pdsc_st(p,
           vdm,
           PVR_DRAW_INDEXED_INDIRECT_REF_ID_VDM_STORE,
           PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_VDM_STORE,
           false);

   ALLOC_TEMP64_ARRAY(p, flush, 3);
   pdsc_ld(p,
           flush,
           PVR_DRAW_INDEXED_INDIRECT_REF_ID_FLUSH_LOAD,
           PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_FLUSH_LOAD,
           false);
   pdsc_wdf(p);
   pdsc_doutv(p, pdsc_ref_lo32(zero), .end = true);
   return p;
}

#define IMPL_ALIGN(name, n)                                          \
   pdsc_program *pdsc_##name##_##n##_gen(void *mem_ctx,              \
                                         enum pdsc_feature features) \
   {                                                                 \
      return pdsc_##name##_gen(mem_ctx, features, n);                \
   }

#define IMPL_ALIGNS(name) \
   IMPL_ALIGN(name, 0)    \
   IMPL_ALIGN(name, 1)    \
   IMPL_ALIGN(name, 2)    \
   IMPL_ALIGN(name, 3)

IMPL_ALIGNS(draw_indirect)
IMPL_ALIGNS(draw_indexed_indirect)

void pdsc_patch_draw_indirect(pdsc_program *p,
                              struct pdsc_draw_indirect_arguments *args,
                              uint32_t *const_buffer)
{
   pdsc_patch patches[32];
   unsigned patch = 0;
   if (args->index_buffer_addr) {
      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_HEADER,
         .value = args->word0,
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_INDEX_BUFFER,
         .value = args->index_buffer_addr,
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_STRIDE,
         .value = args->index_buffer_stride,
      };

      /* Can we avoid writing the vdm header? */
      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_NUM_VIEWS,
         .value = 1,
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_DRAW_ID_STORE_MASK,
         .value = (args->draw_index == 0) ? 0 : UINT32_MAX,
      };

      struct pdsc_ld64_src0 ld64_src0 = {
         .dest = pdsc_load_ref(p, PVR_DRAW_INDEXED_INDIRECT_REF_ID_BUFFER_LOAD),
         .srcadd = args->indirect_buffer_addr,
         .slcmode = PDSC_SLC_MODE_LD_CACHED,
         .ccpri = 0,
         .ccslc = PDSC_CCSLC_LD_NORMAL,
         .ccmcu = PDSC_CCMCU_LD_NORMAL,

         .cmode = PDSC_CMODE_LD_CACHED,
         .count8 = DIV_ROUND_UP((5 + args->indirect_buffer_align), 2),
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_BUFFER_LOAD,
         .value = pdsc_ld64_src0_pack(p, &ld64_src0),
      };

      struct pdsc_st32_src0 vdm_st_src0 = {
         .src = pdsc_load_ref(p, PVR_DRAW_INDEXED_INDIRECT_REF_ID_VDM_STORE),
         .dstadd = args->vdm_buffer_addr,
         .count4 = 5,
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_VDM_STORE,
         .value = pdsc_st32_src0_pack(p, &vdm_st_src0),
      };

      struct pdsc_ld64_src0 vdm_ld_src0 = {
         .dest = pdsc_load_ref(p, PVR_DRAW_INDEXED_INDIRECT_REF_ID_FLUSH_LOAD),
         .srcadd = args->vdm_buffer_addr,
         .cmode = PDSC_CMODE_LD_BYPASS,
         .count8 = 3,
      };
      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDEXED_INDIRECT_PATCH_ID_FLUSH_LOAD,
         .value = pdsc_ld64_src0_pack(p, &vdm_ld_src0),
      };
   } else {
      /* Can we avoid writing the vdm header? */
      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDIRECT_PATCH_ID_NUM_VIEWS,
         .value = 1,
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDIRECT_PATCH_ID_DRAW_ID_STORE_MASK,
         .value = (args->draw_index == 0) ? 0 : UINT32_MAX,
      };

      struct pdsc_ld64_src0 ld64_src0 = {
         .dest = pdsc_load_ref(p, PVR_DRAW_INDIRECT_REF_ID_BUFFER_LOAD),
         .srcadd = args->indirect_buffer_addr,
         .slcmode = PDSC_SLC_MODE_LD_CACHED,
         .ccpri = 0,
         .ccslc = PDSC_CCSLC_LD_NORMAL,
         .ccmcu = PDSC_CCMCU_LD_NORMAL,

         .cmode = PDSC_CMODE_LD_CACHED,
         .count8 = 2 + (args->indirect_buffer_align / 2),
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDIRECT_PATCH_ID_BUFFER_LOAD,
         .value = pdsc_ld64_src0_pack(p, &ld64_src0),
      };

      struct pdsc_st32_src0 vdm_st_src0 = {
         .src = pdsc_load_ref(p, PVR_DRAW_INDIRECT_REF_ID_VDM_STORE),
         /* we skip writing the header for the non indexed variant */
         .dstadd = args->vdm_buffer_addr + 4,
         .count4 = 3,
      };

      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDIRECT_PATCH_ID_VDM_STORE,
         .value = pdsc_st32_src0_pack(p, &vdm_st_src0),
      };

      struct pdsc_ld64_src0 vdm_ld_src0 = {
         .dest = pdsc_load_ref(p, PVR_DRAW_INDIRECT_REF_ID_FLUSH_LOAD),
         .srcadd = args->vdm_buffer_addr,
         .slcmode = PDSC_SLC_MODE_LD_CACHED,
         .ccpri = 0,
         .ccslc = PDSC_CCSLC_LD_NORMAL,
         .ccmcu = PDSC_CCMCU_LD_NORMAL,
         .cmode = PDSC_CMODE_LD_BYPASS,
         .count8 = 2,
      };
      patches[patch++] = (pdsc_patch){
         .patch_id = PVR_DRAW_INDIRECT_PATCH_ID_FLUSH_LOAD,
         .value = pdsc_ld64_src0_pack(p, &vdm_ld_src0),
      };
   }
   pdsc_patch_program(p, patch, patches, const_buffer);
}
