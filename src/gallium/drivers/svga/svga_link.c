/*
 * Copyright (c) 2013-2024 Broadcom. All Rights Reserved.
 * The term “Broadcom” refers to Broadcom Inc.
 * and/or its subsidiaries.
 * SPDX-License-Identifier: MIT
 */


#include "svga_context.h"
#include "svga_shader.h"
#include "svga_link.h"
#include "svga_debug.h"

#include "tgsi/tgsi_scan.h"
#include "tgsi/tgsi_strings.h"


#define INVALID_INDEX 255


/**
 * Examine input and output shaders info to link outputs from the
 * output shader to inputs from the input shader.
 * Basically, we'll remap input shader's input slots to new numbers
 * based on semantic name/index of the outputs from the output shader.
 */
void
svga_link_shaders(struct svga_shader_info *out_info,
                  struct svga_shader_info *in_info,
                  struct shader_linkage *linkage)
{
   unsigned i, free_slot;

   for (i = 0; i < ARRAY_SIZE(linkage->input_map); i++) {
      linkage->input_map[i] = INVALID_INDEX;
   }

   for (i = 0; i < ARRAY_SIZE(linkage->prevShader.output_map); i++) {
      linkage->prevShader.output_map[i] = INVALID_INDEX;
   }

   /* Assign input slots for input shader inputs.
    * Basically, we want to use the same index for the output shader's outputs
    * and the input shader's inputs that should be linked together.
    * We'll modify the input shader's inputs to match the output shader.
    */
   assert(in_info->num_inputs <=
          ARRAY_SIZE(in_info->input_semantic_name));

   if (out_info == NULL) {
      for (i = 0; i < in_info->num_inputs; i++) {
         linkage->input_map[i] = i;
      }
      free_slot = in_info->num_inputs + 1;
   }
   else {
      /* free register index that can be used for built-in varyings */
      free_slot = out_info->num_outputs + 1;

      for (i = 0; i < in_info->num_inputs; i++) {
         uint8_t sem_name = in_info->input_semantic_name[i];
         uint8_t sem_index = in_info->input_semantic_index[i];

         /* search output shader outputs for same item */
         for (unsigned j = 0; j < out_info->num_outputs; j++) {
            enum tgsi_semantic out_sem_name = out_info->output_semantic_name[j];
            enum tgsi_semantic in_sem_name = sem_name;
            assert(j < ARRAY_SIZE(out_info->output_semantic_name));
            /* On VGPU9, TGSI_SEMANTIC_TEXCOORD and GSI_SEMANTIC_GENERIC both
             * map to SVGA3D_DECLUSAGE_TEXCOORD hardware registers and share
             * the same remap table */
            if (out_sem_name == TGSI_SEMANTIC_TEXCOORD)
               out_sem_name = TGSI_SEMANTIC_GENERIC;
            if (in_sem_name == TGSI_SEMANTIC_TEXCOORD)
               in_sem_name = TGSI_SEMANTIC_GENERIC;
            if (out_sem_name == in_sem_name &&
               out_info->output_semantic_index[j] == sem_index) {
               linkage->input_map[i] = j;
               linkage->prevShader.output_map[j] = i;
               break;
            }
         }

        /**
          * The clip distance inputs come from the output shader's
          * clip distance shadow copy, so mark the input index to match
          * the index of the shadow copy.
          */
         if (sem_name == VARYING_SLOT_CLIP_DIST0) {
            unsigned out_index = out_info->num_outputs + 1 + sem_index;
            linkage->input_map[i] = out_index;
            linkage->prevShader.output_map[out_index] = i;
            /* make sure free_slot includes this extra output */
            free_slot = MAX2(free_slot, linkage->input_map[i] + 1);
         }
      }

      /* Find the index for position */
      linkage->position_index = 0;
      for (i = 0; i < out_info->num_outputs; i++) {
         if (out_info->output_semantic_name[i] == VARYING_SLOT_POS) {
            linkage->position_index = i;
            break;
         }
      }
      linkage->prevShader.num_outputs = out_info->num_outputs;
   }

   linkage->num_inputs = in_info->num_inputs;

   /* Things like the front-face register are handled here */
   /* TODO nir */
   for (i = 0; i < in_info->num_inputs; i++) {
      if (linkage->input_map[i] == INVALID_INDEX) {
         unsigned j = free_slot++;
         linkage->input_map[i] = j;
         linkage->prevShader.output_map[j] = i;
      }
   }
   linkage->input_map_max = free_slot - 1;

   /* Debug */
   if (SVGA_DEBUG & DEBUG_TGSI) {
      uint64_t reg = 0;
      uint64_t one = 1;

      debug_printf(
      "### linkage info: num_inputs=%d input_map_max=%d prevShader.num_outputs=%d\n",
                   linkage->num_inputs, linkage->input_map_max,
                   linkage->prevShader.num_outputs);

      for (i = 0; i < linkage->num_inputs; i++) {

         assert(linkage->input_map[i] != INVALID_INDEX);

         debug_printf("   input[%d] slot %u  sem_name %d  sem_index %d\n",
                      i,
                      linkage->input_map[i],
                      in_info->input_semantic_name[i],
                      in_info->input_semantic_index[i]);

         /* make sure no repeating register index */
         assert((reg & (one << linkage->input_map[i])) == 0);
         reg |= one << linkage->input_map[i];
      }
   }
}
