/*
 * Copyright © 2026 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef BXM_8_256_H
#define BXM_8_256_H

#include <stdbool.h>

#include "pvr_device_info.h"

#define PVR_DEVICE_IDENT_35_V_408_101 \
   .device_id = 0x35010101, .series_name = "B-Series", \
   .public_name = "BXM-8-256", .arch = PVR_DEVICE_ARCH_VOLCANIC

static const struct pvr_device_features pvr_device_features_35_V_408_101 = {
   .has_astc = true,
   .has_cluster_grouping = true,
   .has_compute = true,
   .has_compute_morton_capable = true,
   .has_compute_overlap = true,
   .has_eight_output_registers = true,
   .has_fbcdc_algorithm = true,
   .has_gs_rta_support = true,
   .has_isp_max_tiles_in_flight = true,
   .has_isp_samples_per_pixel = true,
   .has_max_instances_per_pds_task = true,
   .has_max_multisample = true,
   .has_max_usc_tasks = true,
   .has_num_clusters = true,
   .has_pbe_filterable_f16 = true,
   .has_pbe_stride_align_1pixel = true,
   .has_pbe_yuv = true,
   .has_pds_ddmadt = true,
   .has_slc_cache_line_size_bits = true,
   .has_tile_per_usc = true,
   .has_tile_size_x = true,
   .has_tile_size_y = true,
   .has_tpu_array_textures = true,
   .has_tpu_border_colour_enhanced = true,
   .has_tpu_dm_global_registers = true,
   .has_tpu_extended_integer_lookup = true,
   .has_tpu_image_state_v2 = true,
   .has_tpu_parallel_instances = true,
   .has_transform_feedback_query_bits = true,
   .has_unified_store_depth = true,
   .has_usc_itrsmp = true,
   .has_usc_itrsmp_enhanced = true,
   .has_usc_itr_parallel_instances = true,
   .has_usc_min_output_registers_per_pix = true,
   .has_usc_slots = true,
   .has_uvs_banks = true,
   .has_uvs_pba_entries = true,
   .has_uvs_vtx_entries = true,
   .has_vdm_cam_size = true,
   .has_zls_subtile = true,

   .fbcdc_algorithm = 4U,
   .isp_max_tiles_in_flight = 4U,
   .isp_samples_per_pixel = 2U,
   .max_instances_per_pds_task = 128U,
   .max_multisample = 8U,
   .max_usc_tasks = 61U,
   .num_clusters = 1U,
   .slc_cache_line_size_bits = 1024U,
   .tile_size_x = 32U,
   .tile_size_y = 32U,
   .tpu_parallel_instances = 8U,
   .transform_feedback_query_bits = 32U,
   .unified_store_depth = 256U,
   .usc_itr_parallel_instances = 32U,
   .usc_min_output_registers_per_pix = 2U,
   .usc_slots = 48U,
   .uvs_banks = 8U,
   .uvs_pba_entries = 320U,
   .uvs_vtx_entries = 288U,
   .vdm_cam_size = 128U,
};

static const struct pvr_device_enhancements pvr_device_enhancements_35_3_408_101 = { 0 };

static const struct pvr_device_quirks pvr_device_quirks_35_3_408_101 = {
   .has_brn70165 = true,
   .has_brn74056 = true,
};

static const struct pvr_device_info pvr_device_info_35_3_408_101 = {
   .ident = {
      PVR_DEVICE_IDENT_35_V_408_101,
      .b = 35,
      .v = 3,
      .n = 408,
      .c = 101,
   },
   .features = pvr_device_features_35_V_408_101,
   .enhancements = pvr_device_enhancements_35_3_408_101,
   .quirks = pvr_device_quirks_35_3_408_101,
};

#endif /* BXM_8_256_H */
