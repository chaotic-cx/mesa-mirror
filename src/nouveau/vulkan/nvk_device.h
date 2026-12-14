/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#ifndef NVK_DEVICE_H
#define NVK_DEVICE_H 1

#include "nvk_private.h"

#include "nvk_edb_bview_cache.h"
#include "nvk_descriptor_table.h"
#include "nvk_heap.h"
#include "nvk_queue.h"
#include "nvk_upload_queue.h"
#include "vk_device.h"
#include "vk_meta.h"
#include "vk_queue.h"

struct nvk_physical_device;
struct nvkmd_dev;
struct nvkmd_mem;
struct vk_pipeline_cache;

enum nvk_dispatch_table {
   NVK_DEVICE_DISPATCH_TABLE,
   NVK_DISPATCH_TABLE_COUNT,
};

struct nvk_device {
   struct vk_device vk;

   struct nvkmd_dev *nvkmd;

   struct nvk_upload_queue upload;

   struct nvkmd_mem *zero_page;
   struct nvk_descriptor_table images;
   struct nvk_descriptor_table samplers;
   struct nvk_edb_bview_cache edb_bview_cache;
   struct nvk_heap shader_heap;
   struct nvk_heap event_heap;
   struct nvk_heap qmd_heap;
   struct nvkmd_mem *vab_memory;
   uint64_t shader_heap_update_count;

   struct u_printf_ctx printf;

   struct vk_meta_device meta;

   struct nvk_shader *copy_queries;
   struct nvk_shader *copy_indirect;
   struct nvk_shader *clear_r32g32b32;
};

VK_DEFINE_HANDLE_CASTS(nvk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static inline const struct nvk_physical_device *
nvk_device_physical(const struct nvk_device *dev)
{
   return (struct nvk_physical_device *)dev->vk.physical;
}

static inline struct nvk_physical_device *
nvk_device_physical_mut(struct nvk_device *dev)
{
   return (struct nvk_physical_device *)dev->vk.physical;
}

VkResult nvk_device_init_meta(struct nvk_device *dev);
void nvk_device_finish_meta(struct nvk_device *dev);

#endif
