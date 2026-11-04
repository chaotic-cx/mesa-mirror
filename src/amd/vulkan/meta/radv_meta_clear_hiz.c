/*
 * Copyright © 2025 Valve Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "nir/radv_meta_nir.h"
#include "radv_entrypoints.h"
#include "radv_meta.h"

static void
radv_compute_clear_hiz(struct radv_cmd_buffer *cmd_buffer, struct radv_image *image,
                       const VkImageSubresourceRange *range, uint32_t value)
{
   const struct radv_meta_cs_blit_info info = {
      /* Other fields are unused by HiZ clears. */
      .dst_image = image,
   };

   struct radv_meta_cs_blit_region region = {
      .dst_offset.z = range->baseArrayLayer,
      .dst_extent.z = vk_image_subresource_layer_count(&image->vk, range),
   };

   for (uint32_t l = 0; l < vk_image_subresource_level_count(&image->vk, range); l++) {
      /* Other fields are unused by HiZ clears. */
      region.dst_level = range->baseMipLevel + l;

      /* This must be the full extent of the Z image, not the HiZ image. */
      region.dst_extent.x = u_minify(image->vk.extent.width, region.dst_level);
      region.dst_extent.y = u_minify(image->vk.extent.height, region.dst_level);

      radv_meta_cs_clear_gfx12_hiz(cmd_buffer, &info, &region, &value);
   }
}

static void
radv_sdma_clear_hiz(struct radv_cmd_buffer *cmd_buffer, struct radv_image *image, const VkImageSubresourceRange *range,
                    uint32_t value)
{
   const struct radv_device *device = radv_cmd_buffer_device(cmd_buffer);
   const struct radv_cmd_stream *cs = cmd_buffer->cs;
   const struct gfx12_hiz_layout *hiz = &image->planes[0].surface.u.gfx9.zs.hiz;
   const uint32_t level_count = vk_image_subresource_level_count(&image->vk, range);
   const uint32_t layer_count = vk_image_subresource_layer_count(&image->vk, range);
   const uint32_t last_level = range->baseMipLevel + level_count - 1;
   const uint64_t clear_offset = hiz->mip_levels[range->baseMipLevel].offset;
   const uint64_t clear_end = hiz->mip_levels[last_level].offset + hiz->mip_levels[last_level].size;

   radv_cs_add_buffer(device->ws, cs->b, image->bindings[0].bo);

   for (uint32_t layer = 0; layer < layer_count; layer++) {
      const uint64_t va = image->bindings[0].addr + hiz->offset +
                          (uint64_t)(range->baseArrayLayer + layer) * hiz->slice_size + clear_offset;

      radv_fill_memory(cmd_buffer, va, clear_end - clear_offset, value, 0, false);
   }
}

uint32_t
radv_clear_hiz(struct radv_cmd_buffer *cmd_buffer, struct radv_image *image, const VkImageSubresourceRange *range,
               uint32_t value)
{
   uint32_t flush_bits = 0;

   if (cmd_buffer->qf == RADV_QUEUE_TRANSFER) {
      radv_sdma_clear_hiz(cmd_buffer, image, range, value);
   } else {
      radv_compute_clear_hiz(cmd_buffer, image, range, value);

      flush_bits |= AC_BARRIER_SYNC_CS | radv_src_access_flush(cmd_buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                               VK_ACCESS_2_SHADER_WRITE_BIT, 0, image, range);
   }

   return flush_bits;
}

void
radv_expand_hiz_range(struct radv_cmd_buffer *cmd_buffer, struct radv_image *image,
                      const VkImageSubresourceRange *subresourceRange)
{
   struct radv_barrier_data barrier = {0};

   barrier.layout_transitions.htile_hiz_range_expand = 1;
   radv_describe_layout_transition(cmd_buffer, &barrier);

   cmd_buffer->state.flush_bits |=
      radv_clear_hiz(cmd_buffer, image, subresourceRange, radv_gfx12_get_hiz_initial_value());
}
