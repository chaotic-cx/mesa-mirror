/* Copyright © 2026 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>

#include "anv_private.h"

/* These are defined in anv_private.h and blorp_genX_exec_brw.h */
#undef __gen_address_type
#undef __gen_user_data
#undef __gen_combine_address

#include "blorp/blorp_genX_exec_brw.h"

static void blorp_measure_start(struct blorp_batch *_batch,
                                const struct blorp_params *params)
{
}

static void blorp_measure_end(struct blorp_batch *_batch,
                              const struct blorp_params *params)
{
}

static void *
blorp_emit_dwords(struct blorp_batch *batch, unsigned n)
{
   struct anv_utrace_submit *submit = batch->driver_batch;
   return anv_batch_emit_dwords(&submit->base.batch, n);
}

static uint64_t
blorp_emit_reloc(struct blorp_batch *batch,
                 void *location, struct blorp_address address, uint32_t delta)
{
   struct anv_utrace_submit *submit = batch->driver_batch;
   struct anv_address anv_addr = {
      .bo = address.buffer,
      .offset = address.offset,
   };
   anv_reloc_list_add_bo(&submit->base.relocs, anv_addr.bo);
   return anv_address_physical(submit->base.queue->device->info, anv_address_add(anv_addr, delta));
}

static void
blorp_surface_reloc(struct blorp_batch *batch, uint32_t ss_offset,
                    struct blorp_address address, uint32_t delta)
{
   struct anv_utrace_submit *submit = batch->driver_batch;

   VkResult result = anv_reloc_list_add_bo(&submit->base.relocs,
                                           address.buffer);
   if (unlikely(result != VK_SUCCESS))
      anv_batch_set_error(&submit->base.batch, result);
}

#if GFX_VER == 9
static struct blorp_address
blorp_get_surface_base_address(struct blorp_batch *batch)
{
   UNREACHABLE("invalid call");
   return (struct blorp_address) {};
}
#endif

static uint32_t
blorp_get_dynamic_state(struct blorp_batch *batch,
                        enum blorp_dynamic_state name)
{
   UNREACHABLE("invalid call");
   return 0;
}

static void *
blorp_alloc_dynamic_state(struct blorp_batch *batch,
                          uint32_t size,
                          uint32_t alignment,
                          uint32_t *offset)
{
   UNREACHABLE("invalid call");
   return NULL;
}

static struct blorp_address
blorp_dynamic_state_address(struct blorp_batch *batch,
                            uint32_t offset)
{
   struct anv_utrace_submit *submit = batch->driver_batch;
   return (struct blorp_address) {
      .buffer = anv_device_get_dynamic_state_pool(
         submit->base.queue->device)->block_pool.bo,
      .offset = offset,
   };
}

static bool
blorp_alloc_binding_table(struct blorp_batch *batch, unsigned num_entries,
                          unsigned state_size, unsigned state_alignment,
                          uint32_t *bt_offset,
                          uint32_t *surface_offsets, void **surface_maps)
{
   UNREACHABLE("invalid call");
   return false;
}

static uint32_t
blorp_binding_table_offset_to_pointer(struct blorp_batch *batch,
                                      uint32_t offset)
{
   UNREACHABLE("invalid call");
   return 0;
}

static void *
blorp_alloc_vertex_buffer(struct blorp_batch *batch, uint32_t size,
                          struct blorp_address *addr)
{
   UNREACHABLE("invalid call");
   return NULL;
}

static void
blorp_vf_invalidate_for_vb_48b_transitions(struct blorp_batch *batch,
                                           const struct blorp_address *addrs,
                                           uint32_t *sizes,
                                           unsigned num_vbs)
{
   UNREACHABLE("invalid call");
}

UNUSED static struct blorp_address
blorp_get_workaround_address(struct blorp_batch *batch)
{
   struct anv_cmd_buffer *cmd_buffer = batch->driver_batch;

   return (struct blorp_address) {
      .buffer = cmd_buffer->device->workaround_address.bo,
      .offset = cmd_buffer->device->workaround_address.offset,
   };
}

static void
blorp_flush_range(struct blorp_batch *batch, void *start, size_t size)
{
   /* We don't need to flush states anymore, since everything will be snooped.
    */
}

static void
blorp_pre_emit_urb_config(struct blorp_batch *blorp_batch,
                          struct intel_urb_config *urb_cfg)
{
   UNREACHABLE("invalid call");
}

static const struct intel_l3_config *
blorp_get_l3_config(struct blorp_batch *batch)
{
   UNREACHABLE("invalid call");
   return NULL;
}

void
genX(utrace_blorp_exec)(struct blorp_batch *batch,
                        const struct blorp_params *params)
{
   /* Only use for the blitter */
   assert(batch->flags & BLORP_BATCH_USE_BLITTER);
   blorp_exec(batch, params);
}

void
genX(utrace_blorp_end)(struct blorp_batch *batch)
{
   blorp_emit(batch, GENX(MI_BATCH_BUFFER_END), end);
   blorp_emit(batch, GENX(MI_NOOP), noop);
}

static void
blorp_emit_pre_draw(struct blorp_batch *batch, const struct blorp_params *params)
{
}

static void
blorp_emit_post_draw(struct blorp_batch *batch, const struct blorp_params *params)
{
}

static bool *
blorp_get_write_fencing_status(struct blorp_batch *blorp_batch)
{
   struct anv_batch *batch = blorp_batch->driver_batch;
   return &batch->write_fence_status;
}
