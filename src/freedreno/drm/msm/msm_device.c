/*
 * Copyright © 2012-2018 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>

#include "util/u_overflow.h"

#include "msm_priv.h"

static bool
msm_device_init_iova(struct fd_pipe *pipe)
{
   static const struct debug_named_value options[] = {
      {"nouservm", 1, "Disable native MSM userspace IOVA allocation"},
      DEBUG_NAMED_VALUE_END
   };
   struct fd_device *dev = pipe->dev;
   uint64_t va_start, va_size;
   uint32_t handle;

   if (debug_get_flags_option("FD_MESA_DEBUG", options, 0))
      return true;

   /* GEM_OPEN can return a second handle to an object that already has
    * a vma in this VM, which SET_IOVA can't handle.  It's not allowed on
    * render nodes.
    */
   if (drmGetNodeTypeFromFd(dev->fd) != DRM_NODE_RENDER)
      return true;

   if (dev->version < FD_VERSION_SOFTPIN ||
       msm_common_get_va_prop(dev->fd, to_msm_pipe(pipe)->pipe,
                              &va_start, &va_size))
      return true;

   if (!util_is_aligned(va_start, os_page_size) ||
       !util_is_aligned(va_size, os_page_size) ||
       util_add_check_overflow(uint64_t, va_start, va_size))
      return true;

   uint64_t va_end = va_start + va_size;
   va_start = MAX2(va_start, os_page_size);
   if (va_end <= va_start)
      return true;

   if (msm_common_gem_new(dev->fd, os_page_size, MSM_BO_WC, &handle))
      return true;

   int ret = msm_bo_set_iova(dev, handle, va_start);
   if (!ret) {
      uint64_t iova = 0;
      ret = msm_common_gem_info_get(dev->fd, handle, MSM_INFO_GET_IOVA, &iova);
      if (!ret && iova != va_start)
         ret = -EINVAL;

      int unbind_ret = msm_bo_set_iova(dev, handle, 0);
      if (unbind_ret)
         ret = unbind_ret;
   }

   if (msm_common_gem_close(dev->fd, handle))
      return false;
   if (ret)
      return true;

   util_vma_heap_init(&dev->address_space, va_start, va_end - va_start);
   dev->address_space.alloc_high = false;
   dev->va_start = va_start;
   dev->va_end = va_end;
   dev->has_userspace_iova = true;

   return true;
}

static void
msm_device_destroy(struct fd_device *dev)
{
   if (!dev->has_userspace_iova)
      return;

   simple_mtx_lock(&table_lock);
   msm_device_reap_iovas(dev, true);
   foreach_bo_safe (bo, &to_msm_device(dev)->zombie_vmas) {
      msm_common_gem_close(dev->fd, bo->handle);
      list_del(&bo->node);
      free(bo);
   }
   simple_mtx_unlock(&table_lock);

   util_vma_heap_finish(&dev->address_space);
}

static const struct fd_device_funcs funcs = {
   .bo_new = msm_bo_new,
   .bo_from_handle = msm_bo_from_handle,
   .handle_from_dmabuf = fd_handle_from_dmabuf_drm,
   .bo_from_dmabuf = fd_bo_from_dmabuf_drm,
   .bo_close_handle = fd_bo_close_handle_drm,
   .pipe_new = msm_pipe_new,
   .init_iova = msm_device_init_iova,
   .destroy = msm_device_destroy,
};

struct fd_device *
msm_device_new(int fd, drmVersionPtr version)
{
   struct msm_device *msm_dev;
   struct fd_device *dev;

   STATIC_ASSERT(FD_BO_PREP_READ == MSM_PREP_READ);
   STATIC_ASSERT(FD_BO_PREP_WRITE == MSM_PREP_WRITE);
   STATIC_ASSERT(FD_BO_PREP_NOSYNC == MSM_PREP_NOSYNC);

   msm_dev = calloc(1, sizeof(*msm_dev));
   if (!msm_dev)
      return NULL;

   dev = &msm_dev->base;
   dev->funcs = &funcs;
   dev->version = version->version_minor;
   list_inithead(&msm_dev->zombie_vmas);

   if (version->version_minor >= FD_VERSION_CACHED_COHERENT) {
      /* The kernel is new enough to support MSM_BO_CACHED_COHERENT,
       * but that is not a guarantee that the device we are running
       * on supports it.  So do a test allocation to find out.
       */
      dev->has_cached_coherent = msm_common_is_memory_type_supported(
         fd, os_page_size, MSM_BO_CACHED_COHERENT);
   }

   dev->bo_size = sizeof(struct msm_bo);

   return dev;
}
