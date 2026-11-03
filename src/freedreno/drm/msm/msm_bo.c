/*
 * Copyright © 2012-2018 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#include "util/os_mman.h"

#include "msm_priv.h"

int
msm_bo_set_iova(struct fd_device *dev, uint32_t handle, uint64_t iova)
{
   struct drm_msm_gem_info req = {
      .handle = handle,
      .info = MSM_INFO_SET_IOVA,
      .value = iova,
   };

   return drmCommandWriteRead(dev->fd, DRM_MSM_GEM_INFO, &req, sizeof(req));
}

void
msm_device_reap_iovas(struct fd_device *dev, bool wait)
{
   struct drm_msm_gem_cpu_prep req = {
      .op = MSM_PREP_READ | MSM_PREP_WRITE | (wait ? 0 : MSM_PREP_NOSYNC),
   };

   simple_mtx_assert_locked(&table_lock);

   get_abs_timeout(&req.timeout, wait ? 3000000000ULL : 0);

   foreach_bo_safe (bo, &to_msm_device(dev)->zombie_vmas) {
      req.handle = bo->handle;
      if (drmCommandWrite(dev->fd, DRM_MSM_GEM_CPU_PREP, &req, sizeof(req)))
         continue;

      if (bo->iova && msm_bo_set_iova(dev, bo->handle, 0))
         continue;

      msm_common_gem_close(dev->fd, bo->handle);

      if (bo->alloc_flags & FD_BO_NO_VMA) {
         if (bo->iova)
            fd_dev_frontend_vm_unbind(dev, bo->iova);
      } else {
         fd_dev_free_iova(dev, bo->iova, bo->size);
      }
      list_del(&bo->node);
      free(bo);
   }
}

static void
msm_bo_destroy(struct fd_bo *bo)
{
   struct fd_device *dev = bo->dev;

   if (!dev->has_userspace_iova) {
      fd_bo_fini_common(bo);
      return;
   }

   VG_BO_FREE(bo);
   fd_bo_fini_fences(bo);
   bo->nr_fences = 0;
   bo->fences = &bo->_inline_fence;

   if (bo->map) {
      os_munmap(bo->map, bo->size);
      bo->map = NULL;
   }

   simple_mtx_lock(&table_lock);
   _mesa_hash_table_remove_key(dev->handle_table, &bo->handle);
   if (bo->name)
      _mesa_hash_table_remove_key(dev->name_table, &bo->name);

   bo->name = 0;
   bo->alloc_flags &= FD_BO_NO_VMA;
   bo->bo_reuse = NO_CACHE;
   list_del(&bo->node);
   list_addtail(&bo->node, &to_msm_device(dev)->zombie_vmas);
   msm_device_reap_iovas(dev, false);
   simple_mtx_unlock(&table_lock);
}

static int
bo_allocate(struct msm_bo *msm_bo)
{
   struct fd_bo *bo = &msm_bo->base;
   if (!msm_bo->offset) {
      /* if the buffer is already backed by pages then this
       * doesn't actually do anything (other than giving us
       * the offset)
       */
      int ret = msm_common_gem_info_get(bo->dev->fd, bo->handle,
                                        MSM_INFO_GET_OFFSET, &msm_bo->offset);
      if (ret) {
         ERROR_MSG("alloc failed: %s", strerror(errno));
         return ret;
      }
   }

   return 0;
}

static int
msm_bo_offset(struct fd_bo *bo, uint64_t *offset)
{
   struct msm_bo *msm_bo = to_msm_bo(bo);
   int ret = bo_allocate(msm_bo);
   if (ret)
      return ret;
   *offset = msm_bo->offset;
   return 0;
}

static int
msm_bo_cpu_prep(struct fd_bo *bo, struct fd_pipe *pipe, uint32_t op)
{
   struct drm_msm_gem_cpu_prep req = {
      .handle = bo->handle,
      .op = op,
   };

   get_abs_timeout(&req.timeout, OS_TIMEOUT_INFINITE);

   return drmCommandWrite(bo->dev->fd, DRM_MSM_GEM_CPU_PREP, &req, sizeof(req));
}

static int
msm_bo_madvise(struct fd_bo *bo, int willneed)
{
   struct drm_msm_gem_madvise req = {
      .handle = bo->handle,
      .madv = willneed ? MSM_MADV_WILLNEED : MSM_MADV_DONTNEED,
   };
   int ret;

   /* older kernels do not support this: */
   if (bo->dev->version < FD_VERSION_MADVISE)
      return willneed;

   ret =
      drmCommandWriteRead(bo->dev->fd, DRM_MSM_GEM_MADVISE, &req, sizeof(req));
   if (ret)
      return ret;

   return req.retained;
}

static int
msm_bo_assign_iova(struct fd_bo *bo, uint64_t iova)
{
   struct fd_device *dev = bo->dev;
   uint64_t size = bo->size;
   int ret;

   if (!dev->has_userspace_iova || !(bo->alloc_flags & FD_BO_NO_VMA))
      return -EINVAL;

   if (!iova) {
      if (!bo->iova)
         return 0;

      ret = msm_bo_cpu_prep(bo, NULL, FD_BO_PREP_READ | FD_BO_PREP_WRITE);
      if (ret)
         return ret;

      ret = msm_bo_set_iova(dev, bo->handle, 0);
      if (ret)
         return ret;

      fd_dev_frontend_vm_unbind(dev, bo->iova);
      bo->iova = 0;
      return 0;
   }

   if (bo->iova || !util_is_aligned(iova, os_page_size))
      return -EINVAL;

   if (!fd_dev_frontend_vm_bind(dev, iova, size))
      return -EINVAL;

   ret = msm_bo_set_iova(dev, bo->handle, iova);
   if (ret) {
      simple_mtx_lock(&table_lock);
      msm_device_reap_iovas(dev, true);
      simple_mtx_unlock(&table_lock);
      ret = msm_bo_set_iova(dev, bo->handle, iova);
   }
   if (ret) {
      fd_dev_frontend_vm_unbind(dev, iova);
      return ret;
   }

   bo->iova = iova;
   return 0;
}

static uint64_t
msm_bo_iova(struct fd_bo *bo)
{
   if (bo->dev->has_userspace_iova)
      return bo->iova;

   uint64_t value;
   int ret = msm_common_gem_info_get(bo->dev->fd, bo->handle, MSM_INFO_GET_IOVA,
                                     &value);
   if (ret)
      return 0;

   return value;
}

static void
msm_bo_set_name(struct fd_bo *bo, const char *fmt, va_list ap)
{
   char buf[FD_MSM_GEM_NAME_LENGTH + 1];
   int sz;

   if (bo->dev->version < FD_VERSION_SOFTPIN)
      return;

   sz = vsnprintf(buf, sizeof(buf), fmt, ap);
   sz = MIN2(sz, FD_MSM_GEM_NAME_LENGTH);

   msm_common_bo_set_name(bo->dev->fd, bo->handle, buf, sz);
}

static void
msm_bo_set_metadata(struct fd_bo *bo, void *metadata, uint32_t metadata_size)
{
   msm_common_set_metadata(bo->dev->fd, bo->handle, metadata, metadata_size);
}

static int
msm_bo_get_metadata(struct fd_bo *bo, void *metadata, uint32_t metadata_size)
{
   return msm_common_get_metadata(bo->dev->fd, bo->handle, metadata,
                                  metadata_size);
}

static const struct fd_bo_funcs funcs = {
   .offset = msm_bo_offset,
   .map = fd_bo_map_os_mmap,
   .cpu_prep = msm_bo_cpu_prep,
   .madvise = msm_bo_madvise,
   .iova = msm_bo_iova,
   .set_iova = msm_bo_assign_iova,
   .set_name = msm_bo_set_name,
   .set_metadata = msm_bo_set_metadata,
   .get_metadata = msm_bo_get_metadata,
   .dmabuf = fd_bo_dmabuf_drm,
   .destroy = msm_bo_destroy,
};

static struct fd_bo *bo_from_handle(struct fd_device *dev, uint32_t size,
                                    uint32_t handle, uint32_t flags);

/* allocate a buffer handle: */
static int
new_handle(struct fd_device *dev, uint32_t size, uint32_t flags, uint32_t *handle)
{
   uint32_t msm_flags = 0;

   if (flags & FD_BO_SCANOUT)
      msm_flags |= MSM_BO_SCANOUT;

   if (flags & FD_BO_GPUREADONLY)
      msm_flags |= MSM_BO_GPU_READONLY;

   if (flags & FD_BO_CACHED_COHERENT)
      msm_flags |= MSM_BO_CACHED_COHERENT;
   else
      msm_flags |= MSM_BO_WC;

   return msm_common_gem_new(dev->fd, size, msm_flags, handle);
}

/* allocate a new buffer object */
struct fd_bo *
msm_bo_new(struct fd_device *dev, uint32_t size, uint32_t flags)
{
   uint32_t handle;
   int ret;

   if ((flags & FD_BO_NO_VMA) && !dev->has_userspace_iova)
      return NULL;

   ret = new_handle(dev, size, flags, &handle);
   if (ret && dev->has_userspace_iova) {
      simple_mtx_lock(&table_lock);
      msm_device_reap_iovas(dev, true);
      simple_mtx_unlock(&table_lock);
      ret = new_handle(dev, size, flags, &handle);
   }
   if (ret)
      return NULL;

   simple_mtx_lock(&table_lock);
   struct fd_bo *bo = bo_from_handle(dev, size, handle, flags);
   simple_mtx_unlock(&table_lock);

   if (!bo)
      msm_common_gem_close(dev->fd, handle);

   return bo;
}

/* allocate a new buffer object from existing handle (import) */
static struct fd_bo *
bo_from_handle(struct fd_device *dev, uint32_t size, uint32_t handle,
               uint32_t flags)
{
   struct msm_bo *msm_bo;
   struct fd_bo *bo;

   if (dev->has_userspace_iova) {
      simple_mtx_assert_locked(&table_lock);

      foreach_bo (zombie, &to_msm_device(dev)->zombie_vmas) {
         if (zombie->handle != handle ||
             (zombie->alloc_flags & FD_BO_NO_VMA))
            continue;

         list_delinit(&zombie->node);
         fd_bo_init_common(zombie, dev);
         return zombie;
      }
   }

   msm_bo = calloc(1, sizeof(*msm_bo));
   if (!msm_bo)
      return NULL;

   bo = &msm_bo->base;
   bo->size = size;
   bo->handle = handle;
   bo->funcs = &funcs;
   bo->alloc_flags = flags & FD_BO_NO_VMA;

   if (dev->has_userspace_iova && !(flags & FD_BO_NO_VMA)) {
      assert(size && util_is_aligned(size, os_page_size));

      msm_device_reap_iovas(dev, false);
      bo->iova = fd_dev_alloc_iova(dev, size, flags);
      if (!bo->iova) {
         msm_device_reap_iovas(dev, true);
         bo->iova = fd_dev_alloc_iova(dev, size, flags);
      }
      if (!bo->iova)
         goto fail;

      if (msm_bo_set_iova(dev, handle, bo->iova)) {
         fd_dev_free_iova(dev, bo->iova, size);
         goto fail;
      }
   }

   fd_bo_init_common(bo, dev);

   return bo;

fail:
   free(msm_bo);
   return NULL;
}

struct fd_bo *
msm_bo_from_handle(struct fd_device *dev, uint32_t size, uint32_t handle)
{
   return bo_from_handle(dev, size, handle, 0);
}
