/*
 * Copyright 2019 Google LLC
 * SPDX-License-Identifier: MIT
 */
#include "AndroidHardwareBuffer.h"

#include "util/detect_os.h"

#include <drm_fourcc.h>
#define DRM_FORMAT_YVU420_ANDROID fourcc_code('9', '9', '9', '7')
#define DRM_FORMAT_D16_UNORM fourcc_code('9', '9', '9', '6')
#define DRM_FORMAT_D24_UNORM fourcc_code('9', '9', '9', '5')
#define DRM_FORMAT_D24_UNORM_S8_UINT fourcc_code('9', '9', '9', '4')
#define DRM_FORMAT_D32_FLOAT fourcc_code('9', '9', '9', '3')
#define DRM_FORMAT_D32_FLOAT_S8_UINT fourcc_code('9', '9', '9', '2')
#define DRM_FORMAT_S8_UINT fourcc_code('9', '9', '9', '1')

#if defined(ANDROID)

#include <assert.h>

#include "gfxstream/guest/GfxStreamGralloc.h"
#include "util/log.h"
#include "vk_format_info.h"
#include "vk_util.h"

namespace gfxstream {
namespace vk {

// From Intel ANV implementation.
/* Construct ahw usage mask from image usage bits, see
 * 'AHardwareBuffer Usage Equivalence' in Vulkan spec.
 */
uint64_t getAndroidHardwareBufferUsageFromVkUsage(const VkImageCreateFlags vk_create,
                                                  const VkImageUsageFlags vk_usage) {
    uint64_t ahw_usage = 0;

    if (vk_usage & VK_IMAGE_USAGE_SAMPLED_BIT) {
        ahw_usage |= AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE;
    }
    if (vk_usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) {
        ahw_usage |= AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE;
    }
    if (vk_usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) {
        ahw_usage |= AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT;
    }
    if (vk_usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) {
        ahw_usage |= AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT;
    }
    if (vk_create & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) {
        ahw_usage |= AHARDWAREBUFFER_USAGE_GPU_CUBE_MAP;
    }
    if (vk_create & VK_IMAGE_CREATE_PROTECTED_BIT) {
        ahw_usage |= AHARDWAREBUFFER_USAGE_PROTECTED_CONTENT;
    }

    /* No usage bits set - set at least one GPU usage. */
    if (ahw_usage == 0) {
        ahw_usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE;
    }

    return ahw_usage;
}

namespace {

struct ResolvedFormat {
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    uint64_t external_drm_format = DRM_FORMAT_INVALID;
};

ResolvedFormat resolveAhbFormat(int ahbFormat) {
    ResolvedFormat resolved;
    switch (ahbFormat) {
        case AHARDWAREBUFFER_FORMAT_B8G8R8A8_UNORM:
            resolved.vk_format = VK_FORMAT_B8G8R8A8_UNORM;
            resolved.external_drm_format = DRM_FORMAT_ARGB8888;
            break;
        case AHARDWAREBUFFER_FORMAT_R8_UNORM:
            resolved.vk_format = VK_FORMAT_R8_UNORM;
            resolved.external_drm_format = DRM_FORMAT_R8;
            break;
        case AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM:
            resolved.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
            resolved.external_drm_format = DRM_FORMAT_ABGR8888;
            break;
        case AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM:
            resolved.vk_format = VK_FORMAT_R8G8B8A8_UNORM;
            resolved.external_drm_format = DRM_FORMAT_XBGR8888;
            break;
        case AHARDWAREBUFFER_FORMAT_R8G8B8_UNORM:
            resolved.vk_format = VK_FORMAT_R8G8B8_UNORM;
            resolved.external_drm_format = DRM_FORMAT_BGR888;
            break;
        case AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM:
            resolved.vk_format = VK_FORMAT_R5G6B5_UNORM_PACK16;
            resolved.external_drm_format = DRM_FORMAT_RGB565;
            break;
        case AHARDWAREBUFFER_FORMAT_R16G16B16A16_FLOAT:
            resolved.vk_format = VK_FORMAT_R16G16B16A16_SFLOAT;
            resolved.external_drm_format = DRM_FORMAT_ABGR16161616F;
            break;
        case AHARDWAREBUFFER_FORMAT_R10G10B10A2_UNORM:
            resolved.vk_format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
            resolved.external_drm_format = DRM_FORMAT_ABGR2101010;
            break;
        case AHARDWAREBUFFER_FORMAT_D16_UNORM:
            resolved.vk_format = VK_FORMAT_D16_UNORM;
            resolved.external_drm_format = DRM_FORMAT_D16_UNORM;
            break;
        case AHARDWAREBUFFER_FORMAT_D24_UNORM:
            resolved.vk_format = VK_FORMAT_X8_D24_UNORM_PACK32;
            resolved.external_drm_format = DRM_FORMAT_D24_UNORM;
            break;
        case AHARDWAREBUFFER_FORMAT_D24_UNORM_S8_UINT:
            resolved.vk_format = VK_FORMAT_D24_UNORM_S8_UINT;
            resolved.external_drm_format = DRM_FORMAT_D24_UNORM_S8_UINT;
            break;
        case AHARDWAREBUFFER_FORMAT_D32_FLOAT:
            resolved.vk_format = VK_FORMAT_D32_SFLOAT;
            resolved.external_drm_format = DRM_FORMAT_D32_FLOAT;
            break;
        case AHARDWAREBUFFER_FORMAT_D32_FLOAT_S8_UINT:
            resolved.vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT;
            resolved.external_drm_format = DRM_FORMAT_D32_FLOAT_S8_UINT;
            break;
        case AHARDWAREBUFFER_FORMAT_S8_UINT:
            resolved.vk_format = VK_FORMAT_S8_UINT;
            resolved.external_drm_format = DRM_FORMAT_S8_UINT;
            break;
#if __ANDROID_API__ >= 30
        case AHARDWAREBUFFER_FORMAT_YCbCr_P010:
#endif
#if __ANDROID_API__ >= 35
        case AHARDWAREBUFFER_FORMAT_YCbCr_P210:
#endif
            resolved.vk_format = VK_FORMAT_UNDEFINED;
            resolved.external_drm_format = DRM_FORMAT_INVALID;
            break;
        default:
            resolved.vk_format = VK_FORMAT_UNDEFINED;
            resolved.external_drm_format = DRM_FORMAT_INVALID;
            mesa_loge("Unhandled AHB format:%u", ahbFormat);
            break;
    }
    return resolved;
}

VkComponentMapping resolveYcbcrComponentMapping(uint32_t drmFormat) {
    VkComponentMapping components = {
        .r = VK_COMPONENT_SWIZZLE_IDENTITY,
        .g = VK_COMPONENT_SWIZZLE_IDENTITY,
        .b = VK_COMPONENT_SWIZZLE_IDENTITY,
        .a = VK_COMPONENT_SWIZZLE_IDENTITY,
    };

    // The host renderer is not aware of the plane ordering for YUV formats used
    // in the guest and simply knows that the format "layout" is one of:
    //
    //  * VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
    //  * VK_FORMAT_G8_B8R8_2PLANE_420_UNORM
    //  * VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM
    //
    // With this, the guest needs to adjust the component swizzle based on plane
    // ordering to ensure that the channels are interpreted correctly.
    //
    // From the Vulkan spec's "Sampler Y'CBCR Conversion" section:
    //
    //  * Y comes from the G-channel (after swizzle)
    //  * U (CB) comes from the B-channel (after swizzle)
    //  * V (CR) comes from the R-channel (after swizzle)
    //
    // See
    // https://docs.vulkan.org/spec/latest/chapters/textures.html#textures-sampler-YCbCr-conversion
    //
    // To match the above, the guest needs to swizzle such that:
    //
    //  * Y ends up in the G-channel
    //  * U (CB) ends up in the B-channel
    //  * V (CR) ends up in the R-channel
    switch (drmFormat) {
        case DRM_FORMAT_NV12:
            // NV12 is a Y-plane followed by a interleaved UV-plane and is
            // VK_FORMAT_G8_B8R8_2PLANE_420_UNORM on the host.
            break;
        case DRM_FORMAT_P010:
            // P010 is a Y-plane followed by a interleaved UV-plane and is
            // VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16 on the host.
            break;
        case DRM_FORMAT_P210:
            // P210 is a Y-plane followed by a interleaved UV-plane and is
            // VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16 on the host.
            break;
        case DRM_FORMAT_YUV420:
            // YUV420 is a Y-plane, then a U-plane, and then a V-plane and is
            // VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM on the host.
            break;
        case DRM_FORMAT_NV21:
            // NV21 is a Y-plane followed by a interleaved VU-plane and is
            // VK_FORMAT_G8_B8R8_2PLANE_420_UNORM on the host.
        case DRM_FORMAT_YVU420:
            // YVU420 is a Y-plane, then a V-plane, and then a U-plane and is
            // VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM on the host.
        case DRM_FORMAT_YVU420_ANDROID:
            // DRM_FORMAT_YVU420_ANDROID is the same as DRM_FORMAT_YVU420 with
            // Android's extra alignement requirements.
            components.r = VK_COMPONENT_SWIZZLE_B;
            components.b = VK_COMPONENT_SWIZZLE_R;
            break;

        default:
            mesa_loge("Unhandled YUV drm format:%u", drmFormat);
            break;
    }
    return components;
}

int32_t resolveAhbDataspace(int32_t ahbDataspace) {
    // Some of the dataspace enums are not composites built from the bitwise-or of the
    // model, transfer, and range. Replace those enums with their corresponding composite
    // enums:
    switch (ahbDataspace) {
        case GFXSTREAM_AHB_DATASPACE_UNKNOWN: {
            return GFXSTREAM_AHB_DATASPACE_V0_SRGB;
        }
        case GFXSTREAM_AHB_DATASPACE_BT601_525: {
            return GFXSTREAM_AHB_DATASPACE_V0_BT601_525;
        }
        case GFXSTREAM_AHB_DATASPACE_BT601_625: {
            return GFXSTREAM_AHB_DATASPACE_V0_BT601_625;
        }
        case GFXSTREAM_AHB_DATASPACE_BT709: {
            return GFXSTREAM_AHB_DATASPACE_V0_BT709;
        }
        case GFXSTREAM_AHB_DATASPACE_JFIF: {
            return GFXSTREAM_AHB_DATASPACE_V0_JFIF;
        }
        case GFXSTREAM_AHB_DATASPACE_SRGB: {
            return GFXSTREAM_AHB_DATASPACE_V0_SRGB;
        }
        case GFXSTREAM_AHB_DATASPACE_SRGB_LINEAR: {
            return GFXSTREAM_AHB_DATASPACE_V0_SRGB_LINEAR;
        }
        default: {
            return ahbDataspace;
        }
    }
}

VkSamplerYcbcrModelConversion resolveYcbcrModel(int32_t ahbDataspace) {
    const int32_t dataspace = resolveAhbDataspace(ahbDataspace);
    const int32_t model = dataspace & GFXSTREAM_AHB_DATASPACE_STANDARD_MASK;
    switch (model) {
        case GFXSTREAM_AHB_DATASPACE_STANDARD_BT601_525:
        case GFXSTREAM_AHB_DATASPACE_STANDARD_BT601_525_UNADJUSTED:
        case GFXSTREAM_AHB_DATASPACE_STANDARD_BT601_625:
        case GFXSTREAM_AHB_DATASPACE_STANDARD_BT601_625_UNADJUSTED: {
            return VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_601;
        }
        case GFXSTREAM_AHB_DATASPACE_STANDARD_BT709: {
            return VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709;
        }
        case GFXSTREAM_AHB_DATASPACE_STANDARD_BT2020:
        case GFXSTREAM_AHB_DATASPACE_STANDARD_BT2020_CONSTANT_LUMINANCE: {
            return VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_2020;
        }
        default: {
            mesa_logw("Unhandled AHB dataspace model: %d. Assuming YCBCR_709", model);
            return VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709;
        }
    }
}

VkSamplerYcbcrRange resolveYcbcrRange(int32_t ahbDataspace) {
    const int32_t dataspace = resolveAhbDataspace(ahbDataspace);
    const int32_t range = dataspace & GFXSTREAM_AHB_DATASPACE_RANGE_MASK;
    switch (range) {
        case GFXSTREAM_AHB_DATASPACE_RANGE_FULL: {
            return VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
        }
        case GFXSTREAM_AHB_DATASPACE_RANGE_LIMITED: {
            return VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
        }
        default: {
            mesa_logw("Unhandled AHB dataspace range: %d. Assuming full.", range);
            return VK_SAMPLER_YCBCR_RANGE_ITU_FULL;
        }
    }
}

struct ChromaSupport {
    bool supports_midpoint = true;
    bool supports_cosited = false;
};

ChromaSupport resolveHostChromaSupport(
    const std::vector<std::pair<VkFormat, VkFormatProperties>>* yuvFormatProperties,
    const ResolvedFormat& resolvedFormat) {
    ChromaSupport support;
    if (yuvFormatProperties == nullptr || resolvedFormat.vk_format != VK_FORMAT_UNDEFINED ||
        resolvedFormat.external_drm_format == DRM_FORMAT_INVALID) {
        return support;
    }

    const VkFormat hostVkFormat =
        vk_format_from_fourcc(static_cast<unsigned>(resolvedFormat.external_drm_format));
    if (hostVkFormat == VK_FORMAT_UNDEFINED) {
        return support;
    }

    const VkFormatProperties* cachedProps = nullptr;
    for (const auto& [format, props] : *yuvFormatProperties) {
        if (format == hostVkFormat) {
            cachedProps = &props;
            break;
        }
    }
    if (cachedProps == nullptr) {
        return support;
    }

    const VkFormatFeatureFlags features = cachedProps->optimalTilingFeatures;
    const bool supportsMidpoint = (features & VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT) != 0;
    const bool supportsCosited = (features & VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT) != 0;
    if (supportsMidpoint || supportsCosited) {
        support.supports_midpoint = supportsMidpoint;
        support.supports_cosited = supportsCosited;
    }
    return support;
}

void populateAndroidHardwareBufferFormatProperties(
    gfxstream::Gralloc* grallocHelper,
    const std::vector<std::pair<VkFormat, VkFormatProperties>>* yuvFormatProperties,
    const AHardwareBuffer* buffer, VkAndroidHardwareBufferFormatPropertiesANDROID* ahbProps,
    VkAndroidHardwareBufferFormatProperties2ANDROID* ahbProps2) {
    if (ahbProps == nullptr && ahbProps2 == nullptr) {
        return;
    }

    const auto format = grallocHelper->getFormat(buffer);
    const bool isYuv = android_format_is_yuv(format);
    ResolvedFormat resolvedFormat = resolveAhbFormat(format);
    if (isYuv) {
        resolvedFormat.external_drm_format =
            static_cast<uint64_t>(grallocHelper->getFormatDrmFourcc(buffer));
    }
    if (ahbProps != nullptr) {
        ahbProps->format = resolvedFormat.vk_format;
        ahbProps->externalFormat = resolvedFormat.external_drm_format;
    }
    if (ahbProps2 != nullptr) {
        ahbProps2->format = resolvedFormat.vk_format;
        ahbProps2->externalFormat = resolvedFormat.external_drm_format;
    }

    // The formatFeatures member must include
    // VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT and at least one of
    // VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT or
    // VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT, and should include
    // VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT and
    // VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT.

    // org.skia.skqp.SkQPRunner#UnitTest_VulkanHardwareBuffer* requires the following:
    // VK_FORMAT_FEATURE_TRANSFER_SRC_BIT
    // VK_FORMAT_FEATURE_TRANSFER_DST_BIT
    // VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT
    if (ahbProps != nullptr) {
        ahbProps->formatFeatures =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
    }
    if (ahbProps2 != nullptr) {
        ahbProps2->formatFeatures =
            VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT | VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
    }

    const ChromaSupport chromaSupport =
        resolveHostChromaSupport(yuvFormatProperties, resolvedFormat);
    if (chromaSupport.supports_midpoint) {
        if (ahbProps != nullptr) {
            ahbProps->formatFeatures |= VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT;
        }
        if (ahbProps2 != nullptr) {
            ahbProps2->formatFeatures |= VK_FORMAT_FEATURE_2_MIDPOINT_CHROMA_SAMPLES_BIT;
        }
    }
    if (chromaSupport.supports_cosited) {
        if (ahbProps != nullptr) {
            ahbProps->formatFeatures |= VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT;
        }
        if (ahbProps2 != nullptr) {
            ahbProps2->formatFeatures |= VK_FORMAT_FEATURE_2_COSITED_CHROMA_SAMPLES_BIT;
        }
    }

    const VkChromaLocation suggestedChromaOffset = chromaSupport.supports_midpoint
                                                       ? VK_CHROMA_LOCATION_MIDPOINT
                                                       : VK_CHROMA_LOCATION_COSITED_EVEN;

    // "Implementations may not always be able to determine the color model,
    // numerical range, or chroma offsets of the image contents, so the values in
    // VkAndroidHardwareBufferFormatPropertiesANDROID are only suggestions.
    // Applications should treat these values as sensible defaults to use in the
    // absence of more reliable information obtained through some other means."

    if (ahbProps != nullptr) {
        ahbProps->samplerYcbcrConversionComponents.r = VK_COMPONENT_SWIZZLE_IDENTITY;
        ahbProps->samplerYcbcrConversionComponents.g = VK_COMPONENT_SWIZZLE_IDENTITY;
        ahbProps->samplerYcbcrConversionComponents.b = VK_COMPONENT_SWIZZLE_IDENTITY;
        ahbProps->samplerYcbcrConversionComponents.a = VK_COMPONENT_SWIZZLE_IDENTITY;

        ahbProps->suggestedYcbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
        ahbProps->suggestedYcbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
        ahbProps->suggestedXChromaOffset = suggestedChromaOffset;
        ahbProps->suggestedYChromaOffset = suggestedChromaOffset;
    }
    if (ahbProps2 != nullptr) {
        ahbProps2->samplerYcbcrConversionComponents.r = VK_COMPONENT_SWIZZLE_IDENTITY;
        ahbProps2->samplerYcbcrConversionComponents.g = VK_COMPONENT_SWIZZLE_IDENTITY;
        ahbProps2->samplerYcbcrConversionComponents.b = VK_COMPONENT_SWIZZLE_IDENTITY;
        ahbProps2->samplerYcbcrConversionComponents.a = VK_COMPONENT_SWIZZLE_IDENTITY;

        ahbProps2->suggestedYcbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY;
        ahbProps2->suggestedYcbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW;
        ahbProps2->suggestedXChromaOffset = suggestedChromaOffset;
        ahbProps2->suggestedYChromaOffset = suggestedChromaOffset;
    }

    if (isYuv) {
        if (resolvedFormat.external_drm_format != DRM_FORMAT_INVALID) {
            VkComponentMapping components = resolveYcbcrComponentMapping(
                static_cast<uint32_t>(resolvedFormat.external_drm_format));
            if (ahbProps != nullptr) {
                ahbProps->samplerYcbcrConversionComponents = components;
            }
            if (ahbProps2 != nullptr) {
                ahbProps2->samplerYcbcrConversionComponents = components;
            }
        }

        int32_t dataspace = grallocHelper->getDataspace(buffer);

        VkSamplerYcbcrModelConversion suggestedYcbcrModel = resolveYcbcrModel(dataspace);
        if (ahbProps != nullptr) {
            ahbProps->suggestedYcbcrModel = suggestedYcbcrModel;
        }
        if (ahbProps2 != nullptr) {
            ahbProps2->suggestedYcbcrModel = suggestedYcbcrModel;
        }

        VkSamplerYcbcrRange suggestedYcbcrRange = resolveYcbcrRange(dataspace);
        if (ahbProps != nullptr) {
            ahbProps->suggestedYcbcrRange = suggestedYcbcrRange;
        }
        if (ahbProps2 != nullptr) {
            ahbProps2->suggestedYcbcrRange = suggestedYcbcrRange;
        }
    }
}

}  // namespace

VkResult getAndroidHardwareBufferPropertiesANDROID(
    gfxstream::Gralloc* grallocHelper,
    const std::vector<std::pair<VkFormat, VkFormatProperties>>* yuvFormatProperties,
    const AHardwareBuffer* buffer, VkAndroidHardwareBufferPropertiesANDROID* pProperties) {
    uint32_t colorBufferHandle = grallocHelper->getHostHandle(buffer);
    if (!colorBufferHandle) {
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }

    VkAndroidHardwareBufferFormatPropertiesANDROID* ahbFormatProps =
        vk_find_struct(pProperties, ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID);
    VkAndroidHardwareBufferFormatProperties2ANDROID* ahbFormatProps2 =
        vk_find_struct(pProperties, ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_2_ANDROID);
    populateAndroidHardwareBufferFormatProperties(grallocHelper, yuvFormatProperties, buffer,
                                                  ahbFormatProps, ahbFormatProps2);

    pProperties->allocationSize = grallocHelper->getAllocatedSize(buffer);

    return VK_SUCCESS;
}

// Based on Intel ANV implementation.
VkResult getMemoryAndroidHardwareBufferANDROID(gfxstream::Gralloc* gralloc,
                                               struct AHardwareBuffer** pBuffer) {
    /* Some quotes from Vulkan spec:
     *
     * "If the device memory was created by importing an Android hardware
     * buffer, vkGetMemoryAndroidHardwareBufferANDROID must return that same
     * Android hardware buffer object."
     *
     * "VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID must
     * have been included in VkExportMemoryAllocateInfo::handleTypes when
     * memory was created."
     */

    if (!pBuffer) return VK_ERROR_OUT_OF_HOST_MEMORY;
    if (!(*pBuffer)) return VK_ERROR_OUT_OF_HOST_MEMORY;

    gralloc->acquire(*pBuffer);
    return VK_SUCCESS;
}

VkResult importAndroidHardwareBuffer(gfxstream::Gralloc* grallocHelper,
                                     const VkImportAndroidHardwareBufferInfoANDROID* info,
                                     struct AHardwareBuffer** importOut) {
    if (!info || !info->buffer) {
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }

    auto ahb = info->buffer;

    uint32_t colorBufferHandle = grallocHelper->getHostHandle(ahb);
    if (!colorBufferHandle) {
        return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    }

    grallocHelper->acquire(ahb);

    if (importOut) *importOut = ahb;

    return VK_SUCCESS;
}

VkResult createAndroidHardwareBuffer(gfxstream::Gralloc* gralloc, bool hasDedicatedImage,
                                     bool hasDedicatedBuffer, const VkExtent3D& imageExtent,
                                     uint32_t imageLayers, VkFormat imageFormat,
                                     VkImageUsageFlags imageUsage,
                                     VkImageCreateFlags imageCreateFlags, VkDeviceSize bufferSize,
                                     VkDeviceSize allocationInfoAllocSize,
                                     struct AHardwareBuffer** out) {
    uint32_t w = 0;
    uint32_t h = 1;
    uint32_t layers = 1;
    uint32_t format = 0;
    uint64_t usage = 0;

    /* If caller passed dedicated information. */
    if (hasDedicatedImage) {
        w = imageExtent.width;
        h = imageExtent.height;
        layers = imageLayers;
        format = android_format_from_vk(imageFormat);
        usage = getAndroidHardwareBufferUsageFromVkUsage(imageCreateFlags, imageUsage);
    } else if (hasDedicatedBuffer) {
        w = bufferSize;
        format = AHARDWAREBUFFER_FORMAT_BLOB;
        usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
    } else {
        w = allocationInfoAllocSize;
        format = AHARDWAREBUFFER_FORMAT_BLOB;
        usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
                AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
    }

    struct AHardwareBuffer* ahb = NULL;

    if (gralloc->allocate(w, h, format, usage, &ahb) != 0) {
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    *out = ahb;

    return VK_SUCCESS;
}

}  // namespace vk
}  // namespace gfxstream

#endif  // ANDROID
