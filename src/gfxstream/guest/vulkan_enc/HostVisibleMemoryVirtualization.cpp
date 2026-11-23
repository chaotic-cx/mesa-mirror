/*
 * Copyright 2018 Google
 * SPDX-License-Identifier: MIT
 */
#include "HostVisibleMemoryVirtualization.h"

#include <set>

#include "ResourceTracker.h"
#include "VkEncoder.h"
#include "util/detect_os.h"
#include "util/log.h"
#include "util/macros.h"

namespace gfxstream {
namespace vk {

// 2^12 = 4096 (page size)
constexpr uint64_t kSubAllocationAlignment = 4096;

CoherentMemory::CoherentMemory(VirtGpuResourceMappingPtr blobMapping, uint64_t size,
                               VkDevice device, VkDeviceMemory memory)
    : mSize(size), mBlobMapping(blobMapping), mDevice(device), mMemory(memory) {
    util_vma_heap_init(&mHeap, kLargestPageSize, mSize);
    mHeap.alloc_high = false;
    mBaseAddr = blobMapping->asRawPtr();
}

#if DETECT_OS_ANDROID
CoherentMemory::CoherentMemory(GoldfishAddressSpaceBlockPtr block, uint64_t gpuAddr, uint64_t size,
                               VkDevice device, VkDeviceMemory memory)
    : mSize(size), mBlock(block), mDevice(device), mMemory(memory) {
    util_vma_heap_init(&mHeap, kLargestPageSize, mSize);
    mHeap.alloc_high = false;
    mBaseAddr = (uint8_t*)block->mmap(gpuAddr);
}
#endif  // DETECT_OS_ANDROID

CoherentMemory::~CoherentMemory() {
    if (mMemory != VK_NULL_HANDLE) {
        const VkAllocationCallbacks* pAlloc = mAllocator ? &(*mAllocator) : nullptr;
        ResourceTracker::getThreadLocalEncoder()->vkFreeMemorySyncGOOGLE(mDevice, mMemory, pAlloc,
                                                                         false);
    }
    util_vma_heap_finish(&mHeap);
}

VkDeviceMemory CoherentMemory::getDeviceMemory() const { return mMemory; }

void CoherentMemory::setAllocator(const VkAllocationCallbacks* pAllocator) {
    if (pAllocator) {
        mAllocator = *pAllocator;
    } else {
        mAllocator.reset();
    }
}

void CoherentMemory::detachDeviceMemory() { mMemory = VK_NULL_HANDLE; }

CoherentMemorySuballocation CoherentMemory::subAllocate(uint64_t size, bool dedicated) {
    CoherentMemorySuballocation suballocation;
    if (!mBaseAddr || size == 0 || size > mSize) return suballocation;

    // Reserve whole pages, or the whole block if it is dedicated, so that a mapped memory range
    // ending at the end of the guest allocation can grow to a multiple of nonCoherentAtomSize
    // without reaching into another suballocation (see transformToHost()).
    const uint64_t reservedSize = dedicated ? mSize : ALIGN_POT(size, kSubAllocationAlignment);
    uint64_t addr = util_vma_heap_alloc(&mHeap, reservedSize, kSubAllocationAlignment);
    if (!addr) return suballocation;

    const uint64_t offset = addr - kLargestPageSize;
    mAllocations[offset] = reservedSize;

    suballocation.mCoherentMemory = shared_from_this();
    suballocation.mPtr = mBaseAddr + offset;
    suballocation.mOffset = offset;
    suballocation.mSize = size;
    suballocation.mReservedSize = reservedSize;
    return suballocation;
}

bool CoherentMemory::release(const CoherentMemorySuballocation& suballocation) {
    if (!suballocation.mReservedSize) return false;

    auto it = mAllocations.find(suballocation.mOffset);
    if (it != mAllocations.end()) {
        util_vma_heap_free(&mHeap, suballocation.mOffset + kLargestPageSize, it->second);
        mAllocations.erase(it);
        return true;
    } else {
        mesa_loge("unable to find block");
    }

    return false;
}

void CoherentMemorySuballocation::transformToHost(VkDeviceSize nonCoherentAtomSize,
                                                  VkDeviceMemory* memory, VkDeviceSize* offset,
                                                  VkDeviceSize* size) const {
    if (!mCoherentMemory) return;

    if (memory) {
        *memory = mCoherentMemory->getDeviceMemory();
    }

    const VkDeviceSize guestOffset = offset ? *offset : 0;
    if (offset) {
        *offset = mOffset + guestOffset;
    }

    if (!size || !mReservedSize || guestOffset > mSize) return;

    // VK_WHOLE_SIZE is valid on the host and stays within the reserved range if the latter extends
    // to the end of the host allocation, as it does for dedicated allocations.
    const bool reservedToHostEnd = (mOffset + mReservedSize == mCoherentMemory->getSize());
    const VkDeviceSize guestRemaining = mSize - guestOffset;
    if (*size == VK_WHOLE_SIZE) {
        if (reservedToHostEnd) return;
        *size = guestRemaining;
    } else if (*size != guestRemaining) {
        return;
    }

    // Ending at the end of the guest allocation makes any size valid on the guest
    // (VUID-VkMappedMemoryRange-size-01390). The host allocation usually extends further, so grow
    // the range to a multiple of nonCoherentAtomSize, but only into the bytes reserved past the end
    // of the guest allocation, never into another suballocation.
    if (nonCoherentAtomSize <= 1 || *size % nonCoherentAtomSize == 0) return;
    const VkDeviceSize padding = nonCoherentAtomSize - *size % nonCoherentAtomSize;
    if (padding <= mReservedSize - mSize) {
        *size += padding;
    } else if (reservedToHostEnd) {
        *size = VK_WHOLE_SIZE;
    }
}

}  // namespace vk
}  // namespace gfxstream
