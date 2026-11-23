/*
 * Copyright 2018 Google
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <vulkan/vulkan.h>

#include <memory>
#include <optional>
#include <unordered_map>

#include "VirtGpu.h"
#include "goldfish_address_space.h"
#include "util/detect_os.h"
#include "util/vma.h"

constexpr uint64_t kMegaByte = 1048576;

// This needs to be a power of 2 that is at least the min alignment needed
// in HostVisibleMemoryVirtualization.cpp.
// Some Windows drivers require a 64KB alignment for suballocated memory (b:152769369) for YUV
// images.
constexpr uint64_t kLargestPageSize = 65536;
constexpr uint64_t kDefaultHostMemBlockSize = 16 * kMegaByte;  // 16 mb

namespace gfxstream {
namespace vk {

using GoldfishAddressSpaceBlockPtr = std::shared_ptr<GoldfishAddressSpaceBlock>;

class CoherentMemorySuballocation;

class CoherentMemory : public std::enable_shared_from_this<CoherentMemory> {
   public:
    CoherentMemory(VirtGpuResourceMappingPtr blobMapping, uint64_t size, VkDevice device,
                   VkDeviceMemory memory);

#if DETECT_OS_ANDROID
    CoherentMemory(GoldfishAddressSpaceBlockPtr block, uint64_t gpuAddr, uint64_t size,
                   VkDevice device, VkDeviceMemory memory);
#endif  // DETECT_OS_ANDROID

    ~CoherentMemory();

    VkDeviceMemory getDeviceMemory() const;
    uint64_t getSize() const { return mSize; }
    void setAllocator(const VkAllocationCallbacks* pAllocator);
    void detachDeviceMemory();

    // Reserves |size| bytes of this block for a guest VkDeviceMemory. A |dedicated| suballocation
    // is the only one in this block and reserves all of it. Returns an empty suballocation on
    // failure.
    CoherentMemorySuballocation subAllocate(uint64_t size, bool dedicated);
    bool release(const CoherentMemorySuballocation& suballocation);

   private:
    CoherentMemory(CoherentMemory const&);
    void operator=(CoherentMemory const&);

    uint64_t mSize;
    VirtGpuResourceMappingPtr mBlobMapping;
    GoldfishAddressSpaceBlockPtr mBlock;
    VkDevice mDevice;
    VkDeviceMemory mMemory;
    std::optional<VkAllocationCallbacks> mAllocator;

    uint8_t* mBaseAddr = nullptr;
    struct util_vma_heap mHeap;
    std::unordered_map<uint64_t, uint64_t> mAllocations;
};

using CoherentMemoryPtr = std::shared_ptr<CoherentMemory>;

// The part of a CoherentMemory block that backs a guest VkDeviceMemory.
class CoherentMemorySuballocation {
   public:
    CoherentMemorySuballocation() = default;
    // References |coherentMemory|, keeping it alive, without reserving any of it.
    explicit CoherentMemorySuballocation(CoherentMemoryPtr coherentMemory)
        : mCoherentMemory(std::move(coherentMemory)) {}

    explicit operator bool() const { return mCoherentMemory != nullptr; }
    const CoherentMemoryPtr& getCoherentMemory() const { return mCoherentMemory; }
    uint8_t* getPtr() const { return mPtr; }

    // Translates a range of the guest VkDeviceMemory to the host VkDeviceMemory backing it. The
    // host size of a range ending at the end of the guest allocation is grown to a multiple of
    // |nonCoherentAtomSize|, but never past the range reserved for this suballocation.
    void transformToHost(VkDeviceSize nonCoherentAtomSize, VkDeviceMemory* memory,
                         VkDeviceSize* offset, VkDeviceSize* size) const;

   private:
    friend class CoherentMemory;

    CoherentMemoryPtr mCoherentMemory;
    uint8_t* mPtr = nullptr;
    // The guest allocation is [mOffset, mOffset + mSize) of |mCoherentMemory|, within the
    // reserved [mOffset, mOffset + mReservedSize).
    uint64_t mOffset = 0;
    uint64_t mSize = 0;
    uint64_t mReservedSize = 0;
};

}  // namespace vk
}  // namespace gfxstream
