/* Copyright 2026 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>

#include "common/amdgpu_devices.h"

int
main(void)
{
   for (int d = 0; d < num_amdgpu_devices; d++) {
      const struct amdgpu_device *dev = &amdgpu_devices[d];

      if (amdgpu_device_has_graphics(dev))
         printf("%s\n", dev->name);
   }

   return 0;
}
