/*
 * Copyright (c) 2012 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef APPLE_LOG_H
#define APPLE_LOG_H

#include <AvailabilityMacros.h>

#if defined(MAC_OS_X_VERSION_10_12) && MAC_OS_X_VERSION_MIN_REQUIRED >= MAC_OS_X_VERSION_10_12
#include <os/log.h>

os_log_t apple_log_get(void);

#define apple_log(fmt, args...)       os_log(apple_log_get(), fmt, ##args)
#define apple_log_info(fmt, args...)  os_log_info(apple_log_get(), fmt, ##args)
#define apple_log_debug(fmt, args...) os_log_debug(apple_log_get(), fmt, ##args)
#define apple_log_error(fmt, args...) os_log_error(apple_log_get(), fmt, ##args)

#else
#include <asl.h>

#define apple_log(fmt, args...)       asl_log(NULL, NULL, ASL_LEVEL_NOTICE, fmt, ##args)
#define apple_log_info(fmt, args...)  asl_log(NULL, NULL, ASL_LEVEL_INFO, fmt, ##args)
#define apple_log_debug(fmt, args...) asl_log(NULL, NULL, ASL_LEVEL_DEBUG, fmt, ##args)
#define apple_log_error(fmt, args...) asl_log(NULL, NULL, ASL_LEVEL_ERR, fmt, ##args)

#endif

#endif
