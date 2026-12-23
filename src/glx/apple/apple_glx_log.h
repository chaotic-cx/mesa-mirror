/*
 * Copyright (c) 2012 Apple Inc.
 * SPDX-License-Identifier: MIT
 */

#ifndef APPLE_GLX_LOG_H
#define APPLE_GLX_LOG_H

#include <AvailabilityMacros.h>
#include <sys/cdefs.h>

#if defined(MAC_OS_X_VERSION_10_12) && MAC_OS_X_VERSION_MIN_REQUIRED >= MAC_OS_X_VERSION_10_12
#include <os/log.h>

extern os_log_t apple_glx_oslog;

#define apple_glx_log(fmt, args...)       os_log(apple_glx_oslog, fmt, ##args)
#define apple_glx_log_info(fmt, args...)  os_log_info(apple_glx_oslog, fmt, ##args)
#define apple_glx_log_debug(fmt, args...) os_log_debug(apple_glx_oslog, fmt, ##args)
#define apple_glx_log_error(fmt, args...) os_log_error(apple_glx_oslog, fmt, ##args)

#else
#include <asl.h>

#define apple_glx_log(fmt, args...)       asl_log(NULL, NULL, ASL_LEVEL_NOTICE, fmt, ##args)
#define apple_glx_log_info(fmt, args...)  asl_log(NULL, NULL, ASL_LEVEL_INFO, fmt, ##args)
#define apple_glx_log_debug(fmt, args...) asl_log(NULL, NULL, ASL_LEVEL_DEBUG, fmt, ##args)
#define apple_glx_log_error(fmt, args...) asl_log(NULL, NULL, ASL_LEVEL_ERR, fmt, ##args)

#endif

void apple_glx_log_init(void);

#endif
