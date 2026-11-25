/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#ifndef RKT_LOWER_H
#define RKT_LOWER_H

#include "rkt_ml.h"

void rkt_lower_graph(struct rkt_ml_subgraph *subgraph,
                     const struct pipe_ml_operation *poperations,
                     unsigned count);

#endif /* RKT_LOWER_H */
