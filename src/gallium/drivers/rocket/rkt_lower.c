/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#include "util/macros.h"
#include "util/u_dynarray.h"

#include "rkt_coefs.h"
#include "rkt_lower.h"
#include "rkt_ml.h"

static void
fill_feature_map(struct rkt_feature_map *map, const struct pipe_tensor *tensor)
{
   map->index = tensor->index;
   map->width = tensor->dims[1];
   map->height = tensor->dims[2];
   map->channels = tensor->dims[3];
   map->zero_point = tensor->zero_point;
   map->scale = tensor->scale;
}

static void
lower_convolution(struct rkt_ml_subgraph *subgraph,
                  const struct pipe_ml_operation *poperation,
                  struct rkt_operation *operation)
{
   operation->type = RKT_OPERATION_TYPE_CONVOLUTION;
   operation->tasks = UTIL_DYNARRAY_INIT;

   operation->conv.depthwise = rkt_is_depthwise(poperation);
   operation->conv.padding_top = poperation->conv.padding_top;
   operation->conv.padding_bottom = poperation->conv.padding_bottom;
   operation->conv.padding_left = poperation->conv.padding_left;
   operation->conv.padding_right = poperation->conv.padding_right;
   operation->conv.stride = poperation->conv.stride_x;

   fill_feature_map(&operation->input, poperation->input_tensors[0]);
   fill_feature_map(&operation->output, poperation->output_tensors[0]);

   operation->conv.weights_width = poperation->conv.weight_tensor->dims[1];
   operation->conv.weights_height = poperation->conv.weight_tensor->dims[2];
   operation->conv.weights_zero_point =
      poperation->conv.weight_tensor->zero_point;
   operation->conv.weights_scale = poperation->conv.weight_tensor->scale;

   operation->conv.weights = rkt_fill_weights(subgraph, poperation);
   operation->conv.biases =
      rkt_fill_biases(subgraph, poperation, &operation->conv.truncate_bits);
}

static void
lower_pooling(struct rkt_ml_subgraph *subgraph,
              const struct pipe_ml_operation *poperation,
              struct rkt_operation *operation)
{
   /* Average pooling is implemented as a depthwise convolution whose
    * every tap holds the constant weight 1/(fw*fh) -- this is how the
    * vendor blob does it too, and it reuses the tested convolution path
    * (and completes on the DPU, so no PPU or kernel changes). The tap is
    * stored as 16 in the hardware's signed weight domain (uint8 144 with
    * zero_point 128) and the 1/(fw*fh*16) factor is folded into the
    * weight scale; the DPU requantization then yields the average. */
   unsigned fw = poperation->pooling.filter_width;
   unsigned fh = poperation->pooling.filter_height;
   unsigned channels = poperation->input_tensors[0]->dims[3];
   const uint8_t weight_step = 16;

   uint8_t *weights = malloc(fw * fh * channels);
   memset(weights, 0x80 + weight_step, fw * fh * channels);
   int32_t *biases = calloc(channels, sizeof(int32_t));

   struct pipe_tensor weight_tensor = {0};
   weight_tensor.data = weights;
   weight_tensor.dims[0] = 1;
   weight_tensor.dims[1] = fh;
   weight_tensor.dims[2] = fw;
   weight_tensor.dims[3] = channels;
   weight_tensor.zero_point = 0x80;
   weight_tensor.scale = 1.0f / ((float)(fw * fh) * (float)weight_step);

   struct pipe_tensor bias_tensor = {0};
   bias_tensor.data = (uint8_t *)biases;
   bias_tensor.dims[0] = channels;
   bias_tensor.scale =
      poperation->input_tensors[0]->scale * weight_tensor.scale;

   struct pipe_ml_operation conv = *poperation;
   conv.type = PIPE_ML_OPERATION_TYPE_CONVOLUTION;
   conv.conv.weight_tensor = &weight_tensor;
   conv.conv.bias_tensor = &bias_tensor;
   conv.conv.stride_x = poperation->pooling.stride_x;
   conv.conv.stride_y = poperation->pooling.stride_y;
   conv.conv.padding_top = poperation->pooling.padding_top;
   conv.conv.padding_bottom = poperation->pooling.padding_bottom;
   conv.conv.padding_left = poperation->pooling.padding_left;
   conv.conv.padding_right = poperation->pooling.padding_right;
   conv.conv.depthwise = true;
   conv.conv.pointwise = fw == 1 && fh == 1;
   conv.conv.relu = false;
   conv.conv.dilation_width_factor = 1;
   conv.conv.dilation_height_factor = 1;

   lower_convolution(subgraph, &conv, operation);

   free(weights);
   free(biases);
}

static void
lower_add(struct rkt_ml_subgraph *subgraph,
          const struct pipe_ml_operation *poperation)
{
   /* Fuse tensor addition into convolution*/
   struct rkt_operation *input_op_1 =
      rkt_find_producer(subgraph, poperation->input_tensors[1]->index);
   struct rkt_operation *input_op_2 =
      rkt_find_producer(subgraph, poperation->input_tensors[0]->index);

   assert(input_op_2);

   if (input_op_1 != NULL)
      input_op_1->conv.addition_input = true;

   fill_feature_map(&input_op_2->input2, poperation->input_tensors[1]);

   input_op_2->output.index = poperation->output_tensors[0]->index;
   input_op_2->output.scale = poperation->output_tensors[0]->scale;
   input_op_2->output.zero_point = poperation->output_tensors[0]->zero_point;
}

void
rkt_lower_graph(struct rkt_ml_subgraph *subgraph,
                const struct pipe_ml_operation *poperations, unsigned count)
{
   for (int i = 0; i < count; i++) {
      struct rkt_operation operation = {0};
      operation.input2.index = -1;

      switch (poperations[i].type) {
      case PIPE_ML_OPERATION_TYPE_CONVOLUTION:
         lower_convolution(subgraph, &poperations[i], &operation);
         util_dynarray_append(&subgraph->operations, operation);
         break;
      case PIPE_ML_OPERATION_TYPE_POOLING:
         lower_pooling(subgraph, &poperations[i], &operation);
         util_dynarray_append(&subgraph->operations, operation);
         break;
      case PIPE_ML_OPERATION_TYPE_ADD:
         lower_add(subgraph, &poperations[i]);
         break;
      default:
         DBG("poperation->type %d\n", poperations[i].type);
         UNREACHABLE("Unsupported ML operation type");
      }
   }
}
