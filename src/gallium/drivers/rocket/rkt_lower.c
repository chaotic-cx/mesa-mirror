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

static unsigned
count_readers(const struct pipe_ml_operation *poperations, unsigned count,
              unsigned tensor_index)
{
   unsigned readers = 0;

   for (unsigned i = 0; i < count; i++) {
      for (unsigned j = 0; j < poperations[i].input_count; j++) {
         if (poperations[i].input_tensors[j]->index == tensor_index)
            readers++;
      }
   }

   return readers;
}

static bool
can_fuse_add(const struct pipe_ml_operation *poperations, unsigned count,
             const struct pipe_tensor *fused_input,
             const struct pipe_tensor *other_input,
             const struct rkt_operation *producer,
             const struct rkt_operation *other_producer)
{
   if (producer == NULL)
      return false;

   bool other_input_ready =
      other_producer == NULL || other_producer < producer;
   bool other_input_is_own_input =
      other_input->index == producer->input.index;

   return producer->type == RKT_OPERATION_TYPE_CONVOLUTION &&
          producer->input2.index == -1 &&
          other_input_ready &&
          !other_input_is_own_input &&
          !fused_input->is_external_output &&
          count_readers(poperations, count, fused_input->index) == 1;
}

static bool
lower_add(struct rkt_ml_subgraph *subgraph,
          const struct pipe_ml_operation *poperations, unsigned count,
          const struct pipe_ml_operation *poperation,
          struct rkt_operation *operation)
{
   for (unsigned i = 0; i < 2; i++) {
      const struct pipe_tensor *fused_input = poperation->input_tensors[i];
      const struct pipe_tensor *other_input =
         poperation->input_tensors[1 - i];
      struct rkt_operation *producer =
         rkt_find_producer(subgraph, fused_input->index);
      struct rkt_operation *other_producer =
         rkt_find_producer(subgraph, other_input->index);

      if (!can_fuse_add(poperations, count, fused_input, other_input,
                        producer, other_producer))
         continue;

      /* Fuse tensor addition into convolution*/
      if (other_producer != NULL &&
          other_producer->type == RKT_OPERATION_TYPE_CONVOLUTION)
         other_producer->conv.addition_input = true;

      fill_feature_map(&producer->input2, other_input);

      producer->output.index = poperation->output_tensors[0]->index;
      producer->output.scale = poperation->output_tensors[0]->scale;
      producer->output.zero_point = poperation->output_tensors[0]->zero_point;

      return false;
   }

   operation->type = RKT_OPERATION_TYPE_ELTWISE;
   operation->tasks = UTIL_DYNARRAY_INIT;
   operation->eltwise.type = RKT_ELTWISE_TYPE_ADD;

   fill_feature_map(&operation->input, poperation->input_tensors[0]);
   fill_feature_map(&operation->input2, poperation->input_tensors[1]);
   fill_feature_map(&operation->output, poperation->output_tensors[0]);

   return true;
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
         if (lower_add(subgraph, poperations, count, &poperations[i],
                       &operation))
            util_dynarray_append(&subgraph->operations, operation);
         break;
      default:
         DBG("poperation->type %d\n", poperations[i].type);
         UNREACHABLE("Unsupported ML operation type");
      }
   }
}
