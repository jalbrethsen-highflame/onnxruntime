// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "contrib_ops/cpu/bert/geglu.h"

#include "core/common/narrow.h"
#include "core/framework/op_kernel.h"
#include "core/framework/tensor.h"
#include "core/mlas/inc/mlas.h"
#include "core/platform/threadpool.h"

#include <numbers>

using onnxruntime::narrow;

namespace onnxruntime {
namespace contrib {

ONNX_OPERATOR_KERNEL_EX(
    GeGlu,
    kMSDomain,
    1,
    kCpuExecutionProvider,
    KernelDefBuilder().TypeConstraint("T", DataTypeImpl::GetTensorType<float>()),
    GeGlu);

Status GeGlu::Compute(OpKernelContext* context) const {
  const Tensor* input = context->Input<Tensor>(0);
  const auto& input_shape = input->Shape();
  const auto& dims = input_shape.GetDims();

  ORT_RETURN_IF_NOT(dims.size() >= 1, "GeGlu: input must have at least 1 dimension");
  const int64_t last_dim = dims.back();
  ORT_RETURN_IF_NOT(last_dim % 2 == 0, "GeGlu: last dimension must be even (got ", last_dim, ")");

  const int64_t hidden = last_dim / 2;

  // Output shape is input shape with last dim halved.
  TensorShape output_shape(dims);
  output_shape[dims.size() - 1] = hidden;
  Tensor* output = context->Output(0, output_shape);

  const int64_t rows = input_shape.Size() / last_dim;
  const float* input_data = input->Data<float>();
  float* output_data = output->MutableData<float>();

  // Use thread pool to parallelize over rows.
  constexpr int64_t kMinRowsPerTask = 4;
  const int64_t task_count = (rows + kMinRowsPerTask - 1) / kMinRowsPerTask;

  concurrency::ThreadPool::TryBatchParallelFor(
      context->GetOperatorThreadPool(),
      static_cast<int32_t>(task_count),
      [&](ptrdiff_t task_idx) {
        const int64_t row_start = task_idx * kMinRowsPerTask;
        const int64_t row_end = std::min(row_start + kMinRowsPerTask, rows);
        for (int64_t row = row_start; row < row_end; ++row) {
          const float* left = input_data + row * last_dim;
          const float* right = left + hidden;
          float* out = output_data + row * hidden;

          // Compute GeGlu: out[i] = left[i] * GELU(right[i])
          // GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
          // Step 1: out[i] = right[i] / sqrt(2) — pre-scale for MlasComputeErf
          for (int64_t i = 0; i < hidden; ++i) {
            out[i] = right[i] * static_cast<float>(1.0 / std::numbers::sqrt2);
          }
          // Step 2: out[i] = erf(right[i] / sqrt(2))
          MlasComputeErf(out, out, narrow<size_t>(hidden));
          // Step 3: out[i] = left[i] * 0.5 * right[i] * (1 + erf(right[i]/sqrt(2)))
          for (int64_t i = 0; i < hidden; ++i) {
            out[i] = left[i] * 0.5f * right[i] * (1.0f + out[i]);
          }
        }
      },
      0);

  return Status::OK();
}

}  // namespace contrib
}  // namespace onnxruntime
