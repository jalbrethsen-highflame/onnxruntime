// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "core/framework/op_kernel.h"

namespace onnxruntime {
namespace contrib {

// GeGlu: Gated Linear Unit with GELU activation.
//
// Input X has shape (..., 2 * hidden). It is split in half along the last
// dimension into (left, right), each of shape (..., hidden).
// Output Y = left * GELU(right) using the exact erf-based GELU.
class GeGlu final : public OpKernel {
 public:
  explicit GeGlu(const OpKernelInfo& info) : OpKernel(info) {}
  Status Compute(OpKernelContext* context) const override;
};

}  // namespace contrib
}  // namespace onnxruntime
