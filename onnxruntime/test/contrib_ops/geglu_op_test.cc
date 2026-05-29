// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <cmath>
#include <numbers>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/default_providers.h"

namespace onnxruntime {
namespace test {

// Reference GELU using exact erf: 0.5 * x * (1 + erf(x / sqrt(2)))
static float GeluExact(float x) {
  return 0.5f * x * (1.0f + std::erf(x / static_cast<float>(std::numbers::sqrt2)));
}

// Reference GeGlu: split input in half, output = left * GELU(right).
static std::vector<float> RefGeGlu(const std::vector<float>& input, int64_t last_dim) {
  const int64_t half = last_dim / 2;
  const int64_t rows = static_cast<int64_t>(input.size()) / last_dim;
  std::vector<float> out(rows * half);
  for (int64_t r = 0; r < rows; ++r) {
    const float* left = input.data() + r * last_dim;
    const float* right = left + half;
    float* dst = out.data() + r * half;
    for (int64_t i = 0; i < half; ++i) {
      dst[i] = left[i] * GeluExact(right[i]);
    }
  }
  return out;
}

static void RunGeGluTest(const std::vector<int64_t>& input_shape) {
  bool enable_cpu = (nullptr != DefaultCpuExecutionProvider().get());
  if (!enable_cpu) return;

  int64_t elem_count = 1;
  for (auto d : input_shape) elem_count *= d;

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> input(elem_count);
  for (auto& v : input) v = dist(rng);

  const int64_t last_dim = input_shape.back();
  auto expected = RefGeGlu(input, last_dim);

  std::vector<int64_t> output_shape = input_shape;
  output_shape.back() = last_dim / 2;

  OpTester tester("GeGlu", 1, onnxruntime::kMSDomain);
  tester.AddInput<float>("X", input_shape, input);
  tester.AddOutput<float>("Y", output_shape, expected, /*relative_error=*/1e-5f, /*absolute_error=*/1e-5f);
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "",
             {kCudaExecutionProvider, kWebGpuExecutionProvider, kDmlExecutionProvider});
}

TEST(GeGluTest, Shape_1x8) {
  RunGeGluTest({1, 8});
}

TEST(GeGluTest, Shape_4x16) {
  RunGeGluTest({4, 16});
}

TEST(GeGluTest, Shape_2x128x512) {
  // Typical batch=2, seq=128, hidden=256 (input is 2*hidden=512)
  RunGeGluTest({2, 128, 512});
}

TEST(GeGluTest, Shape_8x512x2048) {
  // Larger: batch=8, seq=512, intermediate_size=1024 (input is 2*1024=2048)
  RunGeGluTest({8, 512, 2048});
}

TEST(GeGluTest, MatchesManualExample) {
  // Hand-computed example: input = [1, 0, 2, -1]
  // left = [1, 0], right = [2, -1]
  // GELU(2) = 0.5*2*(1+erf(2/sqrt(2))) ≈ 1.9545
  // GELU(-1) = 0.5*(-1)*(1+erf(-1/sqrt(2))) ≈ -0.1587
  // output = [1 * GELU(2), 0 * GELU(-1)] = [~1.9545, 0]
  std::vector<float> input = {1.0f, 0.0f, 2.0f, -1.0f};
  std::vector<float> expected = {GeluExact(2.0f), 0.0f * GeluExact(-1.0f)};

  OpTester tester("GeGlu", 1, onnxruntime::kMSDomain);
  tester.AddInput<float>("X", {1, 4}, input);
  tester.AddOutput<float>("Y", {1, 2}, expected, /*rel=*/1e-5f, /*abs=*/1e-5f);
  tester.Run(OpTester::ExpectResult::kExpectSuccess, "",
             {kCudaExecutionProvider, kWebGpuExecutionProvider, kDmlExecutionProvider});
}

}  // namespace test
}  // namespace onnxruntime
