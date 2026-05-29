// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/platform/env_var_utils.h"
#include "gtest/gtest.h"
#include "test/common/tensor_op_test_utils.h"
#include "test/common/cuda_op_test_utils.h"
#include "test/providers/provider_test_utils.h"
#include "test/util/include/scoped_env_vars.h"
#include "test/contrib_ops/attention_op_test_helper.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace onnxruntime {
namespace test {

static void RunMultiHeadAttentionTest(
    const std::vector<float>& query_data,               // query:                 [batch_size, sequence_length, hidden_size]
    const std::vector<float>& key_data,                 // key:                   [batch_size, kv_sequence_length, hidden_size]
    const std::vector<float>& value_data,               // value:                 [batch_size, kv_sequence_length, v_hidden_size]
    const std::vector<float>& kv_data,                  // packed_kv:             [batch_size, kv_sequence_length, num_heads, 2, head_size]
    const std::vector<float>& qkv_data,                 // packed_qkv:            [batch_size, sequence_length, num_heads, 3, head_size]
    const std::vector<float>& bias_data,                // bias:                  [hidden_size + hidden_size + v_hidden_size] or empty
    const std::vector<float>& attention_bias_data,      // attention_bias:        [1, num_heads, sequence_length, total_sequence_length]
    const std::vector<float>& past_key_data,            // past_key:              [batch_size, num_heads, kv_sequence_length, head_size]
    const std::vector<float>& past_value_data,          // past_value:            [batch_size, num_heads, kv_sequence_length, head_size]
    const std::vector<int32_t>& past_seq_len_data,      // past_sequence_length:  [1] or empty
    const std::vector<int32_t>& cache_indir_data,       // cache_indirection:     [batch_size, num_beams, max_sequence_length] or empty
    const std::vector<float>& present_key_data,         // present_key:           [batch_size, num_heads, total_sequence_length, head_size]
    const std::vector<float>& present_value_data,       // present_value:         [batch_size, num_heads, total_sequence_length, head_size]
    const std::vector<int32_t>& key_padding_mask_data,  // key_padding_mask:      see below
    AttentionMaskType mask_type,                        //                        1 for [batch_size], 2 for [batch_size, kv_sequence_length]
    const std::vector<float>& output_data,              // output:                [batch_size, sequence_length, v_hidden_size]
    const std::vector<float>& output_qk_data,           // output_qk:             [batch_size, num_heads, sequence_length, total_sequence_length] or empty
    int num_heads,
    int batch_size,
    int sequence_length,
    int kv_sequence_length,
    int hidden_size,
    int v_hidden_size,
    int num_beams,
    int max_sequence_length,
    bool is_static_kv = true,
    bool buffer_share = false,
    bool use_float16 = false,
    bool is_unidirectional = false,
    bool disable_cpu = false,  // some cases not supported in cpu right now.
    bool disable_cuda = false,
    bool disable_webgpu = false,
    bool disable_dml = false) {
  kv_sequence_length = (kv_sequence_length == 0 ? sequence_length : kv_sequence_length);
  int past_sequence_length = (past_seq_len_data.size() == 0) ? 0 : past_seq_len_data[0];

  int min_cuda_architecture = use_float16 ? 750 : 0;
  bool enable_cuda = HasCudaEnvironment(min_cuda_architecture) && !disable_cuda;
  bool enable_cpu = (nullptr != DefaultCpuExecutionProvider().get()) && !use_float16 && !disable_cpu;
  bool enable_dml = (nullptr != DefaultDmlExecutionProvider().get()) && !disable_dml;
  bool enable_webgpu = (nullptr != DefaultWebGpuExecutionProvider().get()) && !disable_webgpu;

  if (enable_cpu || enable_cuda || enable_dml || enable_webgpu) {
    OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
    tester.AddAttribute<int64_t>("num_heads", static_cast<int64_t>(num_heads));
    tester.AddAttribute<int64_t>("unidirectional", static_cast<int64_t>(is_unidirectional ? 1 : 0));
    tester.AddAttribute<float>("mask_filter_value", static_cast<float>(-10000.0f));

    std::vector<int64_t> query_dims = {batch_size, sequence_length, hidden_size};
    std::vector<int64_t> key_dims = {batch_size, is_static_kv ? kv_sequence_length : sequence_length, hidden_size};
    std::vector<int64_t> value_dims = {batch_size, is_static_kv ? kv_sequence_length : sequence_length, v_hidden_size};
    std::vector<int64_t> bias_dims = {hidden_size + hidden_size + v_hidden_size};

    // TODO(wy): Introduce past sequence length to avoid using kv_sequence_length.
    std::vector<int64_t> attention_bias_dims =
        {1, num_heads, sequence_length, past_key_data.size() ? sequence_length + kv_sequence_length : sequence_length};
    std::vector<int64_t> past_key_dims = {batch_size, num_heads, buffer_share ? max_sequence_length : kv_sequence_length, hidden_size / num_heads};
    std::vector<int64_t> past_value_dims = past_key_dims;
    std::vector<int64_t> past_seq_len_dims = {1};
    std::vector<int64_t> cache_indir_dims = {batch_size, num_beams, max_sequence_length};

    std::vector<int64_t> output_dims = {batch_size, sequence_length, v_hidden_size};
    std::vector<int64_t> present_key_dims =
        {batch_size, num_heads, buffer_share ? max_sequence_length : (is_static_kv ? kv_sequence_length : sequence_length + kv_sequence_length), hidden_size / num_heads};
    std::vector<int64_t> present_value_dims = present_key_dims;
    std::vector<int64_t> output_qk_dims = {batch_size, num_heads, sequence_length, is_static_kv ? kv_sequence_length : past_sequence_length + kv_sequence_length};

    std::vector<float> query = (qkv_data.size() > 0 ? qkv_data : query_data);
    std::vector<float> key;
    std::vector<float> value;
    if (qkv_data.size() == 0) {
      if (kv_data.size() > 0) {
        ORT_ENFORCE(hidden_size == v_hidden_size);
        key = kv_data;
        key_dims = {batch_size, kv_sequence_length, num_heads, 2, hidden_size / num_heads};
      } else {
        key = key_data;
        value = value_data;
      }
    } else {
      ORT_ENFORCE(sequence_length == kv_sequence_length && hidden_size == v_hidden_size);
      query_dims = {batch_size, sequence_length, num_heads, 3, hidden_size / num_heads};
    }

    std::vector<int64_t> mask_dims_1 = {batch_size};
    std::vector<int64_t> mask_dims_2 = {batch_size, kv_sequence_length};
    std::vector<int64_t> mask_dims_3 = {3 * batch_size + 2};
    std::vector<int64_t>& key_padding_mask_dims = (mask_type == AttentionMaskType::MASK_1D_KEY_SEQ_LEN)
                                                      ? mask_dims_1
                                                      : (mask_type == AttentionMaskType::MASK_2D_KEY_PADDING ? mask_dims_2 : mask_dims_3);

    if (use_float16) {
      tester.AddInput<MLFloat16>("query", query_dims, ToFloat16(query));

      if (key.size()) {
        tester.AddInput<MLFloat16>("key", key_dims, ToFloat16(key));
      } else if (past_key_data.size() && is_static_kv == true) {
        tester.AddInput<MLFloat16>("key", past_key_dims, ToFloat16(past_key_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (value.size()) {
        tester.AddInput<MLFloat16>("value", value_dims, ToFloat16(value));
      } else if (past_value_data.size() && is_static_kv == true) {
        tester.AddInput<MLFloat16>("value", past_value_dims, ToFloat16(past_value_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (bias_data.size()) {
        tester.AddInput<MLFloat16>("bias", bias_dims, ToFloat16(bias_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (key_padding_mask_data.size()) {
        tester.AddInput<int32_t>("key_padding_mask", key_padding_mask_dims, key_padding_mask_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      if (attention_bias_data.size()) {
        tester.AddInput<MLFloat16>("attention_bias", attention_bias_dims, ToFloat16(attention_bias_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (past_key_data.size() && is_static_kv == false) {
        tester.AddInput<MLFloat16>("past_key", past_key_dims, ToFloat16(past_key_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (past_value_data.size() && is_static_kv == false) {
        tester.AddInput<MLFloat16>("past_value", past_value_dims, ToFloat16(past_value_data));
      } else {
        tester.AddOptionalInputEdge<MLFloat16>();
      }

      if (past_seq_len_data.size()) {
        tester.AddInput<int32_t>("past_sequence_length", past_seq_len_dims, past_seq_len_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      if (cache_indir_data.size()) {
        tester.AddInput<int32_t>("cache_indirection", cache_indir_dims, cache_indir_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      constexpr float rel_error = 0.0f;
      constexpr float abs_error = 0.05f;
      tester.AddOutput<MLFloat16>("output", output_dims, ToFloat16(output_data), /*sort*/ false, rel_error, abs_error);

      if (present_key_data.size()) {
        tester.AddOutput<MLFloat16>("present_key", present_key_dims, ToFloat16(present_key_data), /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<MLFloat16>();
      }

      if (present_value_data.size()) {
        tester.AddOutput<MLFloat16>("present_value", present_value_dims, ToFloat16(present_value_data), /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<MLFloat16>();
      }

      if (output_qk_data.size()) {
        tester.AddOutput<MLFloat16>("output_qk", output_qk_dims, ToFloat16(output_qk_data), /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<MLFloat16>();
      }
    } else {
      tester.AddInput<float>("query", query_dims, query);

      if (key.size()) {
        tester.AddInput<float>("key", key_dims, key);
      } else if (past_key_data.size() && is_static_kv == true) {
        tester.AddInput<float>("key", past_key_dims, past_key_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (value.size()) {
        tester.AddInput<float>("value", value_dims, value);
      } else if (past_value_data.size() && is_static_kv == true) {
        tester.AddInput<float>("value", past_value_dims, past_value_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (bias_data.size()) {
        tester.AddInput<float>("bias", bias_dims, bias_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (key_padding_mask_data.size()) {
        tester.AddInput<int32_t>("key_padding_mask", key_padding_mask_dims, key_padding_mask_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      if (attention_bias_data.size()) {
        tester.AddInput<float>("attention_bias", attention_bias_dims, attention_bias_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (past_key_data.size() && is_static_kv == false) {
        tester.AddInput<float>("past_key", past_key_dims, past_key_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (past_value_data.size() && is_static_kv == false) {
        tester.AddInput<float>("past_value", past_value_dims, past_value_data);
      } else {
        tester.AddOptionalInputEdge<float>();
      }

      if (past_seq_len_data.size()) {
        tester.AddInput<int32_t>("past_sequence_length", past_seq_len_dims, past_seq_len_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      if (cache_indir_data.size()) {
        tester.AddInput<int32_t>("cache_indirection", cache_indir_dims, cache_indir_data);
      } else {
        tester.AddOptionalInputEdge<int32_t>();
      }

      constexpr float rel_error = 0.0f;
      constexpr float abs_error = 0.02f;
      tester.AddOutput<float>("output", output_dims, output_data, /*sort*/ false, rel_error, abs_error);

      if (present_key_data.size()) {
        tester.AddOutput<float>("present_key", present_key_dims, present_key_data, /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<float>();
      }

      if (present_value_data.size()) {
        tester.AddOutput<float>("present_value", present_value_dims, present_value_data, /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<float>();
      }

      if (output_qk_data.size()) {
        tester.AddOutput<float>("output_qk", output_qk_dims, output_qk_data, /*sort*/ false, rel_error, abs_error);
      } else {
        tester.AddOptionalOutputEdge<float>();
      }
    }

    if (enable_cuda) {
      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultCudaExecutionProvider());
      tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }

    if (enable_cpu) {
      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultCpuExecutionProvider());
      tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }

    if (enable_dml) {
      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultDmlExecutionProvider());
      tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }

    if (enable_webgpu) {
      std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
      execution_providers.push_back(DefaultWebGpuExecutionProvider());
      tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {}, nullptr, &execution_providers);
    }
  }
}

static void RunMultiHeadAttentionKernel(
    const std::vector<float>& query_data,               // query:                 [batch_size, sequence_length, hidden_size]
    const std::vector<float>& key_data,                 // key:                   [batch_size, kv_sequence_length, hidden_size]
    const std::vector<float>& value_data,               // value:                 [batch_size, kv_sequence_length, v_hidden_size]
    const std::vector<float>& kv_data,                  // packed_kv:             [batch_size, kv_sequence_length, num_heads, 2, head_size]
    const std::vector<float>& qkv_data,                 // packed_qkv:            [batch_size, sequence_length, num_heads, 3, head_size]
    const std::vector<float>& bias_data,                // bias:                  [hidden_size + hidden_size + v_hidden_size]
    const std::vector<float>& attention_bias_data,      // attention_bias:        [1, num_heads, sequence_length, total_sequence_length]
    const std::vector<float>& past_key_data,            // past_key:              [batch_size, num_heads, kv_sequence_length, head_size]
    const std::vector<float>& past_value_data,          // past_value:            [batch_size, num_heads, kv_sequence_length, head_size]
    const std::vector<int32_t>& past_seq_len_data,      // past_sequence_length:  [1]
    const std::vector<int32_t>& cache_indir_data,       // cache_indirection:     [batch_size, num_beams, max_sequence_length]
    const std::vector<float>& present_key_data,         // present_key:           [batch_size, num_heads, total_sequence_length, head_size]
    const std::vector<float>& present_value_data,       // present_value:         [batch_size, num_heads, total_sequence_length, head_size]
    const std::vector<int32_t>& key_padding_mask_data,  // key_padding_mask:      see below
    AttentionMaskType mask_type,                        //                        1 for [batch_size], 2 for [batch_size, kv_sequence_length]
    const std::vector<float>& output_data,              // output:                [batch_size, sequence_length, v_hidden_size]
    const std::vector<float>& output_qk_data,           // output_qk:             [batch_size, num_heads, sequence_length, total_sequence_length]
    AttentionKernelType kernel_type,
    int num_heads,
    int batch_size,
    int sequence_length,
    int kv_sequence_length,
    int hidden_size,
    int v_hidden_size,
    int num_beams,
    int max_sequence_length,
    bool is_static_kv = true,
    bool buffer_share = false,
    bool use_float16 = true,
    bool is_unidirectional = false,
    bool disable_cpu = false,  // some cases not supported in cpu right now.
    bool disable_cuda = false,
    bool disable_webgpu = false,
    bool disable_dml = false) {
  if (kernel_type == AttentionKernelType::AttentionKernel_Default) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "0"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "0"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "0"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "0"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    return;
  }

  if (kernel_type == AttentionKernelType::AttentionKernel_Unfused) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "1"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    return;
  }

  if (kernel_type == AttentionKernelType::AttentionKernel_TrtFusedCrossAttention) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "0"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    return;
  }

#if USE_MEMORY_EFFICIENT_ATTENTION
  if (kernel_type == AttentionKernelType::AttentionKernel_CutlassMemoryEfficientAttention) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "1"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "0"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    return;
  }
#endif

  if (kernel_type == AttentionKernelType::AttentionKernel_TrtFusedAttention) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
            {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "0"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "0"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "0"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "1"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
  }

  if (kernel_type == AttentionKernelType::AttentionKernel_CudnnFlashAttention) {
    ScopedEnvironmentVariables scoped_env_vars{
        EnvVarMap{
            {onnxruntime::contrib::attention::kDisableFlashAttention, "1"},
            {onnxruntime::contrib::attention::kEnableCudnnFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableTrtFlashAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedSelfAttention, "1"},
            {onnxruntime::contrib::attention::kDisableFusedCrossAttention, "1"},
            {onnxruntime::contrib::attention::kDisableMemoryEfficientAttention, "1"}}};
    RunMultiHeadAttentionTest(
        query_data, key_data, value_data, kv_data, qkv_data, bias_data, attention_bias_data,
        past_key_data, past_value_data, past_seq_len_data, cache_indir_data,
        present_key_data, present_value_data, key_padding_mask_data, mask_type,
        output_data, output_qk_data, num_heads, batch_size, sequence_length, kv_sequence_length,
        hidden_size, v_hidden_size, num_beams, max_sequence_length, is_static_kv, buffer_share, use_float16,
        is_unidirectional, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
  }
}

enum RunMultiHeadAttentionTestToggles : uint32_t {
  DISABLE_NONE = 0,
  DISABLE_CPU = 1 << 0,
  DISABLE_CUDA = 1 << 1,
  DISABLE_WEBGPU = 1 << 2,
  DISABLE_DML = 1 << 4,
};
inline RunMultiHeadAttentionTestToggles operator|(RunMultiHeadAttentionTestToggles a, RunMultiHeadAttentionTestToggles b) {
  return static_cast<RunMultiHeadAttentionTestToggles>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
inline RunMultiHeadAttentionTestToggles operator&(RunMultiHeadAttentionTestToggles a, RunMultiHeadAttentionTestToggles b) {
  return static_cast<RunMultiHeadAttentionTestToggles>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

static void RunMultiHeadAttentionTests(AttentionTestData& data,
                                       RunMultiHeadAttentionTestToggles toggles = DISABLE_NONE) {
  bool disable_cpu = toggles & DISABLE_CPU;
  bool disable_cuda = toggles & DISABLE_CUDA;
  bool disable_webgpu = toggles & DISABLE_WEBGPU;
  bool disable_dml = toggles & DISABLE_DML;

  if (data.fp32_output_data.size() > 0) {
    constexpr bool use_float16 = false;

    AttentionKernelType kernel_type = AttentionKernelType::AttentionKernel_Unfused;
    if (!SkipAttentionKernel(data, kernel_type)) {
      RunMultiHeadAttentionKernel(
          data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
          data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
          data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp32_output_data,
          data.fp32_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
          data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
          false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    }

#if USE_MEMORY_EFFICIENT_ATTENTION
    if (data.sequence_length >= contrib::attention::kDefaultMinSeqLenForEfficientAttentionFp32 ||
        data.kv_sequence_length >= contrib::attention::kDefaultMinSeqLenForEfficientAttentionFp32) {
      kernel_type = AttentionKernelType::AttentionKernel_CutlassMemoryEfficientAttention;
      if (!SkipAttentionKernel(data, kernel_type)) {
        RunMultiHeadAttentionKernel(
            data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
            data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
            data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp32_output_data,
            data.fp32_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
            data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
            false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
      }
    }
#endif

    kernel_type = AttentionKernelType::AttentionKernel_Default;
    RunMultiHeadAttentionKernel(
        data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
        data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
        data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp32_output_data,
        data.fp32_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
        data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
        false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
  }

  if (data.fp16_output_data.size() > 0) {
    constexpr bool use_float16 = true;
    AttentionKernelType kernel_type = AttentionKernelType::AttentionKernel_TrtFusedCrossAttention;
    if (!SkipAttentionKernel(data, kernel_type)) {
      RunMultiHeadAttentionKernel(
          data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
          data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
          data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp16_output_data,
          data.fp16_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
          data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
          false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    }

    kernel_type = AttentionKernelType::AttentionKernel_TrtFusedAttention;
    if (!SkipAttentionKernel(data, kernel_type)) {
      RunMultiHeadAttentionKernel(
          data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
          data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
          data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp16_output_data,
          data.fp16_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
          data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
          false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    }

#if USE_MEMORY_EFFICIENT_ATTENTION
    kernel_type = AttentionKernelType::AttentionKernel_CutlassMemoryEfficientAttention;
    if (!SkipAttentionKernel(data, kernel_type)) {
      RunMultiHeadAttentionKernel(
          data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
          data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
          data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp16_output_data,
          data.fp16_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
          data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
          false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    }
#endif

    kernel_type = AttentionKernelType::AttentionKernel_CudnnFlashAttention;
    if (!SkipAttentionKernel(data, kernel_type)) {
      RunMultiHeadAttentionKernel(
          data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
          data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
          data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp16_output_data,
          data.fp16_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
          data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
          false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
    }

    kernel_type = AttentionKernelType::AttentionKernel_Default;
    RunMultiHeadAttentionKernel(
        data.query_data, data.key_data, data.value_data, data.kv_data, data.qkv_data, data.bias_data,
        data.attention_bias_data, data.past_key_data, data.past_value_data, data.past_seq_len_data, data.cache_indir_data,
        data.present_key_data, data.present_value_data, data.key_padding_mask_data, data.mask_type, data.fp16_output_data,
        data.fp16_output_qk_data, kernel_type, data.num_heads, data.batch_size, data.sequence_length, data.kv_sequence_length, data.hidden_size,
        data.v_hidden_size, data.num_beams, data.max_sequence_length, data.is_static_kv, data.buffer_share, use_float16,
        false, disable_cpu, disable_cuda, disable_webgpu, disable_dml);
  }
}

TEST(MultiHeadAttentionTest, CacheIndirectionBeamIndexOutOfRange) {
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {2, 1, 4}, std::vector<float>(8, 0.1f));
  tester.AddInput<float>("key", {2, 1, 4}, std::vector<float>(8, 0.2f));
  tester.AddInput<float>("value", {2, 1, 4}, std::vector<float>(8, 0.3f));
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<int32_t>();
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("past_key", {2, 1, 4, 4}, std::vector<float>(32, 0.4f));
  tester.AddInput<float>("past_value", {2, 1, 4, 4}, std::vector<float>(32, 0.5f));
  tester.AddInput<int32_t>("past_sequence_length", {1}, {2});
  tester.AddInput<int32_t>("cache_indirection", {1, 2, 4}, {0, 2, 0, 0, 0, 0, 0, 0});

  tester.AddOutput<float>("output", {2, 1, 4}, std::vector<float>(8, 0.0f));
  tester.AddOutput<float>("present_key", {2, 1, 4, 4}, std::vector<float>(32, 0.0f));
  tester.AddOutput<float>("present_value", {2, 1, 4, 4}, std::vector<float>(32, 0.0f));
  tester.AddOptionalOutputEdge<float>();

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectFailure, "cache_indirection beam index out of range",
             {}, nullptr, &execution_providers);
}

TEST(MultiHeadAttentionTest, CacheIndirectionBeamWidthOneInvalidIndex) {
  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", 1);

  tester.AddInput<float>("query", {2, 1, 4}, std::vector<float>(8, 0.1f));
  tester.AddInput<float>("key", {2, 1, 4}, std::vector<float>(8, 0.2f));
  tester.AddInput<float>("value", {2, 1, 4}, std::vector<float>(8, 0.3f));
  tester.AddOptionalInputEdge<float>();
  tester.AddOptionalInputEdge<int32_t>();
  tester.AddOptionalInputEdge<float>();
  tester.AddInput<float>("past_key", {2, 1, 4, 4}, std::vector<float>(32, 0.4f));
  tester.AddInput<float>("past_value", {2, 1, 4, 4}, std::vector<float>(32, 0.5f));
  tester.AddInput<int32_t>("past_sequence_length", {1}, {2});
  tester.AddInput<int32_t>("cache_indirection", {2, 1, 4}, {0, 1, 0, 0, 0, 0, 0, 0});

  tester.AddOutput<float>("output", {2, 1, 4}, std::vector<float>(8, 0.0f));
  tester.AddOutput<float>("present_key", {2, 1, 4, 4}, std::vector<float>(32, 0.0f));
  tester.AddOutput<float>("present_value", {2, 1, 4, 4}, std::vector<float>(32, 0.0f));
  tester.AddOptionalOutputEdge<float>();

  std::vector<std::unique_ptr<IExecutionProvider>> execution_providers;
  execution_providers.push_back(DefaultCpuExecutionProvider());
  tester.Run(OpTester::ExpectResult::kExpectFailure, "cache_indirection beam index out of range",
             {}, nullptr, &execution_providers);
}

// Test fused cross attention kernel
// It requires head_size > 32 and head_size <= 64 for T4 GPU; hidden_size == v_hidden_size.
TEST(MultiHeadAttentionTest, CrossAttention_Batch2_HeadSize40) {
  AttentionTestData data;
  GetCrossAttentionData_HeadSize40(data);
  RunMultiHeadAttentionTests(data);

  GetCrossAttentionData_HeadSize40_NoBias(data);
  RunMultiHeadAttentionTests(data);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch2_HeadSize32_RightSidePadding_Mask1D) {
  AttentionTestData data;
  GetCrossAttentionData_Batch2_HeadSize32_RightSidePadding(data, true);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);

  GetCrossAttentionData_Batch2_HeadSize32_RightSidePadding_NoBias(data, true);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch2_HeadSize32_RightSidePadding_Mask2D) {
  AttentionTestData data;
  GetCrossAttentionData_Batch2_HeadSize32_RightSidePadding(data, false);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);

  GetCrossAttentionData_Batch2_HeadSize32_RightSidePadding_NoBias(data, false);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch1_HeadSize32_LeftSidePadding_Mask2D) {
  AttentionTestData data;
  GetCrossAttentionData_Batch1_HeadSize32_LeftSidePadding(data);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);

  GetCrossAttentionData_Batch1_HeadSize32_LeftSidePadding_NoBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch2_HeadSize32_NoBias_NoMask_PackedKV) {
  AttentionTestData data;
  GetCrossAttentionData_Batch2_HeadSize32_NoBias_NoMask_PackedKV(data);
  RunMultiHeadAttentionTests(data, DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, SelfAttention_Batch2_HeadSize32_NoBias_NoMask_PackedQKV) {
  AttentionTestData data;
  GetSelfAttentionData_Batch2_HeadSize32_NoBias_NoMask_PackedQKV(data);
  RunMultiHeadAttentionTests(data, DISABLE_WEBGPU);
}

// This tests qk_head_size != v_head_size
TEST(MultiHeadAttentionTest, CrossAttention_Batch2_HeadSize16_8) {
  AttentionTestData data;
  GetCrossAttentionData_HeadSize16_8(data);
  RunMultiHeadAttentionTests(data);

  GetCrossAttentionData_HeadSize16_8_NoBias(data);
  RunMultiHeadAttentionTests(data);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch1_HeadSize16) {
  AttentionTestData data;
  GetCrossAttentionData_HeadSize16(data);
  RunMultiHeadAttentionTests(data);

  GetCrossAttentionData_HeadSize16_NoBias(data);
  RunMultiHeadAttentionTests(data);
}

TEST(MultiHeadAttentionTest, CrossAttention_Batch1_HeadSize8) {
  AttentionTestData data;
  GetCrossAttentionData_HeadSize8_NoBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_CUDA);
}

// TODO (pavignol): Fix this regression
// Bug #50220930
#ifndef USE_DML
TEST(MultiHeadAttentionTest, CrossAttentionWithPast) {
  AttentionTestData data;
  GetCrossAttentionDataWithPast(data);
  RunMultiHeadAttentionTests(data, DISABLE_WEBGPU);
}
#endif

TEST(MultiHeadAttentionTest, SelfAttention_WithPast_WithAttnBias_ForT5) {
  AttentionTestData data;
  GetSelfAttentionData_WithPast_WithAttnBias_ForT5(data);
  RunMultiHeadAttentionTests(data, DISABLE_CPU);
}

TEST(MultiHeadAttentionTest, AttentionCutlassRelPosBias) {
  AttentionTestData data;
  GetAttentionDataCutlassAttnBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, CrossAttention_DiffSequenceLengths) {
  // Whisper decoder cross attention without mask and different sequence lengths for Q and K/V
  AttentionTestData data;
  GetCrossAttentionData_DiffSequenceLengths(data);
  RunMultiHeadAttentionTests(data, DISABLE_WEBGPU);

  GetCrossAttentionData_DiffSequenceLengths_HeadSize8(data);
  RunMultiHeadAttentionTests(data, DISABLE_CUDA | DISABLE_WEBGPU);

  GetCrossAttentionData_DiffSequenceLengths_HeadSize8_NoBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_CUDA | DISABLE_WEBGPU);
}

TEST(MultiHeadAttentionTest, SelfAttention_WithPastAndPresent_NoMask_NoRelPosBias) {
  // Whisper decoder self attention with past_kv and present_kv
  AttentionTestData data;
  GetSelfAttentionData_WithPastAndPresent_NoMask_NoAttnBias(data);
  RunMultiHeadAttentionTests(data);

  GetSelfAttentionData_WithPastAndPresent_HeadSize8_NoMask_NoAttnBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_CUDA);

  GetSelfAttentionData_WithPastAndPresent_HeadSize8_NoMask_NoAttnBias_NoBias(data);
  RunMultiHeadAttentionTests(data, DISABLE_CUDA);
}

// This test is disabled since it is not used in Whisper anymore.
TEST(MultiHeadAttentionTest, DISABLED_CrossAttention_WithPastPassedInDirectly_NoMask) {
  // Whisper decoder cross attention with past_kv in place of current KV and no present_kv
  AttentionTestData data;
  GetCrossAttentionData_WithPastPassedInDirectly_NoMask(data);
  RunMultiHeadAttentionTests(data);
}

TEST(MultiHeadAttentionTest, SelfAttention_PastPresentBufferShare_UsingDMMHAInsideMHA) {
  // Whisper decoder self attention with past_kv, present_kv, buffer sharing enabled, mask, and bias
  // Used in decoder-with-past's self-attention layers
  // For CUDA, K caches are transposed and reshaped from 4D to 5D for DecoderMaskedMultiHeadAttention
  // See onnxruntime/core/graph/contrib_ops/bert_defs.cc for more details
  AttentionTestData data;
  GetSelfAttention_PastPresentBufferShare_UsingDMMHAInsideMHA(data);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU | DISABLE_DML);
}

TEST(MultiHeadAttentionTest, CrossAttention_DiffSequenceLengths_UsingDMMHAInsideMHA) {
  // Whisper decoder cross attention with past_kv used directly as K and V, no mask, and bias
  // Used in decoder-with-past's cross-attention layers
  AttentionTestData data;
  GetCrossAttention_DiffSequenceLengths_UsingDMMHAInsideMHA(data);
  RunMultiHeadAttentionTests(data, DISABLE_CPU | DISABLE_WEBGPU | DISABLE_DML);
}

// ---------------------------------------------------------------------------
// Local (sliding window) attention tests for ModernBERT support
// ---------------------------------------------------------------------------

// Compute naive bidirectional windowed attention for reference output.
// Q, K, V are stored in BNSH layout: [batch, num_heads, seq, head_size].
// Returns output in BSH layout: [batch, seq, num_heads * head_size].
static std::vector<float> NaiveWindowedAttention(
    const std::vector<float>& Q,  // [B, N, S, H]
    const std::vector<float>& K,  // [B, N, S, H]
    const std::vector<float>& V,  // [B, N, S, H]
    int batch, int num_heads, int seq_len, int head_size, int window) {
  const int half_w = window / 2;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_size));
  const int total = batch * num_heads * seq_len * head_size;
  ORT_ENFORCE(static_cast<int>(Q.size()) == total);

  std::vector<float> output(batch * seq_len * num_heads * head_size, 0.0f);

  for (int b = 0; b < batch; ++b) {
    for (int n = 0; n < num_heads; ++n) {
      for (int q = 0; q < seq_len; ++q) {
        // compute scores
        std::vector<float> scores(seq_len, -std::numeric_limits<float>::infinity());
        for (int k = 0; k < seq_len; ++k) {
          if (std::abs(q - k) <= half_w) {
            float dot = 0.0f;
            for (int d = 0; d < head_size; ++d) {
              dot += Q[((b * num_heads + n) * seq_len + q) * head_size + d] *
                     K[((b * num_heads + n) * seq_len + k) * head_size + d];
            }
            scores[k] = dot * scale;
          }
        }
        // softmax
        float max_s = *std::max_element(scores.begin(), scores.end());
        float sum = 0.0f;
        for (int k = 0; k < seq_len; ++k) {
          if (scores[k] > -1e30f) {
            scores[k] = std::exp(scores[k] - max_s);
            sum += scores[k];
          } else {
            scores[k] = 0.0f;
          }
        }
        for (float& s : scores) s /= sum;
        // weighted sum over V; output is BSH layout: [b, q, n*h + d]
        for (int k = 0; k < seq_len; ++k) {
          if (scores[k] == 0.0f) continue;
          for (int d = 0; d < head_size; ++d) {
            output[(b * seq_len + q) * (num_heads * head_size) + n * head_size + d] +=
                scores[k] * V[((b * num_heads + n) * seq_len + k) * head_size + d];
          }
        }
      }
    }
  }
  return output;
}

// Helper: transpose from BSH to BNSH.
static std::vector<float> BSH_to_BNSH(const std::vector<float>& bsh,
                                       int batch, int seq, int num_heads, int head_size) {
  std::vector<float> bnsh(batch * num_heads * seq * head_size);
  for (int b = 0; b < batch; ++b)
    for (int s = 0; s < seq; ++s)
      for (int n = 0; n < num_heads; ++n)
        for (int h = 0; h < head_size; ++h)
          bnsh[((b * num_heads + n) * seq + s) * head_size + h] =
              bsh[(b * seq + s) * (num_heads * head_size) + n * head_size + h];
  return bnsh;
}

static void RunLocalWindowMHATest(int batch, int seq_len, int num_heads, int head_size, int window) {
  const int hidden = num_heads * head_size;
  const int total = batch * seq_len * hidden;

  // Random reproducible inputs in BSH layout.
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> query_bsh(total), key_bsh(total), value_bsh(total);
  for (auto& v : query_bsh) v = dist(rng);
  for (auto& v : key_bsh) v = dist(rng);
  for (auto& v : value_bsh) v = dist(rng);

  // Reference: convert to BNSH, compute windowed attention, result is already BSH.
  auto Q_bnsh = BSH_to_BNSH(query_bsh, batch, seq_len, num_heads, head_size);
  auto K_bnsh = BSH_to_BNSH(key_bsh, batch, seq_len, num_heads, head_size);
  auto V_bnsh = BSH_to_BNSH(value_bsh, batch, seq_len, num_heads, head_size);
  auto expected = NaiveWindowedAttention(Q_bnsh, K_bnsh, V_bnsh, batch, num_heads, seq_len, head_size, window);

  bool enable_cpu = (nullptr != DefaultCpuExecutionProvider().get());
  if (!enable_cpu) return;

  OpTester tester("MultiHeadAttention", 1, onnxruntime::kMSDomain);
  tester.AddAttribute<int64_t>("num_heads", static_cast<int64_t>(num_heads));
  tester.AddAttribute<int64_t>("local_window_size", static_cast<int64_t>(window));

  tester.AddInput<float>("query", {batch, seq_len, hidden}, query_bsh);
  tester.AddInput<float>("key",   {batch, seq_len, hidden}, key_bsh);
  tester.AddInput<float>("value", {batch, seq_len, hidden}, value_bsh);
  // Optional inputs 3-9 are not used.
  tester.AddOptionalInputEdge<float>();  // bias
  tester.AddOptionalInputEdge<int32_t>();  // key_padding_mask
  tester.AddOptionalInputEdge<float>();  // attention_bias

  tester.AddOutput<float>("output", {batch, seq_len, hidden}, expected, /*relative_error=*/1e-4f, /*absolute_error=*/1e-4f);

  tester.Run(OpTester::ExpectResult::kExpectSuccess, "", {kCudaExecutionProvider, kWebGpuExecutionProvider, kDmlExecutionProvider});
}

TEST(MultiHeadAttentionTest, LocalWindow_Batch1_Seq8_Window4) {
  RunLocalWindowMHATest(/*batch=*/1, /*seq_len=*/8, /*num_heads=*/2, /*head_size=*/8, /*window=*/4);
}

TEST(MultiHeadAttentionTest, LocalWindow_Batch2_Seq8_Window4) {
  RunLocalWindowMHATest(/*batch=*/2, /*seq_len=*/8, /*num_heads=*/2, /*head_size=*/8, /*window=*/4);
}

TEST(MultiHeadAttentionTest, LocalWindow_Batch1_Seq128_Window64) {
  RunLocalWindowMHATest(/*batch=*/1, /*seq_len=*/128, /*num_heads=*/4, /*head_size=*/16, /*window=*/64);
}

TEST(MultiHeadAttentionTest, LocalWindow_Batch4_Seq128_Window64) {
  RunLocalWindowMHATest(/*batch=*/4, /*seq_len=*/128, /*num_heads=*/4, /*head_size=*/16, /*window=*/64);
}

TEST(MultiHeadAttentionTest, LocalWindow_Batch1_Seq512_Window128) {
  // Matches ModernBERT's default local attention window.
  RunLocalWindowMHATest(/*batch=*/1, /*seq_len=*/512, /*num_heads=*/4, /*head_size=*/16, /*window=*/128);
}

TEST(MultiHeadAttentionTest, LocalWindow_Batch4_Seq512_Window128) {
  RunLocalWindowMHATest(/*batch=*/4, /*seq_len=*/512, /*num_heads=*/4, /*head_size=*/16, /*window=*/128);
}

TEST(MultiHeadAttentionTest, LocalWindow_WindowedOutputDiffersFromFullAttention) {
  // Sanity check: windowed output (small window) should differ from full attention,
  // confirming the mask is actually applied.
  RunLocalWindowMHATest(/*batch=*/1, /*seq_len=*/32, /*num_heads=*/2, /*head_size=*/8, /*window=*/8);
}

}  // namespace test
}  // namespace onnxruntime
