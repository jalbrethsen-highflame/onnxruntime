#include <numeric>

#include "mlasi.h"

void
MlasFlashAttentionThreaded(
    void* argptr,
    std::ptrdiff_t thread_id
)
{
    const MlasFlashAttentionThreadedArgs* args = reinterpret_cast<MlasFlashAttentionThreadedArgs*>(argptr);
    ptrdiff_t q_block_size = static_cast<ptrdiff_t>(args->q_block_size);
    ptrdiff_t kv_block_size = static_cast<ptrdiff_t>(args->kv_block_size);
    ptrdiff_t batch_size = static_cast<ptrdiff_t>(args->batch_size);
    ptrdiff_t num_heads = static_cast<ptrdiff_t>(args->num_heads);
    ptrdiff_t q_sequence_length = static_cast<ptrdiff_t>(args->q_sequence_length);
    ptrdiff_t kv_sequence_length = static_cast<ptrdiff_t>(args->kv_sequence_length);
    ptrdiff_t qk_head_size = static_cast<ptrdiff_t>(args->qk_head_size);
    ptrdiff_t v_head_size = static_cast<ptrdiff_t>(args->v_head_size);
    float* buffer = args->buffer;
    ptrdiff_t buffer_size_per_thread = static_cast<ptrdiff_t>(args->buffer_size_per_thread);
    ptrdiff_t thread_count = static_cast<ptrdiff_t>(args->thread_count);
    const float* query = args->query;
    const float* key = args->key;
    const float* value = args->value;
    float* output = args->output;
    // half_w < 0 means full (unwindowed) attention.
    ptrdiff_t half_w = (args->local_window_size > 0) ? static_cast<ptrdiff_t>(args->local_window_size / 2) : -1;

#if defined(MLAS_TARGET_AMD64) || defined(MLAS_TARGET_LARCH64)
    auto&& mlas_platform = GetMlasPlatform();
#endif

    ptrdiff_t q_chunk_count = (q_sequence_length + (q_block_size - 1)) / q_block_size;

    ptrdiff_t task_start = 0;
    ptrdiff_t task_end = 0;
    ptrdiff_t total_task_count = batch_size * num_heads * q_chunk_count;
    ptrdiff_t quotient = total_task_count / thread_count;
    ptrdiff_t remainder = total_task_count % thread_count;
    if (thread_id < remainder) {
        task_start = (quotient + 1) * thread_id;
        task_end = task_start + quotient + 1;
    } else {
        task_start = quotient * thread_id + remainder;
        task_end = task_start + quotient;
    }

    for (ptrdiff_t task_index = task_start; task_index < task_end; ++task_index) {
        ptrdiff_t batch_idx = task_index;
        ptrdiff_t q_idx = (batch_idx % q_chunk_count) * q_block_size;
        batch_idx /= q_chunk_count;
        ptrdiff_t head_idx = batch_idx % num_heads;
        batch_idx /= num_heads;

        char* buffer_current_thread = reinterpret_cast<char*>(buffer) + thread_id * buffer_size_per_thread;
        float* l = reinterpret_cast<float*>(buffer_current_thread);
        float* m = l + q_block_size;
        for (ptrdiff_t t = 0; t < q_block_size; ++t) {
            m[t] = std::numeric_limits<float>::lowest();
        }
        float* intermediate = m + q_block_size;
        float* temp_output = intermediate + q_block_size * kv_block_size;
        float negmax = 0;

        // When windowed, restrict KV iteration to [kv_start, kv_end). Fully-outside blocks
        // are skipped entirely, giving O(n) work per sequence. Boundary blocks get element-wise
        // masking for tokens outside each query token's window.
        ptrdiff_t kv_start = (half_w >= 0)
            ? (std::max((ptrdiff_t)0, q_idx - half_w) / kv_block_size) * kv_block_size
            : 0;
        ptrdiff_t kv_end = (half_w >= 0)
            ? std::min(kv_sequence_length, q_idx + q_block_size + half_w)
            : kv_sequence_length;

        bool first_kv_block = true;
        for (ptrdiff_t ir = kv_start; ir < kv_end; ir += kv_block_size) {
            /*
                S = Q[batch_idx, head_idx, q_idx:q_idx+q_block_size, :] * (K[batch_idx, head_idx, ir:ir+kv_block_size, :]).T
                old_m = m
                m = max(m, rowmax(S))
                diff = old_m - m
                S = exp(S - m)
                l = exp(diff) * l + rowsum(S)
                O = diag(exp(diff)) * O + S * V[batch_idx, head_idx, ir:ir+kv_block_size, :]
            */
            ptrdiff_t h = batch_idx * num_heads + head_idx;
            const float* inputQ = query + (h * q_sequence_length + q_idx) * qk_head_size;
            const float* inputK = key + (h * kv_sequence_length + ir) * qk_head_size;
            const float* inputV = value + (h * kv_sequence_length + ir) * v_head_size;

            size_t row_size_q_capped = static_cast<size_t>(std::min(q_block_size, q_sequence_length - q_idx));
            size_t row_size_kv_capped = static_cast<size_t>(std::min(kv_block_size, kv_sequence_length - ir));

            MlasSgemmOperation(CBLAS_TRANSPOSE::CblasNoTrans,
                     CBLAS_TRANSPOSE::CblasTrans,
                     row_size_q_capped,
                     row_size_kv_capped,
                     static_cast<size_t>(qk_head_size),
                     args->scale,
                     inputQ,
                     static_cast<size_t>(qk_head_size),
                     inputK,
                     static_cast<size_t>(qk_head_size),
                     0.0f,
                     intermediate,
                     row_size_kv_capped);

            // For windowed attention, mask out KV positions outside each query token's window.
            // This handles the boundary blocks (first and last in the window) where partial overlap
            // may exist. Interior blocks are fully within the window and need no masking.
            if (half_w >= 0) {
                for (ptrdiff_t irow = 0; irow < static_cast<ptrdiff_t>(row_size_q_capped); ++irow) {
                    float* p = intermediate + irow * row_size_kv_capped;
                    ptrdiff_t q_pos = q_idx + irow;
                    for (ptrdiff_t j = 0; j < static_cast<ptrdiff_t>(row_size_kv_capped); ++j) {
                        ptrdiff_t kv_pos = ir + j;
                        if (std::abs(q_pos - kv_pos) > half_w) {
                            p[j] = -std::numeric_limits<float>::infinity();
                        }
                    }
                }
            }

            for (ptrdiff_t irow = 0; irow < static_cast<ptrdiff_t>(row_size_q_capped); ++irow) {
                float* p = intermediate + irow * row_size_kv_capped;

#if defined(MLAS_TARGET_AMD64) || defined(MLAS_TARGET_LARCH64)
                float rowmax = mlas_platform.ReduceMaximumF32Kernel(p, row_size_kv_capped);
#else
                float rowmax = MlasReduceMaximumF32Kernel(p, row_size_kv_capped);
#endif
                float m_diff = m[irow];
                m[irow] = std::max(m[irow], rowmax);  // new m
                negmax = -m[irow];
                m_diff -= m[irow];  // old - new (less than 0)

#if defined(MLAS_TARGET_AMD64)
                float rowsum = mlas_platform.ComputeSumExpF32Kernel(p, p, row_size_kv_capped, &negmax);
#else
                float rowsum = MlasComputeSumExpF32Kernel(p, p, row_size_kv_capped, &negmax);
#endif

                if (!first_kv_block) {
                    float exp_diff = std::exp(m_diff);
                    l[irow] = exp_diff * l[irow] + rowsum;

                    for (ptrdiff_t icol = 0; icol < v_head_size; ++icol) {
                        temp_output[irow * v_head_size + icol] = exp_diff * temp_output[irow * v_head_size + icol];
                    }
                } else {
                    l[irow] = rowsum;
                    // First KV block: no need to scale the old result because it is zero.
                }
            }
            MlasSgemmOperation(CBLAS_TRANSPOSE::CblasNoTrans,
                     CBLAS_TRANSPOSE::CblasNoTrans,
                     row_size_q_capped,
                     static_cast<size_t>(v_head_size),
                     row_size_kv_capped,
                     1.0f,
                     intermediate,
                     row_size_kv_capped,
                     inputV,
                     static_cast<size_t>(v_head_size),
                     first_kv_block ? 0.0f : 1.0f,
                     temp_output,
                     static_cast<size_t>(v_head_size));
            first_kv_block = false;
        }

        float* output_row = output + ((batch_idx * q_sequence_length + q_idx) * num_heads + head_idx) * v_head_size;
        ptrdiff_t row_size_q_valid = std::min(q_block_size, q_sequence_length - q_idx);
        // TODO: leverage advanced instruction sets
        for (ptrdiff_t irow = 0; irow < row_size_q_valid; ++irow) {
            for (ptrdiff_t icol = 0; icol < v_head_size; ++icol) {
                output_row[icol] = temp_output[irow * v_head_size + icol] / l[irow];
            }
            output_row += num_heads * v_head_size;
        }
    }
}

void
MLASCALL
MlasFlashAttention(
    MlasFlashAttentionThreadedArgs* args,
    MLAS_THREADPOOL* ThreadPool
)
{
    MlasExecuteThreaded(
        MlasFlashAttentionThreaded,
        static_cast<void *>(args),
        static_cast<std::ptrdiff_t>(args->thread_count),
        ThreadPool);
}
