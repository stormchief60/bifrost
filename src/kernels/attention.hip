/*
 * Bifrost — Fused Multi-Head Attention for gfx1201
 *
 * Computes: softmax(Q @ K^T / sqrt(d_head)) @ V  in one kernel pass.
 * Uses online softmax (no second pass needed) and causal masking.
 *
 * Shapes:
 *   Q, K, V: [batch, heads, seq, head_dim]
 *   out:     [batch, heads, seq, head_dim]
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include "bifrost_common.h"

#define MAX_SEQ 2048
#define WARP_SIZE 32    // RDNA 4 (gfx1201) uses wavefront32

// Online softmax reduction within a warp
__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down(val, offset));
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        val += __shfl_down(val, offset);
    return val;
}

// One thread per query position, processes full key sequence
__global__ void attention_kernel(
    const float* __restrict__ Q,    // [B, H, T, D]
    const float* __restrict__ K,    // [B, H, T, D]
    const float* __restrict__ V,    // [B, H, T, D]
          float* __restrict__ out,  // [B, H, T, D]
    int B, int H, int T, int D,
    float scale,
    bool causal
) {
    int b = blockIdx.z;
    int h = blockIdx.y;
    int q_pos = blockIdx.x * blockDim.x + threadIdx.x;

    if (q_pos >= T) return;

    int bhT = (b * H + h) * T;
    int bhTD = bhT * D;

    const float* q = Q + bhTD + q_pos * D;
    const float* k = K + bhTD;
    const float* v = V + bhTD;
          float* o = out + bhTD + q_pos * D;

    // Compute attention scores Q·K^T with online softmax
    float m = -1e9f;   // running max
    float s = 0.0f;    // running sum of exp

    // Accumulator for output
    float acc[128] = {0.0f};   // head_dim <= 128

    int k_end = causal ? (q_pos + 1) : T;

    for (int k_pos = 0; k_pos < k_end; ++k_pos) {
        // Dot product q · k[k_pos]
        float score = 0.0f;
        for (int d = 0; d < D; ++d)
            score += q[d] * k[k_pos * D + d];
        score *= scale;

        // Online softmax update
        float new_m = fmaxf(m, score);
        float exp_score = __expf(score - new_m);
        float scale_old = __expf(m - new_m);

        s = s * scale_old + exp_score;

        for (int d = 0; d < D; ++d)
            acc[d] = acc[d] * scale_old + exp_score * v[k_pos * D + d];

        m = new_m;
    }

    // Normalize and write output
    float inv_s = 1.0f / (s + 1e-9f);
    for (int d = 0; d < D; ++d)
        o[d] = acc[d] * inv_s;
}

extern "C" void bifrost_attention(
    const float* Q, const float* K, const float* V, float* out,
    int B, int H, int T, int D,
    bool causal,
    hipStream_t stream
) {
    float scale = 1.0f / sqrtf((float)D);
    int threads = 32;
    dim3 block(threads);
    dim3 grid((T + threads - 1) / threads, H, B);
    hipLaunchKernelGGL(attention_kernel, grid, block, 0, stream,
                       Q, K, V, out, B, H, T, D, scale, causal);
    BIFROST_CHECK(hipGetLastError());
}
