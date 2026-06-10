/*
 * Bifrost — Activation functions and elementwise ops for gfx1201
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include "bifrost_common.h"

// SiLU: x * sigmoid(x)
__global__ void silu_kernel(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        out[i] = v / (1.0f + __expf(-v));
    }
}

// SiLU backward: grad_x = grad * (sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x)))
__global__ void silu_backward_kernel(const float* x, const float* grad_out, float* grad_x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float sig = 1.0f / (1.0f + __expf(-v));
        grad_x[i] = grad_out[i] * sig * (1.0f + v * (1.0f - sig));
    }
}

// SwiGLU: silu(gate) * up — fused to avoid extra memory round-trip
__global__ void swiglu_kernel(const float* gate, const float* up, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float silu_g = g / (1.0f + __expf(-g));
        out[i] = silu_g * up[i];
    }
}

// Softmax along last dim — each block handles one row
__global__ void softmax_kernel(const float* x, float* out, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const float* xr = x   + row * cols;
          float* or_ = out + row * cols;

    // Max for numerical stability
    float m = -1e9f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        m = fmaxf(m, xr[c]);
    __shared__ float shared_max;
    if (threadIdx.x == 0) shared_max = -1e9f;
    __syncthreads();
    atomicMax((int*)&shared_max, __float_as_int(m));
    __syncthreads();
    m = shared_max;

    // Sum of exp
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        s += __expf(xr[c] - m);
    __shared__ float shared_sum;
    if (threadIdx.x == 0) shared_sum = 0.0f;
    __syncthreads();
    atomicAdd(&shared_sum, s);
    __syncthreads();
    s = shared_sum;

    float inv_s = 1.0f / (s + 1e-9f);
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        or_[c] = __expf(xr[c] - m) * inv_s;
}

// Cross-entropy loss: -log(softmax(logits)[target])
__global__ void cross_entropy_kernel(
    const float* logits,  // [N, vocab]
    const int*   targets, // [N]
          float* loss,    // [N]
    int N, int vocab
) {
    int i = blockIdx.x;
    if (i >= N) return;

    const float* log_row = logits + i * vocab;
    int tgt = targets[i];

    float m = -1e9f;
    for (int v = 0; v < vocab; ++v) m = fmaxf(m, log_row[v]);

    float s = 0.0f;
    for (int v = 0; v < vocab; ++v) s += __expf(log_row[v] - m);

    loss[i] = -(log_row[tgt] - m - __logf(s + 1e-9f));
}

// ── Host launchers ────────────────────────────────────────────────────────────

extern "C" void bifrost_silu(const float* x, float* out, int n, hipStream_t stream) {
    int threads = 256;
    hipLaunchKernelGGL(silu_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream, x, out, n);
    BIFROST_CHECK(hipGetLastError());
}

extern "C" void bifrost_silu_backward(const float* x, const float* grad, float* grad_x, int n, hipStream_t stream) {
    int threads = 256;
    hipLaunchKernelGGL(silu_backward_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream, x, grad, grad_x, n);
    BIFROST_CHECK(hipGetLastError());
}

extern "C" void bifrost_swiglu(const float* gate, const float* up, float* out, int n, hipStream_t stream) {
    int threads = 256;
    hipLaunchKernelGGL(swiglu_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream, gate, up, out, n);
    BIFROST_CHECK(hipGetLastError());
}

extern "C" void bifrost_softmax(const float* x, float* out, int rows, int cols, hipStream_t stream) {
    hipLaunchKernelGGL(softmax_kernel, dim3(rows), dim3(256), 0, stream, x, out, rows, cols);
    BIFROST_CHECK(hipGetLastError());
}

extern "C" void bifrost_cross_entropy(
    const float* logits, const int* targets, float* loss,
    int N, int vocab, hipStream_t stream
) {
    hipLaunchKernelGGL(cross_entropy_kernel, dim3(N), dim3(1), 0, stream, logits, targets, loss, N, vocab);
    BIFROST_CHECK(hipGetLastError());
}
