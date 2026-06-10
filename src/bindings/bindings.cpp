/*
 * Bifrost — PyBind11 Python bindings
 *
 * Exposes all HIP kernels to Python as numpy-compatible calls.
 * No PyTorch dependency — pure HIP + numpy.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <hip/hip_runtime.h>
#include <cstring>

namespace py = pybind11;

// Forward declarations of C launchers from .hip files
extern "C" {
    void bifrost_matmul(const float*, const float*, float*, int, int, int, float, float, hipStream_t);
    void bifrost_batched_matmul(const float*, const float*, float*, int, int, int, int, hipStream_t);
    void bifrost_attention(const float*, const float*, const float*, float*, int, int, int, int, bool, hipStream_t);
    void bifrost_rmsnorm(const float*, const float*, float*, int, int, float, hipStream_t);
    void bifrost_rmsnorm_backward(const float*, const float*, const float*, float*, float*, int, int, float, hipStream_t);
    void bifrost_silu(const float*, float*, int, hipStream_t);
    void bifrost_silu_backward(const float*, const float*, float*, int, hipStream_t);
    void bifrost_swiglu(const float*, const float*, float*, int, hipStream_t);
    void bifrost_softmax(const float*, float*, int, int, hipStream_t);
    void bifrost_cross_entropy(const float*, const int*, float*, int, int, hipStream_t);
    void bifrost_adamw_step(float*, float*, float*, const float*, int, int, float, float, float, float, float, hipStream_t);
}

// Helper: allocate GPU memory, copy from numpy, return device pointer
static float* to_gpu(py::array_t<float> arr) {
    auto buf = arr.request();
    size_t bytes = buf.size * sizeof(float);
    float* dev;
    hipMalloc(&dev, bytes);
    hipMemcpy(dev, buf.ptr, bytes, hipMemcpyHostToDevice);
    return dev;
}

static int* to_gpu_int(py::array_t<int> arr) {
    auto buf = arr.request();
    size_t bytes = buf.size * sizeof(int);
    int* dev;
    hipMalloc(&dev, bytes);
    hipMemcpy(dev, buf.ptr, bytes, hipMemcpyHostToDevice);
    return dev;
}

static py::array_t<float> from_gpu(float* dev, std::vector<ssize_t> shape) {
    size_t n = 1;
    for (auto s : shape) n *= s;
    py::array_t<float> out(shape);
    hipMemcpy(out.mutable_data(), dev, n * sizeof(float), hipMemcpyDeviceToHost);
    hipFree(dev);
    return out;
}

// ── Python-facing functions ───────────────────────────────────────────────────

py::array_t<float> py_matmul(py::array_t<float> A, py::array_t<float> B,
                              float alpha = 1.0f, float beta = 0.0f) {
    auto ab = A.request(), bb = B.request();
    int M = ab.shape[0], K = ab.shape[1], N = bb.shape[1];

    float* dA = to_gpu(A);
    float* dB = to_gpu(B);
    float* dC; hipMalloc(&dC, M * N * sizeof(float));

    bifrost_matmul(dA, dB, dC, M, N, K, alpha, beta, 0);
    hipDeviceSynchronize();

    hipFree(dA); hipFree(dB);
    return from_gpu(dC, {M, N});
}

py::array_t<float> py_attention(
    py::array_t<float> Q, py::array_t<float> K,
    py::array_t<float> V, bool causal = true
) {
    auto qb = Q.request();
    int B = qb.shape[0], H = qb.shape[1], T = qb.shape[2], D = qb.shape[3];

    float* dQ = to_gpu(Q);
    float* dK = to_gpu(K);
    float* dV = to_gpu(V);
    float* dO; hipMalloc(&dO, B * H * T * D * sizeof(float));

    bifrost_attention(dQ, dK, dV, dO, B, H, T, D, causal, 0);
    hipDeviceSynchronize();

    hipFree(dQ); hipFree(dK); hipFree(dV);
    return from_gpu(dO, {B, H, T, D});
}

py::array_t<float> py_rmsnorm(py::array_t<float> x, py::array_t<float> w, float eps = 1e-5f) {
    auto xb = x.request();
    int N = 1;
    for (int i = 0; i < xb.ndim - 1; ++i) N *= xb.shape[i];
    int D = xb.shape[xb.ndim - 1];

    float* dx = to_gpu(x);
    float* dw = to_gpu(w);
    float* dout; hipMalloc(&dout, N * D * sizeof(float));

    bifrost_rmsnorm(dx, dw, dout, N, D, eps, 0);
    hipDeviceSynchronize();

    hipFree(dx); hipFree(dw);

    auto shape = xb.shape;
    return from_gpu(dout, std::vector<ssize_t>(shape, shape + xb.ndim));
}

py::array_t<float> py_swiglu(py::array_t<float> gate, py::array_t<float> up) {
    auto gb = gate.request();
    int n = gb.size;
    float* dg = to_gpu(gate);
    float* du = to_gpu(up);
    float* dout; hipMalloc(&dout, n * sizeof(float));
    bifrost_swiglu(dg, du, dout, n, 0);
    hipDeviceSynchronize();
    hipFree(dg); hipFree(du);
    return from_gpu(dout, std::vector<ssize_t>(gb.shape, gb.shape + gb.ndim));
}

py::array_t<float> py_softmax(py::array_t<float> x) {
    auto xb = x.request();
    int rows = xb.size / xb.shape[xb.ndim - 1];
    int cols = xb.shape[xb.ndim - 1];
    float* dx = to_gpu(x);
    float* dout; hipMalloc(&dout, rows * cols * sizeof(float));
    bifrost_softmax(dx, dout, rows, cols, 0);
    hipDeviceSynchronize();
    hipFree(dx);
    return from_gpu(dout, std::vector<ssize_t>(xb.shape, xb.shape + xb.ndim));
}

py::array_t<float> py_cross_entropy(py::array_t<float> logits, py::array_t<int> targets) {
    auto lb = logits.request();
    int N = lb.shape[0], vocab = lb.shape[1];
    float* dl = to_gpu(logits);
    int*   dt = to_gpu_int(targets);
    float* dloss; hipMalloc(&dloss, N * sizeof(float));
    bifrost_cross_entropy(dl, dt, dloss, N, vocab, 0);
    hipDeviceSynchronize();
    hipFree(dl); hipFree(dt);
    return from_gpu(dloss, {N});
}

void py_adamw_step(
    py::array_t<float> param, py::array_t<float> m, py::array_t<float> v,
    py::array_t<float> grad, int step,
    float lr = 3e-4f, float beta1 = 0.9f, float beta2 = 0.95f,
    float eps = 1e-8f, float weight_decay = 0.1f
) {
    // In-place: param, m, v are modified on GPU and copied back
    int n = param.request().size;
    float* dp = to_gpu(param); float* dm = to_gpu(m);
    float* dv = to_gpu(v);   float* dg = to_gpu(grad);

    bifrost_adamw_step(dp, dm, dv, dg, n, step, lr, beta1, beta2, eps, weight_decay, 0);
    hipDeviceSynchronize();

    hipMemcpy(param.mutable_data(), dp, n * sizeof(float), hipMemcpyDeviceToHost);
    hipMemcpy(m.mutable_data(),     dm, n * sizeof(float), hipMemcpyDeviceToHost);
    hipMemcpy(v.mutable_data(),     dv, n * sizeof(float), hipMemcpyDeviceToHost);

    hipFree(dp); hipFree(dm); hipFree(dv); hipFree(dg);
}

PYBIND11_MODULE(bifrost_cuda, m) {
    m.doc() = "Bifrost — AMD gfx1201 (RX 9070 XT) GPU kernels for transformer training";

    m.def("matmul",       &py_matmul,       "C = alpha * A @ B + beta * C",
          py::arg("A"), py::arg("B"), py::arg("alpha") = 1.0f, py::arg("beta") = 0.0f);

    m.def("attention",    &py_attention,    "Fused causal multi-head attention",
          py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("causal") = true);

    m.def("rmsnorm",      &py_rmsnorm,      "RMSNorm(x, weight)",
          py::arg("x"), py::arg("weight"), py::arg("eps") = 1e-5f);

    m.def("swiglu",       &py_swiglu,       "SwiGLU(gate, up) = silu(gate) * up");

    m.def("softmax",      &py_softmax,      "Softmax along last dimension");

    m.def("cross_entropy",&py_cross_entropy,"Cross-entropy loss");

    m.def("adamw_step",   &py_adamw_step,   "Fused AdamW optimizer step (in-place)",
          py::arg("param"), py::arg("m"), py::arg("v"), py::arg("grad"),
          py::arg("step"), py::arg("lr") = 3e-4f, py::arg("beta1") = 0.9f,
          py::arg("beta2") = 0.95f, py::arg("eps") = 1e-8f,
          py::arg("weight_decay") = 0.1f);

    m.def("device_name", []() {
        char name[256];
        hipDeviceProp_t prop;
        hipGetDeviceProperties(&prop, 0);
        return std::string(prop.name);
    });
}
