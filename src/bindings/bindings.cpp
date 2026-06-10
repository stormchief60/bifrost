/*
 * Bifrost — PyBind11 Python bindings
 * Exposes HIP kernels to Python as numpy-compatible calls.
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <hip/hip_runtime.h>

namespace py = pybind11;

#define HC(x) do { (void)(x); } while(0)

extern "C" {
    void bifrost_matmul(const float*, const float*, float*, int, int, int, float, float, hipStream_t);
    void bifrost_attention(const float*, const float*, const float*, float*, int, int, int, int, bool, hipStream_t);
    void bifrost_rmsnorm(const float*, const float*, float*, int, int, float, hipStream_t);
    void bifrost_swiglu(const float*, const float*, float*, int, hipStream_t);
    void bifrost_softmax(const float*, float*, int, int, hipStream_t);
    void bifrost_cross_entropy(const float*, const int*, float*, int, int, hipStream_t);
    void bifrost_adamw_step(float*, float*, float*, const float*, int, int, float, float, float, float, float, hipStream_t);
}

static float* to_gpu(py::array_t<float> arr) {
    auto buf = arr.request();
    float* dev;
    HC(hipMalloc(&dev, buf.size * sizeof(float)));
    HC(hipMemcpy(dev, buf.ptr, buf.size * sizeof(float), hipMemcpyHostToDevice));
    return dev;
}

static int* to_gpu_int(py::array_t<int> arr) {
    auto buf = arr.request();
    int* dev;
    HC(hipMalloc(&dev, buf.size * sizeof(int)));
    HC(hipMemcpy(dev, buf.ptr, buf.size * sizeof(int), hipMemcpyHostToDevice));
    return dev;
}

static py::array_t<float> from_gpu(float* dev, std::vector<ssize_t> shape) {
    size_t n = 1;
    for (auto s : shape) n *= s;
    py::array_t<float> out(shape);
    HC(hipMemcpy(out.mutable_data(), dev, n * sizeof(float), hipMemcpyDeviceToHost));
    HC(hipFree(dev));
    return out;
}

py::array_t<float> py_matmul(py::array_t<float> A, py::array_t<float> B,
                              float alpha = 1.0f, float beta = 0.0f) {
    auto ab = A.request(), bb = B.request();
    int M = ab.shape[0], K = ab.shape[1], N = bb.shape[1];
    float* dA = to_gpu(A);
    float* dB = to_gpu(B);
    float* dC; HC(hipMalloc(&dC, M * N * sizeof(float)));
    bifrost_matmul(dA, dB, dC, M, N, K, alpha, beta, 0);
    HC(hipDeviceSynchronize());
    HC(hipFree(dA)); HC(hipFree(dB));
    return from_gpu(dC, {M, N});
}

py::array_t<float> py_attention(py::array_t<float> Q, py::array_t<float> K,
                                 py::array_t<float> V, bool causal = true) {
    auto qb = Q.request();
    int B = qb.shape[0], H = qb.shape[1], T = qb.shape[2], D = qb.shape[3];
    float* dQ = to_gpu(Q); float* dK = to_gpu(K); float* dV = to_gpu(V);
    float* dO; HC(hipMalloc(&dO, B * H * T * D * sizeof(float)));
    bifrost_attention(dQ, dK, dV, dO, B, H, T, D, causal, 0);
    HC(hipDeviceSynchronize());
    HC(hipFree(dQ)); HC(hipFree(dK)); HC(hipFree(dV));
    return from_gpu(dO, {B, H, T, D});
}

py::array_t<float> py_rmsnorm(py::array_t<float> x, py::array_t<float> w, float eps = 1e-5f) {
    auto xb = x.request();
    int N = 1;
    for (int i = 0; i < (int)xb.ndim - 1; ++i) N *= xb.shape[i];
    int D = xb.shape[xb.ndim - 1];
    float* dx = to_gpu(x); float* dw = to_gpu(w);
    float* dout; HC(hipMalloc(&dout, N * D * sizeof(float)));
    bifrost_rmsnorm(dx, dw, dout, N, D, eps, 0);
    HC(hipDeviceSynchronize());
    HC(hipFree(dx)); HC(hipFree(dw));
    return from_gpu(dout, std::vector<ssize_t>(xb.shape));
}

py::array_t<float> py_swiglu(py::array_t<float> gate, py::array_t<float> up) {
    auto gb = gate.request();
    int n = gb.size;
    float* dg = to_gpu(gate); float* du = to_gpu(up);
    float* dout; HC(hipMalloc(&dout, n * sizeof(float)));
    bifrost_swiglu(dg, du, dout, n, 0);
    HC(hipDeviceSynchronize());
    HC(hipFree(dg)); HC(hipFree(du));
    return from_gpu(dout, std::vector<ssize_t>(gb.shape));
}

py::array_t<float> py_softmax(py::array_t<float> x) {
    auto xb = x.request();
    int cols = xb.shape[xb.ndim - 1];
    int rows = xb.size / cols;
    float* dx = to_gpu(x);
    float* dout; HC(hipMalloc(&dout, rows * cols * sizeof(float)));
    bifrost_softmax(dx, dout, rows, cols, 0);
    HC(hipDeviceSynchronize());
    HC(hipFree(dx));
    return from_gpu(dout, std::vector<ssize_t>(xb.shape));
}

py::array_t<float> py_cross_entropy(py::array_t<float> logits, py::array_t<int> targets) {
    auto lb = logits.request();
    int N = lb.shape[0], vocab = lb.shape[1];
    float* dl = to_gpu(logits);
    int*   dt = to_gpu_int(targets);
    float* dloss; HC(hipMalloc(&dloss, N * sizeof(float)));
    bifrost_cross_entropy(dl, dt, dloss, N, vocab, 0);
    HC(hipDeviceSynchronize());
    HC(hipFree(dl)); HC(hipFree(dt));
    return from_gpu(dloss, {N});
}

void py_adamw_step(py::array_t<float> param, py::array_t<float> m,
                   py::array_t<float> v, py::array_t<float> grad, int step,
                   float lr, float beta1, float beta2, float eps, float wd) {
    int n = param.request().size;
    float* dp = to_gpu(param); float* dm = to_gpu(m);
    float* dv = to_gpu(v);     float* dg = to_gpu(grad);
    bifrost_adamw_step(dp, dm, dv, dg, n, step, lr, beta1, beta2, eps, wd, 0);
    HC(hipDeviceSynchronize());
    HC(hipMemcpy(param.mutable_data(), dp, n*sizeof(float), hipMemcpyDeviceToHost));
    HC(hipMemcpy(m.mutable_data(),     dm, n*sizeof(float), hipMemcpyDeviceToHost));
    HC(hipMemcpy(v.mutable_data(),     dv, n*sizeof(float), hipMemcpyDeviceToHost));
    HC(hipFree(dp)); HC(hipFree(dm)); HC(hipFree(dv)); HC(hipFree(dg));
}

PYBIND11_MODULE(bifrost_cuda, m) {
    m.doc() = "Bifrost — AMD gfx1201 (RX 9070 XT) GPU kernels";
    m.def("matmul",        &py_matmul,        py::arg("A"), py::arg("B"), py::arg("alpha")=1.0f, py::arg("beta")=0.0f);
    m.def("attention",     &py_attention,     py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("causal")=true);
    m.def("rmsnorm",       &py_rmsnorm,       py::arg("x"), py::arg("weight"), py::arg("eps")=1e-5f);
    m.def("swiglu",        &py_swiglu);
    m.def("softmax",       &py_softmax);
    m.def("cross_entropy", &py_cross_entropy);
    m.def("adamw_step",    &py_adamw_step,
          py::arg("param"), py::arg("m"), py::arg("v"), py::arg("grad"), py::arg("step"),
          py::arg("lr")=3e-4f, py::arg("beta1")=0.9f, py::arg("beta2")=0.95f,
          py::arg("eps")=1e-8f, py::arg("weight_decay")=0.1f);
    m.def("device_name", []() {
        hipDeviceProp_t p; HC(hipGetDeviceProperties(&p, 0)); return std::string(p.name);
    });
}
