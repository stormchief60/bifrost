/*
 * Bifrost — PyBind11 bindings
 *
 * Two APIs:
 *   1. numpy API  — takes numpy arrays, copies to/from GPU (convenience)
 *   2. pointer API — takes raw int64 GPU pointers, zero-copy (fast path)
 *
 * PyTorch tensors expose .data_ptr() which we pass directly to our kernels.
 * This keeps everything on GPU with no CPU round-trips during training.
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
    void bifrost_rmsnorm_backward(const float*, const float*, const float*, float*, float*, int, int, float, hipStream_t);
    void bifrost_swiglu(const float*, const float*, float*, int, hipStream_t);
    void bifrost_silu_backward(const float*, const float*, float*, int, hipStream_t);
    void bifrost_softmax(const float*, float*, int, int, hipStream_t);
    void bifrost_cross_entropy(const float*, const int*, float*, int, int, hipStream_t);
    void bifrost_adamw_step(float*, float*, float*, const float*, int, int, float, float, float, float, float, hipStream_t);
    void bifrost_add(const float*, const float*, float*, int, hipStream_t);
    void bifrost_add_inplace(float*, const float*, int, hipStream_t);
    void bifrost_zero(float*, int, hipStream_t);
    void bifrost_embedding_forward(const float*, const int*, float*, int, int, hipStream_t);
    void bifrost_embedding_backward(const float*, const int*, float*, int, int, hipStream_t);
    void bifrost_cross_entropy_backward(const float*, const int*, float*, int, int, float, hipStream_t);
    void bifrost_rope(const float*, float*, const float*, const float*, int, int, int, int, float, hipStream_t);
}

static float* to_gpu(py::array_t<float> arr) {
    auto buf = arr.request(); float* dev;
    HC(hipMalloc(&dev, buf.size * sizeof(float)));
    HC(hipMemcpy(dev, buf.ptr, buf.size * sizeof(float), hipMemcpyHostToDevice));
    return dev;
}
static int* to_gpu_int(py::array_t<int> arr) {
    auto buf = arr.request(); int* dev;
    HC(hipMalloc(&dev, buf.size * sizeof(int)));
    HC(hipMemcpy(dev, buf.ptr, buf.size * sizeof(int), hipMemcpyHostToDevice));
    return dev;
}
static py::array_t<float> from_gpu(float* dev, std::vector<ssize_t> shape) {
    size_t n = 1; for (auto s : shape) n *= s;
    py::array_t<float> out(shape);
    HC(hipMemcpy(out.mutable_data(), dev, n * sizeof(float), hipMemcpyDeviceToHost));
    HC(hipFree(dev)); return out;
}

// ── Numpy API ─────────────────────────────────────────────────────────────────
py::array_t<float> py_matmul(py::array_t<float> A, py::array_t<float> B, float alpha=1.f, float beta=0.f) {
    auto ab=A.request(), bb=B.request();
    int M=ab.shape[0], K=ab.shape[1], N=bb.shape[1];
    float* dA=to_gpu(A); float* dB=to_gpu(B); float* dC; HC(hipMalloc(&dC,M*N*sizeof(float)));
    bifrost_matmul(dA,dB,dC,M,N,K,alpha,beta,0);
    HC(hipDeviceSynchronize()); HC(hipFree(dA)); HC(hipFree(dB));
    return from_gpu(dC, {M,N});
}
py::array_t<float> py_softmax(py::array_t<float> x) {
    auto xb=x.request(); int cols=xb.shape[xb.ndim-1], rows=xb.size/cols;
    float* dx=to_gpu(x); float* dout; HC(hipMalloc(&dout,rows*cols*sizeof(float)));
    bifrost_softmax(dx,dout,rows,cols,0); HC(hipDeviceSynchronize()); HC(hipFree(dx));
    return from_gpu(dout, std::vector<ssize_t>(xb.shape));
}
py::array_t<float> py_rmsnorm(py::array_t<float> x, py::array_t<float> w, float eps=1e-5f) {
    auto xb=x.request(); int N=1; for(int i=0;i<(int)xb.ndim-1;++i) N*=xb.shape[i];
    int D=xb.shape[xb.ndim-1];
    float* dx=to_gpu(x); float* dw=to_gpu(w); float* dout; HC(hipMalloc(&dout,N*D*sizeof(float)));
    bifrost_rmsnorm(dx,dw,dout,N,D,eps,0); HC(hipDeviceSynchronize()); HC(hipFree(dx)); HC(hipFree(dw));
    return from_gpu(dout, std::vector<ssize_t>(xb.shape));
}
py::array_t<float> py_cross_entropy(py::array_t<float> logits, py::array_t<int> targets) {
    auto lb=logits.request(); int N=lb.shape[0], vocab=lb.shape[1];
    float* dl=to_gpu(logits); int* dt=to_gpu_int(targets); float* dloss; HC(hipMalloc(&dloss,N*sizeof(float)));
    bifrost_cross_entropy(dl,dt,dloss,N,vocab,0); HC(hipDeviceSynchronize()); HC(hipFree(dl)); HC(hipFree(dt));
    return from_gpu(dloss, {N});
}

// ── Pointer API — zero-copy, PyTorch .data_ptr() passed directly ──────────────
void ptr_matmul(int64_t A, int64_t B, int64_t C, int M, int N, int K, float alpha=1.f, float beta=0.f) {
    bifrost_matmul((float*)A,(float*)B,(float*)C,M,N,K,alpha,beta,0); HC(hipGetLastError());
}
void ptr_attention(int64_t Q, int64_t K, int64_t V, int64_t out, int B, int H, int T, int D, bool causal=true) {
    bifrost_attention((float*)Q,(float*)K,(float*)V,(float*)out,B,H,T,D,causal,0); HC(hipGetLastError());
}
void ptr_rmsnorm(int64_t x, int64_t w, int64_t out, int N, int D, float eps=1e-5f) {
    bifrost_rmsnorm((float*)x,(float*)w,(float*)out,N,D,eps,0); HC(hipGetLastError());
}
void ptr_rmsnorm_backward(int64_t x, int64_t w, int64_t g_out, int64_t g_x, int64_t g_w, int N, int D, float eps=1e-5f) {
    bifrost_rmsnorm_backward((float*)x,(float*)w,(float*)g_out,(float*)g_x,(float*)g_w,N,D,eps,0); HC(hipGetLastError());
}
void ptr_swiglu(int64_t gate, int64_t up, int64_t out, int n) {
    bifrost_swiglu((float*)gate,(float*)up,(float*)out,n,0); HC(hipGetLastError());
}
void ptr_silu_backward(int64_t gate, int64_t g_out, int64_t g_gate, int n) {
    bifrost_silu_backward((float*)gate,(float*)g_out,(float*)g_gate,n,0); HC(hipGetLastError());
}
void ptr_softmax(int64_t x, int64_t out, int rows, int cols) {
    bifrost_softmax((float*)x,(float*)out,rows,cols,0); HC(hipGetLastError());
}
void ptr_cross_entropy(int64_t logits, int64_t targets, int64_t loss, int N, int vocab) {
    bifrost_cross_entropy((float*)logits,(int*)targets,(float*)loss,N,vocab,0); HC(hipGetLastError());
}
void ptr_cross_entropy_backward(int64_t logits, int64_t targets, int64_t grad, int N, int vocab, float scale) {
    bifrost_cross_entropy_backward((float*)logits,(int*)targets,(float*)grad,N,vocab,scale,0); HC(hipGetLastError());
}
void ptr_adamw(int64_t param, int64_t m, int64_t v, int64_t grad, int n, int step,
               float lr, float b1, float b2, float eps, float wd) {
    bifrost_adamw_step((float*)param,(float*)m,(float*)v,(float*)grad,n,step,lr,b1,b2,eps,wd,0); HC(hipGetLastError());
}
void ptr_add(int64_t a, int64_t b, int64_t out, int n) {
    bifrost_add((float*)a,(float*)b,(float*)out,n,0); HC(hipGetLastError());
}
void ptr_add_inplace(int64_t a, int64_t b, int n) {
    bifrost_add_inplace((float*)a,(float*)b,n,0); HC(hipGetLastError());
}
void ptr_zero(int64_t x, int n) {
    bifrost_zero((float*)x,n,0); HC(hipGetLastError());
}
void ptr_embedding_forward(int64_t weight, int64_t indices, int64_t out, int N, int dim) {
    bifrost_embedding_forward((float*)weight,(int*)indices,(float*)out,N,dim,0); HC(hipGetLastError());
}
void ptr_embedding_backward(int64_t g_out, int64_t indices, int64_t g_w, int N, int dim) {
    bifrost_embedding_backward((float*)g_out,(int*)indices,(float*)g_w,N,dim,0); HC(hipGetLastError());
}
void ptr_rope(int64_t x, int64_t out, int64_t cos_t, int64_t sin_t,
              int BH, int T, int D, int start_pos, float sin_sign=1.0f) {
    bifrost_rope((float*)x,(float*)out,(float*)cos_t,(float*)sin_t,BH,T,D,start_pos,sin_sign,0);
    HC(hipGetLastError());
}
int64_t gpu_malloc(int64_t bytes) { void* p; HC(hipMalloc(&p,bytes)); return (int64_t)p; }
void    gpu_free(int64_t p)       { HC(hipFree((void*)p)); }
void    gpu_sync()                { HC(hipDeviceSynchronize()); }

PYBIND11_MODULE(bifrost_cuda, m) {
    m.doc() = "Bifrost — AMD gfx1201 GPU kernels (numpy + zero-copy pointer API)";

    // Numpy API
    m.def("matmul",        &py_matmul, py::arg("A"), py::arg("B"), py::arg("alpha")=1.f, py::arg("beta")=0.f);
    m.def("softmax",       &py_softmax);
    m.def("rmsnorm",       &py_rmsnorm, py::arg("x"), py::arg("weight"), py::arg("eps")=1e-5f);
    m.def("cross_entropy", &py_cross_entropy);
    m.def("device_name",   []() { hipDeviceProp_t p; HC(hipGetDeviceProperties(&p,0)); return std::string(p.name); });

    // Pointer API
    m.def("ptr_matmul",     &ptr_matmul,     py::arg("A"), py::arg("B"), py::arg("C"), py::arg("M"), py::arg("N"), py::arg("K"), py::arg("alpha")=1.f, py::arg("beta")=0.f);
    m.def("ptr_attention",  &ptr_attention,  py::arg("Q"), py::arg("K"), py::arg("V"), py::arg("out"), py::arg("B"), py::arg("H"), py::arg("T"), py::arg("D"), py::arg("causal")=true);
    m.def("ptr_rmsnorm",    &ptr_rmsnorm,    py::arg("x"), py::arg("w"), py::arg("out"), py::arg("N"), py::arg("D"), py::arg("eps")=1e-5f);
    m.def("ptr_rmsnorm_backward", &ptr_rmsnorm_backward);
    m.def("ptr_swiglu",     &ptr_swiglu);
    m.def("ptr_silu_backward", &ptr_silu_backward);
    m.def("ptr_softmax",    &ptr_softmax);
    m.def("ptr_cross_entropy", &ptr_cross_entropy);
    m.def("ptr_cross_entropy_backward", &ptr_cross_entropy_backward);
    m.def("ptr_adamw",      &ptr_adamw);
    m.def("ptr_add",        &ptr_add);
    m.def("ptr_add_inplace",&ptr_add_inplace);
    m.def("ptr_zero",       &ptr_zero);
    m.def("ptr_embedding_forward",  &ptr_embedding_forward);
    m.def("ptr_embedding_backward", &ptr_embedding_backward);
    m.def("ptr_rope",        &ptr_rope, py::arg("x"), py::arg("out"), py::arg("cos"), py::arg("sin"),
          py::arg("BH"), py::arg("T"), py::arg("D"), py::arg("start_pos"), py::arg("sin_sign")=1.0f);
    m.def("gpu_malloc",     &gpu_malloc);
    m.def("gpu_free",       &gpu_free);
    m.def("gpu_sync",       &gpu_sync);
}
