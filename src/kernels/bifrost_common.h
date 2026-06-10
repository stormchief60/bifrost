#pragma once
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define BIFROST_CHECK(err)                                          \
    do {                                                            \
        hipError_t _e = (err);                                      \
        if (_e != hipSuccess) {                                     \
            fprintf(stderr, "[Bifrost] HIP error %s at %s:%d\n",   \
                    hipGetErrorString(_e), __FILE__, __LINE__);     \
            abort();                                                \
        }                                                           \
    } while (0)

// Safe allocation on gfx1201 — uses device-mapped host memory
// to avoid the hipBLASLt page-fault bug.
inline void* bifrost_alloc(size_t bytes) {
    void* ptr = nullptr;
    // hipMallocManaged works on gfx1201 without the fault
    BIFROST_CHECK(hipMallocManaged(&ptr, bytes));
    return ptr;
}

inline void bifrost_free(void* ptr) {
    hipFree(ptr);
}
