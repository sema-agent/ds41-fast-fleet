#include "ds41_rdp.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace ds41::cuda::rdp {
constexpr int dim = ds41::rdp::kDim;
constexpr int threads = 256, per = dim / threads;
static_assert(per == 20 && dim == threads * per);

__device__ __forceinline__ float canonical(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float canonical(float v) { return canonical(__float2bfloat16_rn(v)); }

__device__ __forceinline__ void mark(AuditArg au) {
    if (threadIdx.x != 0) return;
    uint32_t* r = au.rec + 4 * blockIdx.x;
    const uint32_t epoch = *au.epoch;
    if (r[0] != epoch) {
        r[1] = r[2] = r[3] = 0;
        r[0] = epoch;
    }
    r[1 + (au.bit >> 5)] |= 1u << (au.bit & 31);
}

template<int K, bool AUDIT, class T, class... Args>
__device__ __forceinline__ void project(T* __restrict__ x, const float* __restrict__ q, float a, Args... args) {
    static_assert(sizeof...(Args) == int(AUDIT));
    __shared__ float red[32];
    const int t = threadIdx.x;
    T* row = x + size_t(blockIdx.x) * dim + t;
    float xv[per], qv[K <= 2 ? K : 1][per], c[K];
#pragma unroll
    for (int m = 0; m < per; ++m) xv[m] = canonical(row[m*threads]);
    if constexpr (AUDIT) mark(args...);
#pragma unroll
    for (int j = 0; j < K; ++j) {
        float acc = 0.f;
#pragma unroll
        for (int m = 0; m < per; ++m) {
            const float u = __ldg(q + j*dim + t + m*threads);
            if constexpr (K <= 2) qv[j][m] = u;
            acc = __fmaf_rn(u, xv[m], acc);
        }
#pragma unroll
        for (int d = 16; d; d >>= 1)
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, d));
        if ((t & 31) == 0) red[(t >> 5)*4 + j] = acc;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < K; ++j) {
        c[j] = red[j];
#pragma unroll
        for (int w = 1; w < 8; ++w) c[j] = __fadd_rn(c[j], red[w*4+j]);
    }
#pragma unroll
    for (int m = 0; m < per; ++m) {
        float tt = 0.f;
#pragma unroll
        for (int j = 0; j < K; ++j) {
            float u;
            if constexpr (K <= 2) u = qv[j][m];
            else u = __ldg(q + j*dim + t + m*threads);
            tt = j == 0 ? __fmul_rn(u,c[0]) : __fmaf_rn(u,c[j],tt);
        }
        const auto y = __float2bfloat16_rn(__fmaf_rn(-a,tt,xv[m]));
        if constexpr (std::is_same_v<T, float>) row[m*threads] = __bfloat162float(y);
        else row[m*threads] = y;
    }
}

// An empty pack leaves the no-audit entry points with exactly three parameters.
template<int K, bool AUDIT, class... Args>
__global__ __launch_bounds__(256) void project_bf16_kernel(__nv_bfloat16* x, const float* q, float a, Args... args) {
    project<K,AUDIT>(x,q,a,args...);
}
template<int K, bool AUDIT, class... Args>
__global__ __launch_bounds__(256) void project_f32canon_kernel(float* x, const float* q, float a, Args... args) {
    project<K,AUDIT>(x,q,a,args...);
}

template<int K, class T, class... Args>
inline void launch(T* x, int rows, const DevHook& h, cudaStream_t s, Args... args) {
    constexpr bool audit = sizeof...(Args) != 0;
    if constexpr (std::is_same_v<T,float>)
        project_f32canon_kernel<K,audit><<<rows,threads,0,s>>>(x,h.q,h.a,args...);
    else
        project_bf16_kernel<K,audit><<<rows,threads,0,s>>>(x,h.q,h.a,args...);
}

template<class T, class... Args>
inline cudaError_t dispatch(T* x, int rows, const DevHook& h, cudaStream_t s, Args... args) {
    if (rows <= 0) return cudaSuccess;
    switch (h.k) {
        case 1: launch<1>(x,rows,h,s,args...); break;
        case 2: launch<2>(x,rows,h,s,args...); break;
        case 3: launch<3>(x,rows,h,s,args...); break;
        case 4: launch<4>(x,rows,h,s,args...); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t launch_project_bf16(__nv_bfloat16* x, int rows, const DevHook& h, cudaStream_t s,
                                 const AuditArg* au = nullptr) {
    return au ? dispatch(x,rows,h,s,*au) : dispatch(x,rows,h,s);
}
cudaError_t launch_project_f32canon(float* x, int rows, const DevHook& h, cudaStream_t s,
                                    const AuditArg* au = nullptr) {
    return au ? dispatch(x,rows,h,s,*au) : dispatch(x,rows,h,s);
}
} // namespace ds41::cuda::rdp
