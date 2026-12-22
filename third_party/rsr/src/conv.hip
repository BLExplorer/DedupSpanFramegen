#include "conv.h"

#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

#include "gpu.h"

// 隐式 GEMM 后端（conv_wmma.hip）
bool convSupportsWmma(int C, int K, int W);
void convWmma(const void* x, const void* wp, void* y, const void* bias, int epi, const void* mul, int C, int H, int W,
              int pitch, int wr, int K, int Kout, int R, int S, int pad, int rLo, int rHi, hipStream_t s);

namespace {

void chk(rocblas_status s, const char* what) {
    if (s != rocblas_status_success) {
        throw std::runtime_error(std::string("rocBLAS 失败于 ") + what + ": " + rocblas_status_to_string(s));
    }
}

// im2col: 把 [C,H,W] 邻域展开成 [Kdim][pCount] 行主序（像素连续）
//
// 性能上两个刻意的选择：
//  1) 坐标一律用 32 位。原先用 long 会触发 64 位除法（每元素 4 次、每次 ~30 周期），
//     在 17x17/16通道这种 Kdim=4624 的形状上，光坐标计算就和 GEMM 同量级。
//  2) grid 的 y/z 维直接编码 (s, c*R+r)，避免每线程再做 3 次整数除。
//     这样 i = z*S + y，只有一次「除法」用于把 p 拆成 (行, 列)。
__global__ void kIm2col(const __half* __restrict__ x, __half* __restrict__ col, int C, int H, int W, int R, int S,
                        int pad, int OH, int OW, long pStart, int pCount) {
    const int jl = blockIdx.x * blockDim.x + threadIdx.x;
    if (jl >= pCount) return;

    const int s = blockIdx.y;
    const int cr = blockIdx.z;
    const int c = cr / R;         // uniform，编译期无法消除但每块只算一次
    const int r = cr - c * R;
    const int i = cr * S + s;     // = (c*R + r)*S + s

    const int p = (int)pStart + jl;  // N=1 时 p < H*W，32 位足够
    const int row = p / OW;
    const int ow = p - row * OW;
    const int oh = row % OH;
    const int n = row / OH;

    const int ih = oh + r - pad;
    const int iw = ow + s - pad;

    __half v = __float2half(0.f);
    if ((unsigned)ih < (unsigned)H && (unsigned)iw < (unsigned)W) {
        v = x[((long)(n * C + c) * H + ih) * W + iw];
    }
    col[(long)i * pCount + jl] = v;
}

}  // namespace

struct ConvEngine::Impl {
    rocblas_handle h = nullptr;
    hipStream_t stream = nullptr;

    void* col = nullptr;
    size_t colCap = 0;
    size_t budget = 192ull << 20;

    std::map<std::tuple<int, int, int, int>, long> seen;  // (C,R,S,K) -> 次数

    ~Impl() {
        if (col) hipFree(col);
        if (h) rocblas_destroy_handle(h);
    }

    void ensureCol(size_t bytes) {
        if (bytes <= colCap) return;
        if (col) { HIP_OK(hipFree(col)); col = nullptr; }
        HIP_OK(hipMalloc(&col, bytes));
        colCap = bytes;
    }
};

ConvEngine::ConvEngine() : impl_(new Impl()) {
    chk(rocblas_create_handle(&impl_->h), "rocblas_create_handle");
}
ConvEngine::~ConvEngine() = default;

void ConvEngine::setStream(hipStream_t s) {
    impl_->stream = s;
    chk(rocblas_set_stream(impl_->h, s), "rocblas_set_stream");
}

void ConvEngine::setWorkspaceBudget(size_t bytes) { impl_->budget = bytes > (4u << 20) ? bytes : (4u << 20); }
size_t ConvEngine::workspaceBytes() const { return impl_->colCap; }
int ConvEngine::planCount() const { return (int)impl_->seen.size(); }

bool ConvEngine::supportsWmma(int C, int K, int W) { return convSupportsWmma(C, K, W); }

void ConvEngine::forwardT(const void* x, const void* wp, void* y, const void* bias, int epi, const void* mul, int C,
                          int H, int W, int pitch, int wr, int Kpad, int Kout, int R, int S, int pad, int rLo,
                          int rHi) {
    const int OH = H + 2 * pad - R + 1;
    const int OW = W + 2 * pad - S + 1;
    if (OH != H || OW != W) throw std::runtime_error("forwardT 要求输出尺寸与输入一致（pad 居中）");
    convWmma(x, wp, y, bias, epi, mul, C, H, W, pitch, wr, Kpad, Kout, R, S, pad, rLo, rHi, impl_->stream);
    HIP_OK(hipGetLastError());
}

void ConvEngine::forward(const void* x, const void* w, void* y, int N, int C, int H, int W, int K, int R, int S,
                         int pad) {
    Impl& im = *impl_;
    const int OH = H + 2 * pad - R + 1;
    const int OW = W + 2 * pad - S + 1;
    const long P = (long)N * OH * OW;   // 输出像素总数
    const int Kdim = C * R * S;         // 规约维
    if (P <= 0 || Kdim <= 0) return;

    const bool identity = (R == 1 && S == 1 && pad == 0);  // 1x1 无 padding，im2col 就是原图

    if (getenv("RSR_VERBOSE")) {
        auto key = std::make_tuple(C, R, S, K);
        long& n = im.seen[key];
        if (n++ == 0) {
            std::printf("[conv] C%-3d %dx%d K%-3d pad%d  P=%ld Kdim=%d%s\n", C, R, S, K, pad, P, Kdim,
                        identity ? "  (直通)" : "");
        }
    }

    // 分块：让 im2col 缓冲不超过 budget
    long chunkPix = P;
    if (!identity) {
        const size_t perPix = (size_t)Kdim * sizeof(uint16_t);
        const size_t maxPix = im.budget / perPix;
        chunkPix = (long)std::max<size_t>(1024, maxPix);
        if (chunkPix > P) chunkPix = P;
    }

    const rocblas_datatype ty = rocblas_datatype_f16_r;
    const rocblas_datatype cty = rocblas_datatype_f32_r;
    float alpha = 1.f, beta = 0.f;

    for (long off = 0; off < P; off += chunkPix) {
        const int m = (int)std::min<long>(chunkPix, P - off);
        const void* A = nullptr;
        int lda = 0;

        if (identity) {
            // 直接把 x 当 A：[C][P] 即列主序 P×C，lda=P
            A = reinterpret_cast<const uint16_t*>(x) + off;
            lda = (int)P;
        } else {
            const size_t need = (size_t)Kdim * (size_t)m * sizeof(uint16_t);
            im.ensureCol(need);
            dim3 block(256);
            dim3 grid((unsigned)((m + 255) / 256), (unsigned)S, (unsigned)(C * R));
            kIm2col<<<grid, block, 0, im.stream>>>(reinterpret_cast<const __half*>(x),
                                                   reinterpret_cast<__half*>(im.col), C, H, W, R, S, pad, OH, OW, off,
                                                   m);
            HIP_OK(hipGetLastError());
            A = im.col;
            lda = m;
        }

        chk(rocblas_gemm_ex(im.h, rocblas_operation_none, rocblas_operation_none, m, K, Kdim, &alpha, A, ty, lda, w, ty,
                            Kdim, &beta, reinterpret_cast<uint16_t*>(y) + off, ty, (int)P,
                            reinterpret_cast<uint16_t*>(y) + off, ty, (int)P, cty, rocblas_gemm_algo_standard, 0, 0),
            "rocblas_gemm_ex");
    }
}
