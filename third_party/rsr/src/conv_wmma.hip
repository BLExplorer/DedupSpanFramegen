#include "conv.h"

#include <hip/hip_fp16.h>
#include <rocwmma/rocwmma.hpp>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "layout.h"

#define DEV __device__ __forceinline__

namespace {

// ---------------------------------------------------------------------------
// 隐式 GEMM 卷积（WMMA 矩阵核心，fp16 输入输出 / fp32 累加）
//
// 数学形式：  y[K][P] = W[K][Kdim] · col[Kdim][P]
// 其中 col 是 im2col 的逻辑矩阵，但**从不落盘**。
//
// ============================ 关键：B16 分块布局 ============================
// 旧版用普通 NCHW，B 片段沿通道方向 stride = H*W，一个 16x16 片段要发
// 8 条 2B 分散读；实测只有 41 TFLOPS（峰值 125），瓶颈就在这。
//
// 现在所有激活张量用「16 通道一组、组内 NHWC」的分块布局，行距 pitch 与像素宽解耦
// （见 layout.h）：
//     idx(c, h, w) = ((c >> 4) * (H * pitch) + h * pitch + w) * 16 + (c & 15)
// 每行左右各 kPadCols=8 个零列，于是任意「16 连续像素 × 16 连续通道」的子块在内存中
// 就是**连续 512 字节**：
//   · B 片段 = x 的 [p0..p0+16) × [c0..c0+16) → 连续，col_major，ldm = 16
//   · 16x16 half = 512B，一个 lane 正好 16B，一发向量读就够（原来 8 发分散读）
//
// 权重同样按 512B 小块预排：
//     wp[(rs * cBlocks + cb) * mBlocks + mb][16][16]
//   · A 片段 = 连续 512B，row_major，ldm = 16
//
// 每 k 步的访存指令从 1+4 发分散读(每发 8 条) 降到 1+4 发向量读，
// 指令数下降一个数量级，mma 发射密度才上得去。
//
// 边界处理（全部是真零填充，与训练时逐比特一致）：
//  - 行方向：srcRow 越界时整块 uniform 跳过 —— 零贡献等价于零填充。
//  - 列方向：靠每行的 kPadCols 个零列。输出列 w 的窗口是 [w-pad, w+pad]，
//    最远读到 w=kPadCols+Wr-1 时的 kPadCols+Wr-1+8，仍落在零列/余量列里
//    （pitch = kPadCols*2 + Wc >= Wr + 16）。旧实现是线性索引，越界读会落到
//    相邻行上，污染宽度实测正好等于 pad —— 那个问题现在从根上没有了。
//  - 只写真实列 [0, wr)：计算宽度 Wc 是 128 的倍数，可能比 wr 大，
//    多出来的列永远不写，保持分配时的零值（否则下一个卷积会读到垃圾）。

// 写入端融合（省掉整趟显存往返）：
//   epi 0 = 原样输出
//   epi 1 = +bias
//   epi 2 = +bias 后 Mish        （channel_mixer 第一层）
//   epi 3 = mul * sigmoid(+bias) （Element-wise Attention）
//
// 累加器落盘走转置共享内存 sc[NP][16*WM]：
// 读取线程按 (n, m) 顺序线性扫，LDS 无 bank 冲突，全局写又是连续 32B。
// ---------------------------------------------------------------------------

// mish(x) = x * tanh(softplus(x))。
// 代入 s = sigmoid(x) 后 tanh(softplus(x)) = (2s - s^2) / (2 - 2s + s^2)，
// 只剩一次 exp + 一次除法；原来的 expf+log1pf+tanhf 三个超越函数在 128 通道层上是主要瓶颈。
DEV float mishF(float v) {
    const float s = 1.f / (1.f + __expf(-v));
    const float s2 = s * s;
    return v * (2.f * s - s2) / (2.f - 2.f * s + s2);
}

template <int WM, int WN, int NPW, int WPB = 1>
__global__ void __launch_bounds__(32 * WM * WN) kConvWmma(const __half* __restrict__ x,
                                                          const __half* __restrict__ wp,
                                                          __half* __restrict__ y, const __half* __restrict__ bias,
                                                          int epi, const __half* __restrict__ mul, int C, int H,
                                                          int W, int pitch, int wr, int K, int Kout, int R, int S,
                                                          int pad, int rLo, int rHi) {
    namespace rw = rocwmma;
    constexpr int NPW_PX = 16 * NPW;      // 每个 warp 覆盖的像素数
    constexpr int NP = NPW_PX * WN;       // 每块覆盖的像素数
    constexpr int M = 16 * WM * WPB;      // 每块覆盖的输出通道数

    const int cStr = H * pitch;  // 每个 16 通道块跨越的像素数（存储行距，不是画面宽）
    const int cBlocks = C >> 4;
    const int mBlocks = K >> 4;
    const int gpr = W / NP;  // 每行的块数（W 是计算宽度，调用方保证整除）
    if (gpr <= 0) return;

    const int row = blockIdx.x / gpr;
    const int ow0 = (blockIdx.x - row * gpr) * NP;
    const int K0 = blockIdx.y * M;

    const int wid = threadIdx.x >> 5;
    const int wm = wid / WN;       // 负责的输出通道块
    const int wn = wid - wm * WN;  // 负责的像素段

    // acc[t][w] = 16 像素 × 16 输出通道：A 取 x 的像素块，B 取权重的转置块。
    // 一个 warp 同时算 WPB 个输出通道块，B 片段的加载开销被 NPW 个像素块摊薄：
    // 每 FLOP 要读的字节数从 (NPW+1)/(NPW×16) 降到 (NPW+WPB)/(NPW×WPB×16)，
    // NPW=2 时 0.094 → 0.0625 B/FLOP，直接缓解 L1 带宽（lk / cm0 就卡在这）。
    rw::fragment<rw::accumulator, 16, 16, 16, float> acc[NPW][WPB];
#pragma unroll
    for (int t = 0; t < NPW; ++t)
#pragma unroll
        for (int w = 0; w < WPB; ++w) rw::fill_fragment(acc[t][w], 0.0f);

    const int mb = (K0 >> 4) + wm * WPB;
    const int pxBase = ow0 + wn * NPW_PX;
    const size_t bStrideBlk = (size_t)mBlocks * 256;  // 一个 k 通道块跨越的权重块数

    for (int r = 0; r < R; ++r) {
        const int srcRow = row + r - pad;
        // 画面外的行整块跳过（= 零贡献 = zero padding）。注意不是 srcRow<0/H 那套「越出 tile」判断：
        // tile 上下那几行虽然物理上存在，但它们在画面外，必须当成零，否则相邻层读到的是回路算出来的值。
        if (srcRow < rLo || srcRow >= rHi) continue;
        const int rowOff = srcRow * pitch;

        for (int s = 0; s < S; ++s) {
            // kPadCols 是行内左侧零列数：越界读落在零列上（真零填充），不会串到相邻行。
            const int pbase = rowOff + kPadCols + pxBase + s - pad;

            const size_t rs = (size_t)(r * S + s);
            const __half* bPtr = wp + (rs * cBlocks * mBlocks + mb) * 256;
            const __half* aBase = x + (long)pbase * 16;

            for (int cb = 0; cb < cBlocks; ++cb) {
                rw::fragment<rw::matrix_b, 16, 16, 16, __half, rw::row_major> fb[WPB];
                const __half* bp = bPtr + (size_t)cb * bStrideBlk;
#pragma unroll
                for (int w = 0; w < WPB; ++w) rw::load_matrix_sync(fb[w], bp + (size_t)w * 256, 16);

                const __half* ap = aBase + (long)cb * cStr * 16;
                rw::fragment<rw::matrix_a, 16, 16, 16, __half, rw::row_major> fa[NPW];
#pragma unroll
                for (int t = 0; t < NPW; ++t) rw::load_matrix_sync(fa[t], ap + 256 * t, 16);
#pragma unroll
                for (int w = 0; w < WPB; ++w)
#pragma unroll
                    for (int t = 0; t < NPW; ++t) rw::mma_sync(acc[t][w], fa[t], fb[w], acc[t][w]);
            }
        }
    }

    // 累加器（fp32）→ 共享内存 sc[像素][通道]（acc 天然就是这个方向）→ 转 half 落盘
    __shared__ float sc[NP][M];
#pragma unroll
    for (int t = 0; t < NPW; ++t)
#pragma unroll
        for (int w = 0; w < WPB; ++w)
            rw::store_matrix_sync(&sc[wn * NPW_PX + 16 * t][(wm * WPB + w) * 16], acc[t][w], M,
                                  rw::mem_row_major);
    __syncthreads();

    // 读取顺序 (n, m)：LDS 线性扫无冲突；全局写 y 时同 16 通道块连续。
    // 每线程一次处理 8 个连续通道（同一像素、同一 16 通道块内），读写都用 16 字节向量。
    // 只写真实列（ow0 + n < wr）：计算宽度 Wc 可能比画面宽大，多出来的列保持分配时的零，
    // 后面被别的层读到时才是干净的零填充。
    const int rows = (Kout - K0 < M) ? (Kout - K0) : M;
    const int pIdx = row * pitch + kPadCols + ow0;
    const float* scf = reinterpret_cast<const float*>(sc);
    const int nthreads = 32 * WM * WN;
    const int total = NP * M;
    for (int base = threadIdx.x * 8; base < total; base += nthreads * 8) {
        const int n = base / M;
        if (ow0 + n >= wr) continue;
        const int m = base - n * M;
        const int ch = K0 + m;
        float v[8];
        if (m + 8 <= rows) {
            const float4 a0 = *reinterpret_cast<const float4*>(scf + base);
            const float4 a1 = *reinterpret_cast<const float4*>(scf + base + 4);
            v[0] = a0.x; v[1] = a0.y; v[2] = a0.z; v[3] = a0.w;
            v[4] = a1.x; v[5] = a1.y; v[6] = a1.z; v[7] = a1.w;
            const long ob = (size_t)(ch >> 4) * cStr * 16 + (size_t)(pIdx + n) * 16 + (ch & 15);
            if (epi) {
                const uint4 bu = *reinterpret_cast<const uint4*>(bias + ch);
                const __half2* bq = reinterpret_cast<const __half2*>(&bu);
                uint4 mu;
                if (epi == 3) mu = *reinterpret_cast<const uint4*>(mul + ob);
                const __half2* mq = reinterpret_cast<const __half2*>(&mu);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 bf = __half22float2(bq[j]);
                    v[2 * j] += bf.x;
                    v[2 * j + 1] += bf.y;
                }
                if (epi == 2) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = mishF(v[j]);
                } else if (epi == 3) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 mf = __half22float2(mq[j]);
                        v[2 * j] = mf.x / (1.f + __expf(-v[2 * j]));
                        v[2 * j + 1] = mf.y / (1.f + __expf(-v[2 * j + 1]));
                    }
                }
            }
            uint4 out;
            __half2* oq = reinterpret_cast<__half2*>(&out);
            oq[0] = __floats2half2_rn(v[0], v[1]);
            oq[1] = __floats2half2_rn(v[2], v[3]);
            oq[2] = __floats2half2_rn(v[4], v[5]);
            oq[3] = __floats2half2_rn(v[6], v[7]);
            *reinterpret_cast<uint4*>(y + ob) = out;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (m + j >= rows) break;
                const int c = ch + j;
                float x = scf[base + j];
                if (epi) {
                    x += __half2float(bias[c]);
                    if (epi == 2) {
                        x = mishF(x);
                    } else if (epi == 3) {
                        x = __half2float(mul[(size_t)(c >> 4) * cStr * 16 + (size_t)(pIdx + n) * 16 + (c & 15)]) /
                            (1.f + __expf(-x));
                    }
                }
                y[(size_t)(c >> 4) * cStr * 16 + (size_t)(pIdx + n) * 16 + (c & 15)] = __float2half_rn(x);
            }
        }
    }
}

bool fitsW(int W, int NP) { return W % NP == 0; }

// 启动配置覆盖：RSR_CFG="WM,WN,NPW"，仅用于调参扫描，正式路径仍走下面的默认表。
struct LaunchCfg {
    int wm, wn, npw;
};
LaunchCfg envCfg() {
    static LaunchCfg c = [] {
        LaunchCfg r{-1, 0, 0};
        const char* e = getenv("RSR_CFG");
        if (e) std::sscanf(e, "%d,%d,%d", &r.wm, &r.wn, &r.npw);
        if (r.wm < 1 || r.wn < 1 || r.npw < 1) r = LaunchCfg{-1, 0, 0};
        return r;
    }();
    return c;
}

template <int WM, int WN, int NPW, int WPB = 1>
void launch(const __half* x, const __half* wp, __half* y, const __half* bias, int epi, const __half* mul, int C,
            int H, int W, int pitch, int wr, int K, int Kout, int R, int S, int pad, int rLo, int rHi,
            hipStream_t st) {
    dim3 grid((unsigned)(H * (W / (16 * NPW * WN))), (unsigned)(K / (16 * WM * WPB)));
    kConvWmma<WM, WN, NPW, WPB><<<grid, 32 * WM * WN, 0, st>>>(x, wp, y, bias, epi, mul, C, H, W, pitch, wr, K, Kout,
                                                               R, S, pad, rLo, rHi);
}

}  // namespace

bool convSupportsWmma(int C, int K, int W) {
    if (C % 16 != 0 || K % 16 != 0) return false;
    return fitsW(W, 128) || fitsW(W, 64);
}

void convWmma(const void* x, const void* wp, void* y, const void* bias, int epi, const void* mul, int C, int H, int W,
              int pitch, int wr, int K, int Kout, int R, int S, int pad, int rLo, int rHi, hipStream_t s) {
    if (!convSupportsWmma(C, K, W)) throw std::runtime_error("内核对形状不支持：convWmma");
    const __half* xp = reinterpret_cast<const __half*>(x);
    const __half* wq = reinterpret_cast<const __half*>(wp);
    __half* yp = reinterpret_cast<__half*>(y);
    const __half* bp = reinterpret_cast<const __half*>(bias);
    const __half* mp = reinterpret_cast<const __half*>(mul);

    // 每个 warp 尽量多拿几个 16 像素片段：mma 是长延迟指令，多累加器能重叠，
    // 同时 A 片段只加载一次被多份 B 复用。
    // 启动配置的取舍（在 256x256 tile 上实测）：
    //   M=64 / NP=128 一组（<4,4,2>）比例最优，比 M=32/NP=256 快约 12%：
    //   同样 512 线程下每块算 64 个输出通道、128 个像素，权重读入量减半、x 复用更好。
    //   17x17 大核层（K=16）反过来更吃 NP，用 <1,4,2> 比 <1,4,4> 快约 7%。
    const LaunchCfg ec = envCfg();
    if (ec.wm > 0) {
        const int NP = 16 * ec.npw * ec.wn;
        const int MM = 16 * ec.wm;
        if (W % NP == 0 && K % MM == 0 && 32 * ec.wm * ec.wn <= 1024) {
#define RSR_TRY_CFG(_WM, _WN, _NPW)                                                  \
    if (ec.wm == _WM && ec.wn == _WN && ec.npw == _NPW)                              \
        return launch<_WM, _WN, _NPW>(xp, wq, yp, bp, epi, mp, C, H, W, pitch, wr, K, Kout, R, S, pad, rLo, rHi, s);
            // WPB=2：一个 warp 管两个输出通道块
            if (ec.wm == 1 && ec.wn == 4 && ec.npw == 2 && K % 128 == 0 && W % 128 == 0)
                return launch<1, 4, 2, 2>(xp, wq, yp, bp, epi, mp, C, H, W, pitch, wr, K, Kout, R, S, pad, rLo, rHi, s);
            if (ec.wm == 2 && ec.wn == 4 && ec.npw == 2 && K % 128 == 0 && W % 128 == 0)
                return launch<2, 4, 2, 2>(xp, wq, yp, bp, epi, mp, C, H, W, pitch, wr, K, Kout, R, S, pad, rLo, rHi, s);
            RSR_TRY_CFG(1, 2, 2)
            RSR_TRY_CFG(1, 4, 2)
            RSR_TRY_CFG(1, 4, 4)
            RSR_TRY_CFG(1, 8, 2)
            RSR_TRY_CFG(1, 16, 1)
            RSR_TRY_CFG(2, 4, 2)
            RSR_TRY_CFG(2, 4, 4)
            RSR_TRY_CFG(2, 8, 2)
            RSR_TRY_CFG(4, 2, 4)
            RSR_TRY_CFG(4, 4, 1)
            RSR_TRY_CFG(4, 4, 2)
            RSR_TRY_CFG(8, 2, 2)
            RSR_TRY_CFG(4, 8, 1)
#undef RSR_TRY_CFG
            throw std::runtime_error("RSR_CFG 组合未实例化");
        }
    }
    // 默认：一个 warp 管两个输出通道块（M=32/warp），每 FLOP 的访存量降三分之一。
    if (K % 64 == 0 && fitsW(W, 128)) return launch<2, 4, 2, 2>(xp, wq, yp, bp, epi, mp, C, H, W, pitch, wr, K, Kout, R, S, pad, rLo, rHi, s);
    if (K % 32 == 0 && fitsW(W, 128)) return launch<2, 4, 2>(xp, wq, yp, bp, epi, mp, C, H, W, pitch, wr, K, Kout, R, S, pad, rLo, rHi, s);
    if (fitsW(W, 128)) return launch<1, 4, 2>(xp, wq, yp, bp, epi, mp, C, H, W, pitch, wr, K, Kout, R, S, pad, rLo, rHi, s);
    if (fitsW(W, 64)) return launch<1, 2, 2>(xp, wq, yp, bp, epi, mp, C, H, W, pitch, wr, K, Kout, R, S, pad, rLo, rHi, s);
    throw std::runtime_error("内核对形状不支持：convWmma");
}
