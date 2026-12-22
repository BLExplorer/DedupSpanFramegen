#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <memory>

// 卷积引擎（rocBLAS 后端）
//
// 为什么不用 MIOpen：AMD 官方文档的组件支持表里，AI Libraries（MIOpen / MIGraphX）
// 在 Windows 上是 "Not available"，HIP SDK 的 bin 目录里只有 amdhip64 / rocblas /
// hipblaslt 这些。所以这里走 im2col + GEMM 的通用路线，只依赖 rocBLAS。
//
// 布局利用：激活是 [C, HW] 通道优先、像素连续；权重是 [K, C, R, S] 连续。
//   A = 列主序 (P × Kdim)，lda = P        <- im2col 缓冲按 [Kdim][P] 行主序存放
//   B = 列主序 (Kdim × K)，ldb = Kdim     <- 权重内存布局天然就是这个
//   C = 列主序 (P × K)，ldc = P           <- 输出 [K, P] 通道优先，天然匹配
// 所以一次 gemm_ex 就能直接算出整层，连转置都不用做。
class ConvEngine {
public:
    ConvEngine();
    ~ConvEngine();

    ConvEngine(const ConvEngine&) = delete;
    ConvEngine& operator=(const ConvEngine&) = delete;

    void setStream(hipStream_t s);

    // x:[N,C,H,W] fp16, w:[K,C,R,S] fp16(无 bias), y:[N,K,H+2p-R+1,W+2p-S+1] fp16
    // 旧路径：im2col + rocBLAS GEMM。权重用原始的 [K][C][R][S] 布局。
    void forward(const void* x, const void* w, void* y, int N, int C, int H, int W, int K, int R, int S, int pad);

    // 新路径：WMMA 隐式 GEMM（不落盘 im2col）。
    // 权重需预先排成 wp[(rs*cBlocks+cb)*mBlocks+mb][16][16]，见 model.hip 里的 takeConv。
    // Kpad = 权重行数（补齐到 16 的倍数），Kout = 实际输出通道数（其余通道不落盘）
    // W = 计算宽度（128 的倍数），pitch = 存储行距（W + 2*kPadCols），wr = 真实列数（只写这些列）
    // [rLo, rHi) = tile 内属于画面真实内容的行；窗口读到这之外的行一律按零处理（= Conv2d 的 zero padding），
    //              默认 0 / H 表示整个 tile 都在画面内（分块时只有贴边的块才需要收窄）
    // epi: 0=原样 1=+bias 2=+bias 后 Mish 3=mul*sigmoid(+bias)
    void forwardT(const void* x, const void* wp, void* y, const void* bias, int epi, const void* mul, int C, int H,
                  int W, int pitch, int wr, int Kpad, int Kout, int R, int S, int pad, int rLo, int rHi);

    // 该形状能否走 WMMA 路径（C、K 需 16 对齐，W 需 64/128 对齐）
    static bool supportsWmma(int C, int K, int W);


    // im2col 临时缓冲的字节上限（超过则按像素切块分次 GEMM）
    void setWorkspaceBudget(size_t bytes);

    size_t workspaceBytes() const;
    int planCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
