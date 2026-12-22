// 所有自定义 HIP kernel 的宿主侧入口。张量一律 NCHW、fp16、行主序。
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

// YUV <-> RGB 系数（10bit 内部精度）
struct ColorCoeff {
    float yMin;    // Y 黑电平（10bit tv: 64, full: 0）
    float yScale;  // 1/(yMax-yMin)
    float cMid;    // 色度零点（10bit: 512）
    float cScale;  // 1/(cMax-cMin)
    float kr;      // 色度矩阵
    float kb;
};

void kConvEpilogue(uint16_t* y, const uint16_t* bias, int C, long HW, bool mish, hipStream_t s);

// B16 分块布局 + 行内零列（见 layout.h）：
//   idx(c, h, w) = ((c >> 4) * (th * pitch) + h * pitch + w) * 16 + (c & 15)
// dst 为 B16，src 为 NCHW（out-of-place）
void kConvEpilogueB16(uint16_t* dst, const uint16_t* src, const uint16_t* bias, int C, long HW, bool mish,
                      hipStream_t s);
// RGB 三平面（fp16 planar，th x wr）-> B16 的 16 通道块，通道 3..15 补零；只写真实列
void kRgb3ToB16(uint16_t* dst, const uint16_t* src, int th, int wr, int pitch, hipStream_t s);
void kToB16(uint16_t* dst, const uint16_t* src, int C, long HW, hipStream_t s);
void kFromB16(uint16_t* dst, const uint16_t* src, int C, long HW, hipStream_t s);

// a *= sigmoid(b)，逐元素
void kSigmoidMul(uint16_t* a, const uint16_t* b, long total, hipStream_t s);
// dst = mul * sigmoid(dst)，可原地调用
void kSigmoidMulInto(uint16_t* dst, const uint16_t* mul, long total, hipStream_t s);

// GroupNorm：两段式归约再归一化并加残差
// 只统计真实列（stats 不含行内零列），gpc = 每组通道数
// 局部 sum/sumsq：只统计 [h0, h1) 行 × 真实列（[0, wr)），跳过 tile 上下填充行与行内零列
void kGnPartial(const uint16_t* x, float2* partial, int groups, int chunks, int gpc, int th, int wr, int pitch,
                int h0, int h1, hipStream_t s);
// partial 会被读走后清零（省掉下一轮的一次 memset launch）；realElems = 组内真实元素数
void kGnFinalize(float2* partial, float2* meanRstd, int groups, int chunks, long realElems, float eps,
                 hipStream_t s);
void kGnApplyResidual(uint16_t* y, const uint16_t* x, const uint16_t* gamma, const uint16_t* beta,
                      const float2* meanRstd, int C, int th, int wr, int pitch, int groups, const uint16_t* res,
                      hipStream_t s);

// PixelShuffle(S) + 最近邻上采样残差（low 为 pitch 布局，lr 为 NCHW）
void kPixelShuffleResidual(uint16_t* out, const uint16_t* low, const uint16_t* lr, int H, int W, int S, int pitch,
                           hipStream_t s);

// 从整帧 RGB 里裁一块 tile，越界补零（= Conv2d 的 zero padding 语义）
void kCopyTile(uint16_t* dst, const uint16_t* src, int sw, int sh, int x0, int y0, int tw, int th, hipStream_t s);

// 定向 blit（帧内写回 core 区域）
void kBlit(uint16_t* dst, const uint16_t* src, int dw, int dh, int sw, int sh, int dx0, int dy0, int w, int h,
           int sx0, int sy0, hipStream_t s);

// 逐帧裸数据的像素格式（--pipe 模式）。除了 rgb48 都是 4 通道，alpha 一律直通。
enum FrameFmt {
    FMT_RGBA8 = 0,    // 4 B/px，display-referred 8bit（=sRGB 编码值），即常见 RGBA worker 的格式
    FMT_RGBA16 = 1,   // 8 B/px，16bit 整型 /65535
    FMT_RGBA16F = 2,  // 8 B/px，half 浮点，已是 [0,1]
    FMT_RGBA32F = 3,  // 16 B/px，float 浮点
    FMT_RGB48 = 4,    // 6 B/px，16bit 整型，无 alpha
    FMT_COUNT = 5
};

// 每像素字节数（未知格式返回 0）
int frameFmtBytes(int fmt);

// 裸帧 -> RGB fp16 planar（[3, H, W]，与 kYuv2Rgb 的输出同布局）
void kRawToPlanar3(uint16_t* rgb, const void* src, int W, int H, int fmt, hipStream_t s);

// RGB fp16 planar（[3, outH, outW]）-> 裸帧。alpha 直接从 srcFull（原始输入帧）最近邻取样，
// 不过 fp16 中转（16 位 alpha 进 half 只剩约 11 位有效位，会掉精度）。
// srcFull 仅在格式带 alpha 且 S>1 时需要；S=1 时 alpha 位置一一对应，可传 nullptr。
void kPlanarToRaw(void* dst, const uint16_t* rgb, const void* srcFull, int W, int H, int S, int fmt, hipStream_t s);

// 10bit planar YUV(420/444) -> RGB fp16 [0,1]
void kYuv2Rgb(uint16_t* rgb, const uint16_t* yp, const uint16_t* up, const uint16_t* vp, int W, int H,
              int chromaShift, const ColorCoeff& co, hipStream_t s);

// RGB fp16 [0,1] -> 10bit planar YUV420
void kRgb2Yuv(uint16_t* yp, uint16_t* up, uint16_t* vp, const uint16_t* rgb, int W, int H, const ColorCoeff& co,
              hipStream_t s);

void kFill(uint16_t* dst, long n, float v, hipStream_t s);
