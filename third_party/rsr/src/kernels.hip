#include "kernels.h"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>

#include "gpu.h"
#include "layout.h"

#define DEV __device__ __forceinline__

namespace {

// 宿主侧指针转换（只在 launch 函数里用；kernel 参数直接就是 __half*）
static inline __half* H(uint16_t* p) { return reinterpret_cast<__half*>(p); }
static inline const __half* HC(const uint16_t* p) { return reinterpret_cast<const __half*>(p); }

DEV float mishf(float v) {
    // mish(x) = x * tanh(softplus(x)) = x * (2s - s^2)/(2 - 2s + s^2), s = sigmoid(x)
    const float s = 1.f / (1.f + __expf(-v));
    const float s2 = s * s;
    return v * (2.f * s - s2) / (2.f - 2.f * s + s2);
}

__global__ void k_conv_epilogue(__half* __restrict__ y, const __half* __restrict__ bias, int C, long HW, int mish) {
    long total = (long)C * HW;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        int c = (int)(i / HW);
        float v = __half2float(y[i]) + __half2float(bias[c]);
        if (mish) v = mishf(v);
        y[i] = __float2half_rn(v);
    }
}

// NCHW 源 -> B16 目标：dst[((c>>4)*P + p)*16 + (c&15)]
__global__ void k_conv_epilogue_b16(__half* __restrict__ dst, const __half* __restrict__ src,
                                    const __half* __restrict__ bias, int C, long HW, int mish) {
    long total = (long)C * HW;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        int c = (int)(i / HW);
        long p = i - (long)c * HW;
        float v = __half2float(src[i]) + __half2float(bias[c]);
        if (mish) v = mishf(v);
        dst[((long)(c >> 4) * HW + p) * 16 + (c & 15)] = __float2half_rn(v);
    }
}

// NCHW <-> B16 通用转换（测试工具与调试用）
// RGB 三平面 -> B16 的 16 通道块（后 13 个通道补零），供 feats.0 走 WMMA 用。
// 直接走 im2col + rocBLAS 的话，这一层要落盘 113 MB 的 im2col 缓冲，实测 20 ms；
// 补零到 16 通道后虽然多算 5 倍 FLOP，但 WMMA 上只要 0.7 ms。
// 只写真实列；左右零列与「计算宽度余量列」保持分配时的零（见 layout.h）。
__global__ void k_rgb3_b16(__half* __restrict__ dst, const __half* __restrict__ src, int wr, int pitch, long HW) {
    const int y = blockIdx.y;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= wr) return;
    __half* d = dst + ((long)y * pitch + kPadCols + x) * 16;
    const long p = (long)y * wr + x;
    uint4 lo, hi;
    __half* l = reinterpret_cast<__half*>(&lo);
    l[0] = src[p];
    l[1] = src[HW + p];
    l[2] = src[2 * HW + p];
#pragma unroll
    for (int i = 3; i < 8; ++i) l[i] = __float2half_rn(0.f);
    hi = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(d) = lo;
    *reinterpret_cast<uint4*>(d + 8) = hi;
}

__global__ void k_to_b16(__half* __restrict__ dst, const __half* __restrict__ src, int C, long HW) {
    long total = (long)C * HW;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        int c = (int)(i / HW);
        long p = i - (long)c * HW;
        dst[((long)(c >> 4) * HW + p) * 16 + (c & 15)] = src[i];
    }
}

__global__ void k_from_b16(__half* __restrict__ dst, const __half* __restrict__ src, int C, long HW) {
    long total = (long)C * HW;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        int c = (int)(i / HW);
        long p = i - (long)c * HW;
        dst[i] = src[((long)(c >> 4) * HW + p) * 16 + (c & 15)];
    }
}

__global__ void k_sigmoid_mul(__half* __restrict__ a, const __half* __restrict__ b, long total) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        float x = __half2float(a[i]);
        float g = 1.f / (1.f + expf(-__half2float(b[i])));
        a[i] = __float2half_rn(x * g);
    }
}

// 向量化归约：每次读 16 字节（8 个 half），把 GroupNorm 的读取带宽吃满。
// 旧版标量 2 字节循环 + 只有 chunks*groups 个块（64 块）时占用率极低，
// 实测每个 tile 的 28 次 GroupNorm 要花掉近 9 ms，比全部卷积还贵。
//
// pitch 布局下按「行」切块（一行 = 一个 16 通道块的一行像素）：
// 组内存储是连续的 rpb = ncb*th 行、每行 pitch*16 个 half，行号 r 直接对应
// gbase + r*rowHalves，不需要任何整除；每行只扫真实列 [kPadCols, kPadCols+wr)。
__global__ void k_gn_partial(const __half* __restrict__ x, float2* __restrict__ out, int chunks, int ncb, int th,
                             int wr, int pitch, int h0, int h1) {
    const int g = blockIdx.y;
    const int ci = blockIdx.x;
    const long rowHalves = (long)pitch * 16;
    const long rpb = (long)ncb * th;              // 一个组在整个 tile 上的行数（含画面外填充行）
    const int rows = h1 - h0;                     // 参与统计的行数（只数真实行）
    const long nb = (long)ncb * rows;             // 一个组要统计的行块总数
    const long per = (nb + chunks - 1) / chunks;
    const long r0 = (long)ci * per;
    if (r0 >= nb) {
        if (threadIdx.x == 0) out[g * chunks + ci] = make_float2(0.f, 0.f);
        return;
    }
    const long r1 = (r0 + per < nb) ? (r0 + per) : nb;
    const __half* gbase = x + (long)g * rpb * rowHalves;
    const int n4 = wr * 2;  // 每行真实区域的 uint4 个数（16 通道 × wr 像素 / 8）

    float sum = 0.f, ssq = 0.f;
    for (long i = r0; i < r1; ++i) {
        const long cb = i / rows;                 // 第几个 16 通道块
        const int row = h0 + (int)(i - cb * rows);  // 真实行号（跳过 tile 上下填充）
        const uint4* p4 = reinterpret_cast<const uint4*>(gbase + (cb * th + row) * rowHalves + kPadCols * 16);
        for (int t = threadIdx.x; t < n4; t += blockDim.x) {
            uint4 u = p4[t];
            const __half2* q = reinterpret_cast<const __half2*>(&u);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(q[j]);
                sum += f.x + f.y;
                ssq += f.x * f.x + f.y * f.y;
            }
        }
    }

    __shared__ float sh1[256];
    __shared__ float sh2[256];
    sh1[threadIdx.x] = sum;
    sh2[threadIdx.x] = ssq;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sh1[threadIdx.x] += sh1[threadIdx.x + stride];
            sh2[threadIdx.x] += sh2[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[g * chunks + ci] = make_float2(sh1[0], sh2[0]);
}

// 读走 partial 并顺手清零：下一轮卷积写回端可以直接累加，不必再发一个 memset
// （32 字节的 hipMemsetAsync 在 Windows 上是一次完整 kernel launch，实测比这个 kernel 本身还贵）。
// realElems 是**真实元素数**（不含行内零列），不是存储元素数。
__global__ void k_gn_finalize(float2* __restrict__ partial, float2* __restrict__ meanRstd, int chunks,
                              long realElems, float eps) {
    int g = blockIdx.x;
    if (threadIdx.x != 0) return;
    float s = 0.f, q = 0.f;
    for (int i = 0; i < chunks; ++i) {
        float2 v = partial[g * chunks + i];
        s += v.x;
        q += v.y;
        partial[g * chunks + i] = make_float2(0.f, 0.f);
    }
    float inv = 1.f / (float)realElems;
    float mean = s * inv;
    float var = q * inv - mean * mean;
    if (var < 0.f) var = 0.f;
    meanRstd[g] = make_float2(mean, rsqrtf(var + eps));
}

// x/y/res 均为 B16 + pitch 布局，一行为一个 16 通道块的 th*pitch 个像素，只处理真实列。
// 一个线程处理一个像素的 16 个通道（正好 2 个 uint4），读写都合并。
// 条件：每组通道数是 16 的整数倍，因此同一 16 通道块必然落在同一个 group 内。
// 零列与余量列不写，保持 0 —— 下一个卷积在画面左右边缘读到的就是真零填充。
__global__ void k_gn_apply_residual2(__half* __restrict__ y, const __half* __restrict__ x,
                                     const __half* __restrict__ gamma, const __half* __restrict__ beta,
                                     const float2* __restrict__ meanRstd, int gpc, int th, int wr, int pitch,
                                     const __half* __restrict__ res) {
    const int cb = blockIdx.y;
    const int hh = blockIdx.x;
    // 组号 = 起始通道 / 每组通道数；cb 是 16 通道块编号，必须先乘回 16
    const float2 mr = meanRstd[(cb * 16) / gpc];
    const long base = ((long)cb * th + hh) * (long)pitch * 16 + (long)kPadCols * 16;

    for (int i = threadIdx.x; i < wr; i += blockDim.x) {
        const long pb = base + (long)i * 16;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const long o = pb + h * 8;
            uint4 xu = *reinterpret_cast<const uint4*>(x + o);
            uint4 ru = *reinterpret_cast<const uint4*>(res + o);
            uint4 gu = *reinterpret_cast<const uint4*>(gamma + cb * 16 + h * 8);
            uint4 bu = *reinterpret_cast<const uint4*>(beta + cb * 16 + h * 8);
            const __half2* xq = reinterpret_cast<const __half2*>(&xu);
            const __half2* rq = reinterpret_cast<const __half2*>(&ru);
            const __half2* gq = reinterpret_cast<const __half2*>(&gu);
            const __half2* bq = reinterpret_cast<const __half2*>(&bu);
            uint4 out;
            __half2* oq = reinterpret_cast<__half2*>(&out);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __half22float2(xq[j]);
                float2 gf = __half22float2(gq[j]);
                float2 bf = __half22float2(bq[j]);
                float2 rf = __half22float2(rq[j]);
                oq[j] = __floats2half2_rn((xf.x - mr.x) * mr.y * gf.x + bf.x + rf.x,
                                          (xf.y - mr.x) * mr.y * gf.y + bf.y + rf.y);
            }
            *reinterpret_cast<uint4*>(y + o) = out;
        }
    }
}

// low 为 B16 + pitch（12 个输出通道落在第一个 16 通道块内），lr / out 为 NCHW
__global__ void k_ps_residual(__half* __restrict__ out, const __half* __restrict__ low,
                              const __half* __restrict__ lr, int H, int W, int S, int pitch) {
    const int OW = W * S, OH = H * S;
    long total = 3L * OW * OH;
    long HW = (long)H * W;
    const long cbStr = (long)H * pitch * 16;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        long c = i / ((long)OW * OH);
        long r = i - c * ((long)OW * OH);
        int oy = (int)(r / OW);
        int ox = (int)(r - (long)oy * OW);
        int sy = oy / S, sx = ox / S;
        int lc = (int)c * S * S + (oy % S) * S + (ox % S);
        const long lpPitch = (long)sy * pitch + kPadCols + sx;  // low 的 pitch 布局
        const long lpFlat = (long)sy * W + sx;                  // lr 是 NCHW
        float v = __half2float(low[(long)(lc >> 4) * cbStr + lpPitch * 16 + (lc & 15)]) +
                  __half2float(lr[(long)c * HW + lpFlat]);
        out[i] = __float2half_rn(v);
    }
}

__global__ void k_copy_tile(__half* __restrict__ dst, const __half* __restrict__ src, int sw, int sh, int x0, int y0,
                            int tw, int th) {
    long total = 3L * tw * th;
    long HWd = (long)tw * th;
    long HWs = (long)sw * sh;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        int c = (int)(i / HWd);
        long r = i - (long)c * HWd;
        int yy = (int)(r / tw);
        int xx = (int)(r - (long)yy * tw);
        int sx = x0 + xx, sy = y0 + yy;
        // 越界补零（不是边缘复制）：训练时 Conv2d 用的是 zero padding，缓冲外补零才和它逐比特一致。
        // 原来夹取到边界，等于拿「边缘像素复制」当上下文，会让画面最上/最下十几行与 PyTorch 有偏差。
        dst[i] = (sx >= 0 && sx < sw && sy >= 0 && sy < sh) ? src[(long)c * HWs + (long)sy * sw + sx]
                                                            : __float2half(0.f);
    }
}

__global__ void k_blit(__half* __restrict__ dst, const __half* __restrict__ src, int dw, int dh, int sw, int sh,
                       int dx0, int dy0, int w, int h, int sx0, int sy0) {
    long total = 3L * w * h;
    long HWd = (long)dw * dh;
    long HWs = (long)sw * sh;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        int c = (int)(i / ((long)w * h));
        long r = i - (long)c * w * h;
        int yy = (int)(r / w);
        int xx = (int)(r - (long)yy * w);
        int dxi = dx0 + xx, dyi = dy0 + yy;
        if (dxi < 0 || dxi >= dw || dyi < 0 || dyi >= dh) continue;
        dst[(long)c * HWd + (long)dyi * dw + dxi] = src[(long)c * HWs + (long)(sy0 + yy) * sw + (sx0 + xx)];
    }
}

__global__ void k_yuv2rgb(__half* __restrict__ rgb, const uint16_t* __restrict__ yp, const uint16_t* __restrict__ up,
                          const uint16_t* __restrict__ vp, int W, int H, int cs, ColorCoeff co) {
    long total = (long)W * H;
    long HW = total;
    float kg = 1.f - co.kr - co.kb;
    float rCr = 2.f * (1.f - co.kr);
    float gCb = 2.f * co.kb * (1.f - co.kb) / kg;
    float gCr = 2.f * co.kr * (1.f - co.kr) / kg;
    float bCb = 2.f * (1.f - co.kb);
    int cw = W >> cs, chh = H >> cs;

    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        int yy = (int)(i / W);
        int xx = (int)(i - (long)yy * W);
        float Y = ((float)yp[i] - co.yMin) * co.yScale;
        long ci = (long)(yy >> cs) * cw + (xx >> cs);
        float cb = ((float)up[ci] - co.cMid) * co.cScale;
        float cr = ((float)vp[ci] - co.cMid) * co.cScale;

        float R = Y + rCr * cr;
        float B = Y + bCb * cb;
        float G = Y - gCb * cb - gCr * cr;
        R = fminf(fmaxf(R, 0.f), 1.f);
        G = fminf(fmaxf(G, 0.f), 1.f);
        B = fminf(fmaxf(B, 0.f), 1.f);
        rgb[i] = __float2half_rn(R);
        rgb[i + HW] = __float2half_rn(G);
        rgb[i + 2 * HW] = __float2half_rn(B);
        (void)chh;
    }
}

__global__ void k_rgb2y(uint16_t* __restrict__ py, const __half* __restrict__ rgb, int W, int H, ColorCoeff co) {
    long total = (long)W * H;
    long HW = total;
    float kg = 1.f - co.kr - co.kb;
    float ySpan = 1.f / co.yScale;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        float R = __half2float(rgb[i]);
        float G = __half2float(rgb[i + HW]);
        float B = __half2float(rgb[i + 2 * HW]);
        float Y = co.kr * R + kg * G + co.kb * B;
        float code = co.yMin + Y * ySpan + 0.5f;
        code = fminf(fmaxf(code, 0.f), 1023.f);
        py[i] = (uint16_t)code;
    }
}

// 2x2 box 降采样 + Cb/Cr（MPEG2 左对齐色度）
__global__ void k_rgb2c(uint16_t* __restrict__ pu, uint16_t* __restrict__ pv, const __half* __restrict__ rgb, int W,
                        int H, ColorCoeff co) {
    int cw = W >> 1, chh = H >> 1;
    long total = (long)cw * chh;
    long HW = (long)W * H;
    float kg = 1.f - co.kr - co.kb;
    float cSpan = 1.f / co.cScale;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        int cy = (int)(i / cw);
        int cx = (int)(i - (long)cy * cw);
        float r = 0, g = 0, b = 0;
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                long si = (long)(cy * 2 + dy) * W + (cx * 2 + dx);
                r += __half2float(rgb[si]);
                g += __half2float(rgb[si + HW]);
                b += __half2float(rgb[si + 2 * HW]);
            }
        }
        r *= 0.25f; g *= 0.25f; b *= 0.25f;
        float Y = co.kr * r + kg * g + co.kb * b;
        float cb = (b - Y) / (2.f * (1.f - co.kb));
        float cr = (r - Y) / (2.f * (1.f - co.kr));
        float u = co.cMid + cb * cSpan + 0.5f;
        float v = co.cMid + cr * cSpan + 0.5f;
        u = fminf(fmaxf(u, 0.f), 1023.f);
        v = fminf(fmaxf(v, 0.f), 1023.f);
        pu[i] = (uint16_t)u;
        pv[i] = (uint16_t)v;
    }
}

__global__ void k_fill(__half* __restrict__ dst, long total, float v) {
    __half hv = __float2half_rn(v);
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) dst[i] = hv;
}

// ---------------------------------------------------------------------------
// 逐帧裸数据 <-> RGB fp16 planar
//
// 整型格式一律按满量程线性映射（8bit/255、16bit/65535），不做伽马转换：
// ffmpeg 的 YUV->RGB 给出的本来就是 display-referred 编码值，模型训练也是吃这种值，
// 所以 --pipe 进来的帧和文件模式进模型的数值在同一个量纲上。
// ---------------------------------------------------------------------------
DEV float fetchCh(const void* src, long px, int c, int fmt) {
    switch (fmt) {
        case 0: return (float)((const unsigned char*)src)[px * 4 + c] * (1.f / 255.f);
        case 1: return (float)((const unsigned short*)src)[px * 4 + c] * (1.f / 65535.f);
        case 2: return __half2float(((const __half*)src)[px * 4 + c]);
        case 3: return ((const float*)src)[px * 4 + c];
        default: return (float)((const unsigned short*)src)[px * 3 + c] * (1.f / 65535.f);  // rgb48
    }
}

DEV void storeCh(void* dst, long px, int c, float v, int fmt) {
    v = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
    switch (fmt) {
        case 0: ((unsigned char*)dst)[px * 4 + c] = (unsigned char)(v * 255.f + 0.5f); break;
        case 1: ((unsigned short*)dst)[px * 4 + c] = (unsigned short)(v * 65535.f + 0.5f); break;
        case 2: ((__half*)dst)[px * 4 + c] = __float2half_rn(v); break;
        case 3: ((float*)dst)[px * 4 + c] = v; break;
        default: ((unsigned short*)dst)[px * 3 + c] = (unsigned short)(v * 65535.f + 0.5f); break;
    }
}

__global__ void k_raw_to_planar3(__half* __restrict__ rgb, const void* __restrict__ src, int W, int H, int fmt) {
    long total = (long)W * H;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        rgb[i] = __float2half_rn(fetchCh(src, i, 0, fmt));
        rgb[i + total] = __float2half_rn(fetchCh(src, i, 1, fmt));
        rgb[i + 2 * total] = __float2half_rn(fetchCh(src, i, 2, fmt));
    }
}

__global__ void k_planar_to_raw(void* __restrict__ dst, const __half* __restrict__ rgb,
                               const void* __restrict__ srcFull, int W, int H, int S, int fmt) {
    const int ow = W * S;
    const long total = (long)ow * (long)(H * S);
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        const int oy = (int)(i / ow);
        const int ox = (int)(i - (long)oy * ow);
        const long si = (long)(oy / S) * W + (ox / S);
        storeCh(dst, i, 0, __half2float(rgb[i]), fmt);
        storeCh(dst, i, 1, __half2float(rgb[i + total]), fmt);
        storeCh(dst, i, 2, __half2float(rgb[i + 2 * total]), fmt);
        if (fmt != 4) {  // rgb48 没有 alpha
            // alpha 不经过 fp16：直接从原始输入帧最近邻取样，逐比特原样带过去
            storeCh(dst, i, 3, srcFull ? fetchCh(srcFull, si, 3, fmt) : 1.f, fmt);
        }
    }
}

int gridFor(long total, int threads) {
    long g = (total + threads - 1) / threads;
    if (g > 65535 * 8) g = 65535 * 8;
    if (g < 1) g = 1;
    return (int)g;
}

}  // namespace

void kConvEpilogue(uint16_t* y, const uint16_t* bias, int C, long HW, bool mish, hipStream_t s) {
    long total = (long)C * HW;
    int th = 256;
    k_conv_epilogue<<<gridFor(total, th), th, 0, s>>>(H(y), HC(bias), C, HW, mish ? 1 : 0);
}

void kConvEpilogueB16(uint16_t* dst, const uint16_t* src, const uint16_t* bias, int C, long HW, bool mish,
                      hipStream_t s) {
    long total = (long)C * HW;
    int th = 256;
    k_conv_epilogue_b16<<<gridFor(total, th), th, 0, s>>>(H(dst), HC(src), HC(bias), C, HW, mish ? 1 : 0);
}

void kRgb3ToB16(uint16_t* dst, const uint16_t* src, int th, int wr, int pitch, hipStream_t s) {
    int nt = 256;
    dim3 grid((unsigned)((wr + nt - 1) / nt), (unsigned)th);
    k_rgb3_b16<<<grid, nt, 0, s>>>(H(dst), HC(src), wr, pitch, (long)th * wr);
}

void kToB16(uint16_t* dst, const uint16_t* src, int C, long HW, hipStream_t s) {
    long total = (long)C * HW;
    int th = 256;
    k_to_b16<<<gridFor(total, th), th, 0, s>>>(H(dst), HC(src), C, HW);
}

void kFromB16(uint16_t* dst, const uint16_t* src, int C, long HW, hipStream_t s) {
    long total = (long)C * HW;
    int th = 256;
    k_from_b16<<<gridFor(total, th), th, 0, s>>>(H(dst), HC(src), C, HW);
}

__global__ void k_sigmoid_mul_into(__half* __restrict__ dst, const __half* __restrict__ mul, long total) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        float g = 1.f / (1.f + expf(-__half2float(dst[i])));
        dst[i] = __float2half_rn(__half2float(mul[i]) * g);
    }
}

void kSigmoidMulInto(uint16_t* dst, const uint16_t* mul, long total, hipStream_t s) {
    int th = 256;
    k_sigmoid_mul_into<<<gridFor(total, th), th, 0, s>>>(H(dst), HC(mul), total);
}

void kSigmoidMul(uint16_t* a, const uint16_t* b, long total, hipStream_t s) {
    int th = 256;
    k_sigmoid_mul<<<gridFor(total, th), th, 0, s>>>(H(a), HC(b), total);
}

void kGnPartial(const uint16_t* x, float2* partial, int groups, int chunks, int gpc, int th, int wr, int pitch,
                int h0, int h1, hipStream_t s) {
    dim3 grid((unsigned)chunks, (unsigned)groups);
    k_gn_partial<<<grid, 256, 0, s>>>(HC(x), partial, chunks, gpc / 16, th, wr, pitch, h0, h1);
}

void kGnFinalize(float2* partial, float2* meanRstd, int groups, int chunks, long realElems, float eps,
                 hipStream_t s) {
    k_gn_finalize<<<groups, 32, 0, s>>>(partial, meanRstd, chunks, realElems, eps);
}

void kGnApplyResidual(uint16_t* y, const uint16_t* x, const uint16_t* gamma, const uint16_t* beta,
                      const float2* meanRstd, int C, int th, int wr, int pitch, int groups, const uint16_t* res,
                      hipStream_t s) {
    int nt = 256;
    int gpc = C / groups;
    dim3 grid((unsigned)th, (unsigned)(C / 16));
    k_gn_apply_residual2<<<grid, nt, 0, s>>>(H(y), HC(x), HC(gamma), HC(beta), meanRstd, gpc, th, wr, pitch, HC(res));
}

void kPixelShuffleResidual(uint16_t* out, const uint16_t* low, const uint16_t* lr, int ih, int iw, int S, int pitch,
                           hipStream_t s) {
    long total = 3L * (long)iw * S * (long)ih * S;
    int th = 256;
    k_ps_residual<<<gridFor(total, th), th, 0, s>>>(H(out), HC(low), HC(lr), ih, iw, S, pitch);
}

void kCopyTile(uint16_t* dst, const uint16_t* src, int sw, int sh, int x0, int y0, int tw, int th, hipStream_t s) {
    long total = 3L * tw * th;
    int nt = 256;
    k_copy_tile<<<gridFor(total, nt), nt, 0, s>>>(H(dst), HC(src), sw, sh, x0, y0, tw, th);
}

void kBlit(uint16_t* dst, const uint16_t* src, int dw, int dh, int sw, int sh, int dx0, int dy0, int w, int h,
           int sx0, int sy0, hipStream_t s) {
    if (w <= 0 || h <= 0) return;
    long total = 3L * w * h;
    int nt = 256;
    k_blit<<<gridFor(total, nt), nt, 0, s>>>(H(dst), HC(src), dw, dh, sw, sh, dx0, dy0, w, h, sx0, sy0);
}

void kYuv2Rgb(uint16_t* rgb, const uint16_t* yp, const uint16_t* up, const uint16_t* vp, int iw, int ih,
              int chromaShift, const ColorCoeff& co, hipStream_t s) {
    long total = (long)iw * ih;
    int nt = 256;
    k_yuv2rgb<<<gridFor(total, nt), nt, 0, s>>>(H(rgb), yp, up, vp, iw, ih, chromaShift, co);
}

void kRgb2Yuv(uint16_t* yp, uint16_t* up, uint16_t* vp, const uint16_t* rgb, int iw, int ih, const ColorCoeff& co,
              hipStream_t s) {
    int nt = 256;
    k_rgb2y<<<gridFor((long)iw * ih, nt), nt, 0, s>>>(yp, HC(rgb), iw, ih, co);
    k_rgb2c<<<gridFor((long)(iw / 2) * (ih / 2), nt), nt, 0, s>>>(up, vp, HC(rgb), iw, ih, co);
}

void kFill(uint16_t* dst, long n, float v, hipStream_t s) {
    int nt = 256;
    k_fill<<<gridFor(n, nt), nt, 0, s>>>(H(dst), n, v);
}

int frameFmtBytes(int fmt) {
    static const int kB[FMT_COUNT] = {4, 8, 8, 16, 6};
    return (fmt >= 0 && fmt < FMT_COUNT) ? kB[fmt] : 0;
}

void kRawToPlanar3(uint16_t* rgb, const void* src, int W, int H, int fmt, hipStream_t s) {
    int nt = 256;
    // 直接用 reinterpret_cast：这里的形参名 H 会遮住文件顶部的 H() 转换助手
    k_raw_to_planar3<<<gridFor((long)W * H, nt), nt, 0, s>>>(reinterpret_cast<__half*>(rgb), src, W, H, fmt);
}

void kPlanarToRaw(void* dst, const uint16_t* rgb, const void* srcFull, int W, int H, int S, int fmt, hipStream_t s) {
    int nt = 256;
    k_planar_to_raw<<<gridFor((long)W * S * H * S, nt), nt, 0, s>>>(dst, HC(rgb), srcFull, W, H, S, fmt);
}
