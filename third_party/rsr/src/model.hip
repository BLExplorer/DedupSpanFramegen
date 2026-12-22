#include "model.h"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "conv.h"
#include "gpu.h"
#include "kernels.h"
#include "layout.h"
#include "safetensors.h"

namespace {

constexpr float kGnEps = 1e-5f;

// 一层卷积的权重 + 后端选择
struct ConvW {
    const __half* p = nullptr;  // wmma 时是 [kpad][(r*S+s)*C + c]，否则是原始 [K][C][R][S]
    int kpad = 0;               // 权重行数（16 对齐）
    int kout = 0;               // 实际输出通道数
    bool wmma = false;
};

struct BlockW {
    ConvW cm0, cm2, lk, at, rf;
    const __half* cm0b = nullptr;
    const __half* cm2b = nullptr;
    const __half* lkb = nullptr;
    const __half* atb = nullptr;
    const __half* rfb = nullptr;
    const __half* gnw = nullptr;
    const __half* gnb = nullptr;
};

std::string shapeStr(const StTensor& t) {
    std::string s;
    for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? "x" : "") + std::to_string(t.shape[i]);
    return s;
}

bool matchShape(const StTensor& t, std::initializer_list<long long> want) {
    if (t.shape.size() != want.size()) return false;
    size_t i = 0;
    for (long long w : want) {
        if (t.shape[i++] != w) return false;
    }
    return true;
}

// 调试用：按 pitch 布局把**真实像素**单独统计出来，并检查零列是否确实为 0
// （RSR_DBG=1 时生效）。dbgStats 直接整段统计会被零列稀释 1/3，容易看错。
void dbgStatsP(const __half* d, int nch, int th, int tw, int pitch, const char* tag, hipStream_t st) {
    static const bool on = getenv("RSR_DBG") != nullptr;
    if (!on) return;
    const long Ps = (long)th * pitch;
    const size_t n = (size_t)(nch / 16) * Ps * 16;
    std::vector<uint16_t> h(n);
    HIP_OK(hipStreamSynchronize(st));
    HIP_OK(hipMemcpy(h.data(), d, n * 2, hipMemcpyDeviceToHost));
    double lo = 1e9, hi = -1e9, sum = 0, sum2 = 0;
    long cnt = 0, padNz = 0;
    for (int cb = 0; cb < nch / 16; ++cb)
        for (int y = 0; y < th; ++y)
            for (int x = 0; x < pitch; ++x)
                for (int c = 0; c < 16; ++c) {
                    const long i = ((long)cb * Ps + (long)y * pitch + x) * 16 + c;
                    const float v = __half2float(*reinterpret_cast<const __half*>(&h[i]));
                    if (x < kPadCols || x >= kPadCols + tw) {
                        if (v != 0.f) ++padNz;
                        continue;
                    }
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                    sum += v;
                    sum2 += (double)v * v;
                    ++cnt;
                }
    const double m = sum / cnt;
    const double sd = std::sqrt(std::max(0.0, sum2 / cnt - m * m));
    std::printf("  [dbg] %-12s min %+.4f max %+.4f mean %+.4f sd %.4f  零列非零 %ld\n", tag, lo, hi, m, sd, padNz);
}

// 调试用：打印某段 device 缓冲的统计（RSR_DBG=1 时生效）
void dbgStats(const __half* d, long n, const char* tag, hipStream_t st) {
    static const bool on = getenv("RSR_DBG") != nullptr;
    if (!on) return;
    std::vector<uint16_t> h((size_t)n);
    // 同步拷贝：异步 D2H 到 pageable 内存（std::vector）在部分 HIP 版本上会直接报 invalid argument
    HIP_OK(hipStreamSynchronize(st));
    HIP_OK(hipMemcpy(h.data(), d, (size_t)n * 2, hipMemcpyDeviceToHost));
    HIP_OK(hipStreamSynchronize(st));
    double lo = 1e9, hi = -1e9, sum = 0, sum2 = 0;
    for (uint16_t u : h) {
        float v = __half2float(*reinterpret_cast<const __half*>(&u));
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        sum += v;
        sum2 += (double)v * v;
    }
    double m = sum / n;
    double sd = std::sqrt(std::max(0.0, sum2 / n - m * m));
    std::printf("  [dbg] %-12s min %+.4f max %+.4f mean %+.4f sd %.4f\n", tag, lo, hi, m, sd);
}

}  // namespace

struct RealPLKSR::Impl {
    ModelInfo info;
    hipStream_t stream = nullptr;
    ConvEngine conv;

    std::vector<std::unique_ptr<DevBuf>> pool;
    std::vector<BlockW> blocks;

    ConvW w0;  // feats.0：输入 3 通道补零到 16，走 WMMA
    const __half* b0 = nullptr;
    ConvW last;
    const __half* bl = nullptr;

    int TH = 0, TW = 0;    // tile 的**真实**行列数
    int WC = 0;            // 计算宽度（128 的倍数，>= TW）
    int PITCH = 0;         // 存储行距 = WC + 2*kPadCols
    long HW = 0;           // 存储像素数 = TH * PITCH（含行内零列）
    long HWr = 0;          // 真实像素数 = TH * TW
    int rLo = 0, rHi = -1;  // tile 内属于画面真实内容的行区间 [rLo, rHi)；rHi<0 表示 TH
    int gnChunks = 32;
    long groupElems = 0;

    __half *a = nullptr, *a2 = nullptr, *t0 = nullptr, *t3 = nullptr, *t128 = nullptr, *lkout = nullptr,
           *low = nullptr;
    float2* gnPartial = nullptr;
    float2* gnMeanRstd = nullptr;

    Arena arena;

    // 分阶段计时（RSR_PROF=1 生效，会强制同步，只用于定位瓶颈）
    double pfConv = 0, pfGn = 0, pfOther = 0, pfConv0 = 0, pfLast = 0;
    long pfFrames = 0;
    using clk = std::chrono::steady_clock;

    // ---- 权重加载 ----
    const StTensor& lookup(const SafeTensors& st, const std::string& name,
                           std::initializer_list<long long> expect = {}) {
        const StTensor* t = st.find(name);
        if (!t) t = st.findAny(name);
        if (!t) throw std::runtime_error("权重缺少张量: " + name);
        if (expect.size() && !matchShape(*t, expect)) {
            throw std::runtime_error("张量形状不符: " + name + " = " + shapeStr(*t) + "，期望 " +
                                     std::to_string(expect.size()) + " 维的另一形状");
        }
        return *t;
    }

    const __half* upload(const std::vector<uint16_t>& host) {
        auto buf = std::make_unique<DevBuf>();
        buf->alloc(host.size() * sizeof(uint16_t));
        HIP_OK(hipMemcpy(buf->p, host.data(), buf->bytes, hipMemcpyHostToDevice));
        const __half* ptr = reinterpret_cast<const __half*>(buf->p);
        pool.push_back(std::move(buf));
        return ptr;
    }

    const __half* take(const SafeTensors& st, const std::string& name,
                       std::initializer_list<long long> expect = {}) {
        lookup(st, name, expect);
        return upload(st.toHalf(name));
    }

    // 卷积权重：能走 WMMA 时排成 B16 块状布局
    //   wp[(rs * cBlocks + cb) * mBlocks + mb][16 输出通道][16 输入通道]
    // 每个 16x16 小块在内存里连续 512 字节，A 片段 load_matrix_sync 一发向量读就够。
    ConvW takeConv(const SafeTensors& st, const std::string& name, int C, int K, int R, int S) {
        lookup(st, name, {(long long)K, C, R, S});
        std::vector<uint16_t> src = st.toHalf(name);
        ConvW cw;
        cw.kout = K;
        cw.kpad = ((K + 15) / 16) * 16;
        cw.wmma = ConvEngine::supportsWmma(C, cw.kpad, WC);
        if (!cw.wmma) {
            cw.kpad = K;
            cw.p = upload(src);
            return cw;
        }
        const int cBlocks = C / 16, mBlocks = cw.kpad / 16;
        std::vector<uint16_t> dst((size_t)cw.kpad * C * R * S, 0);
        for (int k = 0; k < K; ++k)
            for (int r = 0; r < R; ++r)
                for (int s = 0; s < S; ++s)
                    for (int c = 0; c < C; ++c)
                        dst[((((size_t)(r * S + s) * cBlocks + (c >> 4)) * mBlocks + (k >> 4)) << 8) +
                            (size_t)(c & 15) * 16 + (k & 15)] = src[(((size_t)k * C + c) * R + r) * S + s];
        cw.p = upload(dst);
        return cw;
    }

    // 输入通道不足 16 的卷积（只有 feats.0 的 3 通道）：补零到 16 后同样排成 B16 块状布局。
    // 多出来的 13 个零通道不改变结果，只是让这一层能走 WMMA。
    ConvW takeConvPadC(const SafeTensors& st, const std::string& name, int K, int R, int S) {
        lookup(st, name, {(long long)K, 3, R, S});
        std::vector<uint16_t> src = st.toHalf(name);
        constexpr int C = 16;
        ConvW cw;
        cw.kout = K;
        cw.kpad = ((K + 15) / 16) * 16;
        cw.wmma = true;
        const int mBlocks = cw.kpad / 16;
        std::vector<uint16_t> dst((size_t)cw.kpad * C * R * S, 0);
        for (int k = 0; k < K; ++k)
            for (int r = 0; r < R; ++r)
                for (int s = 0; s < S; ++s)
                    for (int c = 0; c < 3; ++c)
                        dst[((((size_t)(r * S + s)) * mBlocks + (k >> 4)) << 8) + (size_t)c * 16 + (k & 15)] =
                            src[(((size_t)k * 3 + c) * R + r) * S + s];
        cw.p = upload(dst);
        return cw;
    }
};

RealPLKSR::RealPLKSR() : p_(new Impl()) {}
RealPLKSR::~RealPLKSR() = default;

const ModelInfo& RealPLKSR::info() const { return p_->info; }
size_t RealPLKSR::workspaceBytes() const { return p_->conv.workspaceBytes(); }
hipStream_t RealPLKSR::stream() const { return p_->stream; }

void RealPLKSR::setRowRange(int rLo, int rHi) {
    Impl& im = *p_;
    im.rLo = std::max(0, std::min(rLo, im.TH));
    im.rHi = (rHi < 0) ? im.TH : std::max(im.rLo, std::min(rHi, im.TH));
}

void RealPLKSR::load(const std::string& path, int tileH, int tileW, int normGroups, int deviceIndex, bool verbose) {
    Impl& im = *p_;
    im.TH = tileH;
    im.TW = tileW;
    // 计算宽度向上取 128（WMMA 片段约束），存储行距再加两侧各 kPadCols 个零列（layout.h）。
    // 于是 tile 宽不再必须是 128 的倍数，也不再需要靠 overlap 边距去躲列方向的越界读。
    im.WC = convComputeWidth(tileW);
    im.PITCH = im.WC + 2 * kPadCols;
    im.HW = (long)tileH * im.PITCH;   // 存储像素数
    im.HWr = (long)tileH * tileW;     // 真实像素数

    HIP_OK(hipSetDevice(deviceIndex));
    HIP_OK(hipStreamCreate(&im.stream));
    im.conv.setStream(im.stream);

    SafeTensors st(path);

    // ---- 结构探测（纯 CPU 逻辑，见 model_spec.cpp）----
    im.info = detectModel(st, normGroups);
    const ModelInfo& I = im.info;
    const int lastConvIdx = I.blocks + 2;

    if (verbose) {
        std::printf("模型 : RealPLKSR  dim=%d blocks=%d k=%d pdim=%d scale=%dx groups=%d\n", I.dim, I.blocks,
                    I.ksize, I.pdim, I.scale, I.groups);
    }

    // ---- 权重上传 ----
    im.w0 = im.takeConvPadC(st, "feats.0.weight", I.dim, 3, 3);
    im.b0 = im.take(st, "feats.0.bias", {I.dim});
    im.last = im.takeConv(st, "feats." + std::to_string(lastConvIdx) + ".weight", I.dim, 3 * I.scale * I.scale, 3, 3);
    im.bl = im.take(st, "feats." + std::to_string(lastConvIdx) + ".bias", {3LL * I.scale * I.scale});

    im.blocks.resize(I.blocks);
    for (int b = 0; b < I.blocks; ++b) {
        const std::string p = "feats." + std::to_string(b + 1) + ".";
        BlockW& w = im.blocks[b];
        w.cm0 = im.takeConv(st, p + "channel_mixer.0.weight", I.dim, 2 * I.dim, 3, 3);
        w.cm0b = im.take(st, p + "channel_mixer.0.bias", {2LL * I.dim});
        w.cm2 = im.takeConv(st, p + "channel_mixer.2.weight", 2 * I.dim, I.dim, 3, 3);
        w.cm2b = im.take(st, p + "channel_mixer.2.bias", {I.dim});
        w.lk = im.takeConv(st, p + "lk.conv.weight", I.pdim, I.pdim, I.ksize, I.ksize);
        w.lkb = im.take(st, p + "lk.conv.bias", {I.pdim});
        w.at = im.takeConv(st, p + "attn.f.0.weight", I.dim, I.dim, 3, 3);
        w.atb = im.take(st, p + "attn.f.0.bias", {I.dim});
        w.rf = im.takeConv(st, p + "refine.weight", I.dim, I.dim, 1, 1);
        w.rfb = im.take(st, p + "refine.bias", {I.dim});
        w.gnw = im.take(st, p + "norm.weight", {I.dim});
        w.gnb = im.take(st, p + "norm.bias", {I.dim});
    }

    // ---- scratch 分配 ----
    // 注意：这里**不再**要求 tile 宽是 128 的倍数 —— 计算宽度内部向上取整，多出来的列
    // 只算不写（保持零），见 layout.h。剩下的约束只有 B16 分块布局对 dim / groups 的要求。
    if (I.dim % 16 != 0 || (I.dim / I.groups) % 16 != 0)
        throw std::runtime_error("dim 或 groups 不满足 B16 布局要求（dim%16==0 且 (dim/groups)%16==0）");

    const long HW = im.HW;
    const size_t oneCh = (size_t)HW * sizeof(uint16_t);
    im.groupElems = (long)(I.dim / I.groups) * HW;
    im.gnChunks = (int)std::min<long>(64, std::max<long>(1, (im.groupElems + 16383) / 16384));

    const size_t channels = (size_t)(4 * I.dim) + (size_t)(2 * I.dim) + (size_t)I.pdim +
                            (size_t)std::max(16, 3 * I.scale * I.scale);
    const size_t gnBytes = sizeof(float2) * ((size_t)I.groups * im.gnChunks + (size_t)I.groups);
    im.arena.reserve(channels * oneCh + gnBytes + 4096 + 7 * 1024);

    // 每个激活缓冲前后各留 128 个 half 的安全余量。按 layout.h 的推算，行内零列已经保证
    // 所有读都落在 [0, nch*HW*16) 内（16 像素片段的最后一发正好读到最后一行最后一列），
    // 这块余量只是防御性的，不再承担「吸收越界读」的职责。
    constexpr size_t kPadH = 128;
    auto pushPad = [&](size_t nch) {
        __half* base = reinterpret_cast<__half*>(im.arena.push(nch * HW * 2 + kPadH * 2 * 2));
        return base + kPadH;
    };
    im.a = pushPad(I.dim);
    im.a2 = pushPad(I.dim);
    im.t0 = pushPad(I.dim);
    im.t3 = pushPad(I.dim);
    im.t128 = pushPad(2 * I.dim);
    im.lkout = pushPad(I.pdim);
    im.low = pushPad((size_t)std::max(16, 3 * I.scale * I.scale));

    im.gnPartial = reinterpret_cast<float2*>(im.arena.push(sizeof(float2) * (size_t)I.groups * im.gnChunks, 256));
    im.gnMeanRstd = reinterpret_cast<float2*>(im.arena.push(sizeof(float2) * (size_t)I.groups, 256));

    // 整块 scratch 一次性清零：行内零列与「计算宽度余量列」靠的就是这里的零，
    // 之后的卷积只写真实列、GN 只写真实列，这些列永远保持 0（= 真零填充）。
    // 1.7 GiB 在 550 GB/s 下约 3 ms，只在 load 时付一次。
    HIP_OK(hipMemsetAsync(im.arena.data(), 0, im.arena.used(), im.stream));
    HIP_OK(hipStreamSynchronize(im.stream));

    if (verbose) {
        std::printf("tile : %dx%d (LR) -> %dx%d (SR), 计算宽 %d + 两侧 %d 零列 = pitch %d, scratch %.1f MiB\n", im.TW,
                    im.TH, im.TW * I.scale, im.TH * I.scale, im.WC, kPadCols, im.PITCH,
                    im.arena.used() / 1048576.0);
    }
}

void RealPLKSR::forward(const uint16_t* dIn, uint16_t* dOut) {
    Impl& im = *p_;
    const ModelInfo& I = im.info;
    const int TH = im.TH, TW = im.TW;
    const int WC = im.WC, PITCH = im.PITCH;
    const long HW = im.HW;    // 存储像素数（含行内零列）
    const long HWr = im.HWr;  // 真实像素数（GN 统计的分母）
    const int S = I.scale;
    hipStream_t st = im.stream;

    // 统一入口：能走 WMMA 隐式 GEMM 就走（bias/激活在写入端融合），否则退回 im2col + rocBLAS
    auto runConv = [&](const ConvW& w, const __half* x, __half* y, int C, int Kout, int R, int Sp, int pad,
                       const __half* bias, int epi, const __half* mul) {
        if (w.wmma) {
            im.conv.forwardT(x, w.p, y, bias, epi, mul, C, TH, WC, PITCH, TW, w.kpad, Kout, R, Sp, pad, im.rLo,
                             im.rHi < 0 ? TH : im.rHi);
        } else {
            // 这条回退路径在 B16+pitch 布局下不可达（load 里已保证所有层都能走 WMMA），
            // 保留只为兼容旧模型形状；它按 NCHW/HW 解读缓冲，与 pitch 布局不兼容。
            im.conv.forward(x, w.p, y, 1, C, TH, TW, Kout, R, Sp, pad);
            if (bias) kConvEpilogue(reinterpret_cast<uint16_t*>(y), reinterpret_cast<const uint16_t*>(bias), Kout, HWr,
                                    epi == 2, st);
            if (epi == 3) kSigmoidMulInto(reinterpret_cast<uint16_t*>(y), reinterpret_cast<const uint16_t*>(mul),
                                          (long)Kout * HWr, st);
        }
    };

    const int EPI_RAW = 0, EPI_BIAS = 1, EPI_MISH = 2, EPI_SIGMUL = 3;

    // 分阶段计时：event 串在流里、最后统一同步一次。
    // 早期版本每个标记点都 hipStreamSynchronize，而 Windows 上一次同步约 0.15 ms，
    // 每块有 3 个标记点 —— 28 块下来给每个阶段都灌进几毫秒的假账
    // （当时把 GroupNorm 估成 4.2 ms/块，实测只有 0.08 ms/块，差 50 倍）。
    static const bool prof = getenv("RSR_PROF") != nullptr;
    constexpr int kMaxEv = 240;
    static hipEvent_t evs[kMaxEv];
    static unsigned char evStage[kMaxEv];
    static bool evInit = false;
    if (prof && !evInit) {
        for (int i = 0; i < kMaxEv; ++i) HIP_OK(hipEventCreate(&evs[i]));
        evInit = true;
    }
    int evN = 0;
    if (prof) HIP_OK(hipEventRecord(evs[evN++], st));
    auto mark = [&](int stage) {
        if (!prof || evN >= kMaxEv - 1) return;
        HIP_OK(hipEventRecord(evs[evN], st));
        evStage[evN] = (unsigned char)stage;
        ++evN;
    };

    // feats.0: 3 -> dim。原来走 im2col + rocBLAS（3 通道喂不满 mma，还要落盘 113 MB im2col），
    // 实测 20 ms；把输入补零到 16 通道后走 WMMA，多算 5 倍 FLOP 但只用 0.7 ms。
    kRgb3ToB16(reinterpret_cast<uint16_t*>(im.t3), dIn, TH, TW, PITCH, st);
    runConv(im.w0, im.t3, im.a, 16, I.dim, 3, 3, 1, im.b0, EPI_BIAS, nullptr);
    mark(0);
    if (getenv("RSR_DBG")) {
        dbgStats(reinterpret_cast<const __half*>(dIn), 3L * HWr, "input", st);  // NCHW，真实像素
        dbgStatsP(im.a, I.dim, TH, TW, PITCH, "conv0", st);
    }

    __half* cur = im.a;
    __half* nxt = im.a2;

    for (int b = 0; b < I.blocks; ++b) {
        const BlockW& w = im.blocks[b];

        // channel_mixer: dim -> 2dim (Mish) -> dim
        runConv(w.cm0, cur, im.t128, I.dim, 2 * I.dim, 3, 3, 1, w.cm0b, EPI_MISH, nullptr);
        mark(1);
        runConv(w.cm2, im.t128, im.t0, 2 * I.dim, I.dim, 3, 3, 1, w.cm2b, EPI_BIAS, nullptr);
        mark(2);

        // 大核（只作用于前 pdim 个通道，输入是 t0 的连续前段；结果写回 t0 前段）
        runConv(w.lk, im.t0, im.lkout, I.pdim, I.pdim, I.ksize, I.ksize, I.ksize / 2, w.lkb, EPI_BIAS, nullptr);
        HIP_OK(hipMemcpyAsync(im.t0, im.lkout, (size_t)I.pdim * HW * 2, hipMemcpyDeviceToDevice, st));
        mark(3);

        // Element-wise Attention：t3 = t0 * sigmoid(conv(t0)+bias)，省掉原来的 t1/t3 往返
        runConv(w.at, im.t0, im.t3, I.dim, I.dim, 3, 3, 1, w.atb, EPI_SIGMUL, im.t0);
        mark(4);

        // refine 1x1
        runConv(w.rf, im.t3, im.t0, I.dim, I.dim, 1, 1, 0, w.rfb, EPI_BIAS, nullptr);
        mark(5);

        // GroupNorm + 残差。统计只覆盖「真实行 × 真实列」：行内零列（pitch 布局）与
        // tile 上下那几行画面外填充（[0,rLo) / [rHi,TH)）都不算进分母 —— 它们不是像素。
        {
            const int gnH1 = (im.rHi < 0) ? TH : im.rHi;
            const long gnRows = gnH1 - im.rLo;
            const long gnElems = (long)(I.dim / I.groups) * gnRows * TW;
            const int gnChunks = (int)std::min<long>(im.gnChunks, std::max<long>(1, (gnElems + 16383) / 16384));
            kGnPartial(reinterpret_cast<const uint16_t*>(im.t0), im.gnPartial, I.groups, gnChunks, I.dim / I.groups,
                       TH, TW, PITCH, im.rLo, gnH1, st);
            kGnFinalize(im.gnPartial, im.gnMeanRstd, I.groups, gnChunks, gnElems, kGnEps, st);
            kGnApplyResidual(reinterpret_cast<uint16_t*>(nxt), reinterpret_cast<const uint16_t*>(im.t0),
                             reinterpret_cast<const uint16_t*>(w.gnw), reinterpret_cast<const uint16_t*>(w.gnb),
                             im.gnMeanRstd, I.dim, TH, TW, PITCH, I.groups, reinterpret_cast<const uint16_t*>(cur), st);
        }
        mark(6);

        if (b < 3 || b == I.blocks - 1) {
            char tag[64];
            std::snprintf(tag, sizeof(tag), "blk%d cm2", b);
            dbgStatsP(im.t0, I.dim, TH, TW, PITCH, tag, st);
            std::snprintf(tag, sizeof(tag), "blk%d lk", b);
            dbgStatsP(im.lkout, I.pdim, TH, TW, PITCH, tag, st);
            std::snprintf(tag, sizeof(tag), "blk%d attn", b);
            dbgStatsP(im.t3, I.dim, TH, TW, PITCH, tag, st);
            std::snprintf(tag, sizeof(tag), "blk%d out", b);
            dbgStatsP(nxt, I.dim, TH, TW, PITCH, tag, st);
            if (getenv("RSR_DBG")) {
                float2 mr[8] = {};
                const int ng = std::min(I.groups, 8);
                HIP_OK(hipStreamSynchronize(st));
                HIP_OK(hipMemcpy(mr, im.gnMeanRstd, sizeof(float2) * ng, hipMemcpyDeviceToHost));
                std::printf("  [dbg] blk%d gn g0", b);
                for (int g = 1; g < ng; ++g) std::printf(" | g%d %+.5f/%+.5f", g, mr[g].x, mr[g].y);
                std::printf("   (g0 %+.5f/%+.5f)\n", mr[0].x, mr[0].y);
            }
        }

        std::swap(cur, nxt);
    }

    // 末层 + PixelShuffle + 最近邻残差
    runConv(im.last, cur, im.low, I.dim, 3 * S * S, 3, 3, 1, im.bl, EPI_BIAS, nullptr);
    kPixelShuffleResidual(dOut, reinterpret_cast<const uint16_t*>(im.low), dIn, TH, TW, S, PITCH, st);
        mark(7);
    if (prof && evN > 1) {
        HIP_OK(hipEventSynchronize(evs[evN - 1]));
        double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int i = 1; i < evN; ++i) {
            float ms = 0;
            HIP_OK(hipEventElapsedTime(&ms, evs[i - 1], evs[i]));
            acc[evStage[i]] += ms;
        }
        const double tot = acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7];
        std::printf("  [prof] conv0 %.2f | cm0 %.2f | cm2 %.2f | lk %.2f | attn %.2f | ref %.2f | gn %.2f | "
                    "last %.2f (合计 %.2f)\n",
                    acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], tot);
    }

    if (getenv("RSR_DBG")) {
        dbgStatsP(cur, I.dim, TH, TW, PITCH, "last feat", st);
        dbgStatsP(im.low, 16, TH, TW, PITCH, "last conv", st);
        HIP_OK(hipStreamSynchronize(st));
        dbgStats(reinterpret_cast<const __half*>(dOut), 3L * HWr * S * S, "output", st);
    }
}
