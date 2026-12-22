// rsr —— RealPLKSR 视频超分管线（ROCm / HIP，无 Python）
//
// 流程: ffmpeg 解码管道 -> YUV420/444 10bit -> GPU 转 RGB fp16 -> 分块推理 -> GPU 转 YUV -> ffmpeg 编码管道

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "gpu.h"
#include "kernels.h"
#include "model.h"
#include "video.h"

namespace {

void dbgStatsH(const uint16_t* d, long n, const char* tag, hipStream_t st) {
    std::vector<uint16_t> h((size_t)n);
    HIP_OK(hipMemcpyAsync(h.data(), d, (size_t)n * 2, hipMemcpyDeviceToHost, st));
    HIP_OK(hipStreamSynchronize(st));
    double lo = 1e9, hi = -1e9, sum = 0;
    for (uint16_t u : h) {
        float v = __half2float(*reinterpret_cast<const __half*>(&u));
        if (v < lo) lo = v;
        if (v > hi) hi = v;
        sum += v;
    }
    std::printf("  [dbg] %-10s min %+.4f max %+.4f mean %+.4f\n", tag, lo, hi, sum / n);
}

void dbgStatsU(const uint16_t* d, long n, const char* tag, hipStream_t st) {
    std::vector<uint16_t> h((size_t)n);
    HIP_OK(hipMemcpyAsync(h.data(), d, (size_t)n * 2, hipMemcpyDeviceToHost, st));
    HIP_OK(hipStreamSynchronize(st));
    unsigned lo = 65535, hi = 0;
    double sum = 0;
    for (uint16_t u : h) {
        if (u < lo) lo = u;
        if (u > hi) hi = u;
        sum += u;
    }
    std::printf("  [dbg] %-10s min %u max %u mean %.1f\n", tag, lo, hi, sum / n);
}


struct Options {
    std::string input;
    std::string output;
    std::string model;
    std::string ffmpeg = "ffmpeg";
    std::string ffprobe = "ffprobe";
    std::string encoder = "libx265 -crf 18 -preset medium";
    std::string outPixFmt = "yuv420p10le";
    int tile = 0;  // 0 = 自动（宽度取整幅画面，高度按显存预算切）
    int tileH = 0;  // 0 = 自动按画面高度铺满（宽度受 WMMA 约束，不能自动调）
    int overlap = 8;
    int normGroups = 4;
    int gpu = -1;  // -1 = 自动挑（优先 gfx12xx 独显）
    long long frames = -1;
    double start = -1;
    int bench = 0;
    bool info = false;
    bool verbose = false;
    // ---- 逐帧裸数据模式（供别的软件当 worker 用）----
    bool pipe = false;
    int pipeW = 0, pipeH = 0;
    int frameFmt = FMT_RGBA16;
    std::string frameFmtName = "rgba16";
    // ---- worker 模式：对齐 Python 桥接 rsr_rgba.py 的环境变量契约 ----
    // 自己按 KEEPLIST/stdin 取帧、推理、可选缩放后写 stdout；免去 Python 中转进程。
    bool worker = false;
    std::string workerWeight;  // -m 权重（也可由 RSR_WEIGHT 环境变量给）
};

// 读环境变量：缺省值 def；存在但为空串按缺省处理。
static std::string envOr(const char* k, const std::string& def) {
    const char* v = std::getenv(k);
    return (v && *v) ? std::string(v) : def;
}
static int envInt(const char* k, int def) {
    const char* v = std::getenv(k);
    return (v && *v) ? std::atoi(v) : def;
}

int parseFrameFmt(const std::string& s) {
    if (s == "rgba8") return FMT_RGBA8;
    if (s == "rgba16") return FMT_RGBA16;
    if (s == "rgba16f" || s == "rgba_half") return FMT_RGBA16F;
    if (s == "rgba32f" || s == "rgba_float") return FMT_RGBA32F;
    if (s == "rgb48" || s == "rgb16") return FMT_RGB48;
    throw std::runtime_error("未知 --fmt: " + s + "（rgba8 / rgba16 / rgba16f / rgba32f / rgb48）");
}

// "1920x1080" / "1920X1080"
void parseSize(const std::string& s, int& w, int& h) {
    size_t x = s.find_first_of("xX*");
    if (x == std::string::npos) throw std::runtime_error("--size 格式应为 WxH，例如 1920x1080");
    w = std::atoi(s.substr(0, x).c_str());
    h = std::atoi(s.substr(x + 1).c_str());
    if (w <= 0 || h <= 0) throw std::runtime_error("--size 宽高必须为正");
}

void setBinaryStdio() {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

// 读到凑满 n 字节或 EOF：返回实际读到的字节数
size_t readFullStdin(void* p, size_t n) {
    size_t got = 0;
    uint8_t* q = static_cast<uint8_t*>(p);
    while (got < n) {
        size_t r = std::fread(q + got, 1, n - got, stdin);
        if (r == 0) break;
        got += r;
    }
    return got;
}

bool writeFullStdout(const void* p, size_t n) {
    const uint8_t* q = static_cast<const uint8_t*>(p);
    size_t put = 0;
    while (put < n) {
        size_t w = std::fwrite(q + put, 1, n - put, stdout);
        if (w == 0) return false;
        put += w;
    }
    return std::fflush(stdout) == 0;
}

// CPU Lanczos4 缩放 RGBA8（仅 RGB，alpha 置 255）——对齐 Python 桥接里
// cv2.resize(src[:,:,:3], INTER_LANCZOS4) + alpha=255 的行为，输出尺寸不同时才走。
static float lanczos4(float x) {
    x = std::fabs(x);
    if (x < 1e-6f) return 1.0f;
    if (x >= 4.0f) return 0.0f;
    const float pi = 3.14159265358979323846f;
    const float a = pi * x;
    // sin(pi x)/(pi x) * sin(pi x/4)/(pi x/4)，Lanczos4 窗口半径 4
    return (std::sin(a) / a) * (std::sin(a / 4.0f) / (a / 4.0f));
}

static void resizeRgbaLanczos4(const uint8_t* src, int sw, int sh,
                               uint8_t* dst, int dw, int dh) {
    if (sw == dw && sh == dh) {
        std::memcpy(dst, src, (size_t)sw * sh * 4);
        return;
    }
    // 两遍：先横向到 dw×sh，再纵向到 dw×dh。每像素取半径 4 的权重。
    // 越界抽头按 cv2 的 BORDER_REPLICATE 语义处理（下标夹到 [0,n-1]，权重不丢）；
    // 内部抽头本来全在图内，走无分支的快路径，两者只在最外 4 列/行不同。
    std::vector<float> tmp((size_t)dw * sh * 3);
    const float xr = (float)sw / (float)dw;
    for (int y = 0; y < sh; ++y) {
        const uint8_t* srow = src + (size_t)y * sw * 4;
        for (int x = 0; x < dw; ++x) {
            const float center = (x + 0.5f) * xr - 0.5f;
            const int c0 = (int)std::floor(center);
            float wsum = 0, r = 0, g = 0, b = 0;
            const bool inner = (c0 >= 3) && (c0 <= sw - 5);
            for (int s = c0 - 3; s <= c0 + 4; ++s) {
                const float w = lanczos4((float)s - center);
                wsum += w;
                const int i = inner ? s : (s < 0 ? 0 : (s > sw - 1 ? sw - 1 : s));
                const uint8_t* p = srow + (size_t)i * 4;
                r += w * p[0]; g += w * p[1]; b += w * p[2];
            }
            float* d = tmp.data() + (size_t)y * dw * 3 + (size_t)x * 3;
            if (wsum > 1e-6f) { d[0] = r / wsum; d[1] = g / wsum; d[2] = b / wsum; }
            else { const uint8_t* p = srow + (size_t)std::min(sw - 1, std::max(0, (int)center)) * 4;
                   d[0] = p[0]; d[1] = p[1]; d[2] = p[2]; }
        }
    }
    const float yr = (float)sh / (float)dh;
    for (int y = 0; y < dh; ++y) {
        const float center = (y + 0.5f) * yr - 0.5f;
        const int c0 = (int)std::floor(center);
        const bool inner = (c0 >= 3) && (c0 <= sh - 5);
        for (int x = 0; x < dw; ++x) {
            float wsum = 0, r = 0, g = 0, b = 0;
            for (int s = c0 - 3; s <= c0 + 4; ++s) {
                const float w = lanczos4((float)s - center);
                wsum += w;
                const int i = inner ? s : (s < 0 ? 0 : (s > sh - 1 ? sh - 1 : s));
                const float* p = tmp.data() + (size_t)i * dw * 3 + (size_t)x * 3;
                r += w * p[0]; g += w * p[1]; b += w * p[2];
            }
            uint8_t* d = dst + (size_t)y * dw * 4 + (size_t)x * 4;
            auto clamp = [](float v) -> uint8_t {
                return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : (v + 0.5f));
            };
            if (wsum > 1e-6f) { d[0] = clamp(r / wsum); d[1] = clamp(g / wsum); d[2] = clamp(b / wsum); }
            else { const float* p = tmp.data() + (size_t)std::min(sh - 1, std::max(0, (int)center)) * dw * 3 + (size_t)x * 3;
                   d[0] = clamp(p[0]); d[1] = clamp(p[1]); d[2] = clamp(p[2]); }
            d[3] = 255;
        }
    }
}

void usage() {
    std::printf(
        "rsr —— RealPLKSR 视频超分（ROCm/HIP）\n\n"
        "  rsr -i <输入> -o <输出> -m <model.safetensors> [选项]\n\n"
        "必填:\n"
        "  -i, --input      输入视频\n"
        "  -o, --output     输出视频（留空则只解码+推理，不编码）\n"
        "  -m, --model      RealPLKSR .safetensors 权重（neosr 布局，含 norm.weight）\n\n"
        "推理:\n"
        "  --tile N         tile 宽度（LR 像素）。默认 0 = 整帧一块，宽度就是画面宽：\n"
        "                   激活缓冲每行自带 8 个零列，左右边缘是真零填充，X 方向不需要 overlap；\n"
        "                   计算宽度内部向上取 128 的倍数，多出的列只算不写，任意宽度都行\n"
        "  --tile-h N       tile 高度（默认自动：在 scratch 显存预算内取最少行数）\n"
        "  --overlap N      分块重叠像素（默认 8，= 单个 17x17 层的半径）。自动整帧模式下只作用于 Y；\n"
        "                   X 方向只在显式 --tile 时才用\n"
        "  --norm-groups N  GroupNorm 组数（默认 4）\n"
        "  --gpu N          HIP 设备序号（默认自动选 gfx12xx 独显）\n\n"
        "编码:\n"
        "  --encoder STR    ffmpeg 编码器参数（默认 \"libx265 -crf 18 -preset medium\"）\n"
        "  --pix-fmt FMT    编码像素格式（默认 yuv420p10le）\n\n"
        "逐帧裸数据（接入外部管线）:\n"
        "  --pipe           不碰 ffmpeg：stdin 收定长裸帧，stdout 出定长裸帧（日志全走 stderr）\n"
        "  --size WxH       输入帧尺寸（--pipe 必填）\n"
        "  --fmt FMT        像素格式：rgba16（8B，默认）/ rgba8（4B，常见 RGBA worker 格式）/\n"
        "                   rgba16f（8B）/ rgba32f（16B）/ rgb48（6B，无 alpha）。alpha 逐比特直通，不参与推理\n"
        "                   握手：stderr 首行 [rsr] ready in=WxH out=WxH scale=S fmt=... tile=...\n"
        "  --worker         管线 worker 模式（替代 Python 桥接）：读环境变量自行取帧/推理/缩放/输出。\n"
        "                   SRC/KEEPLIST/SKIP/LIMIT/IN_W/IN_H/OUT_W/OUT_H/INPUT_STDIN/STAT_EVERY/\n"
        "                   FFMPEG/RSR_WEIGHT。INPUT_STDIN=1 时从 stdin 取帧，否则按 KEEPLIST 解码取帧。\n"
        "                   stdin/stdout 传 rgba8 裸帧，进度写 stderr（span: n/total ...）。\n\n"
        "其它:\n"
        "  --frames N       只处理前 N 帧\n"
        "  --start SEC      从第 SEC 秒开始（快速 seek）\n"
        "  --bench N        不出片，用合成帧跑 N 次推理测速\n"
        "  --info           只打印模型/视频信息\n"
        "  -v, --verbose    详细日志\n");
}

Options parseArgs(int argc, char** argv) {
    Options o;
    auto need = [&](int& i, const char* what) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("参数缺失: ") + what);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-i" || a == "--input") o.input = need(i, "-i");
        else if (a == "-o" || a == "--output") o.output = need(i, "-o");
        else if (a == "-m" || a == "--model") o.model = need(i, "-m");
        else if (a == "--tile") o.tile = std::atoi(need(i, "--tile").c_str());
        else if (a == "--tile-h") o.tileH = std::atoi(need(i, "--tile-h").c_str());
        else if (a == "--overlap") o.overlap = std::atoi(need(i, "--overlap").c_str());
        else if (a == "--norm-groups") o.normGroups = std::atoi(need(i, "--norm-groups").c_str());
        else if (a == "--gpu") o.gpu = std::atoi(need(i, "--gpu").c_str());
        else if (a == "--frames") o.frames = std::atoll(need(i, "--frames").c_str());
        else if (a == "--start") o.start = std::atof(need(i, "--start").c_str());
        else if (a == "--bench") o.bench = std::atoi(need(i, "--bench").c_str());
        else if (a == "--encoder") o.encoder = need(i, "--encoder");
        else if (a == "--pix-fmt") o.outPixFmt = need(i, "--pix-fmt");
        else if (a == "--ffmpeg") o.ffmpeg = need(i, "--ffmpeg");
        else if (a == "--ffprobe") o.ffprobe = need(i, "--ffprobe");
        else if (a == "--info") o.info = true;
        else if (a == "--pipe") o.pipe = true;
        else if (a == "--worker") o.worker = true;
        else if (a == "--size") parseSize(need(i, "--size"), o.pipeW, o.pipeH);
        else if (a == "--fmt") {
            o.frameFmtName = need(i, "--fmt");
            o.frameFmt = parseFrameFmt(o.frameFmtName);
        }
        else if (a == "-v" || a == "--verbose") o.verbose = true;
        else if (a == "-h" || a == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("未知参数: " + a);
    }
    return o;
}

ColorCoeff makeCoeff(const VideoInfo& vi) {
    ColorCoeff c{};
    // 色度矩阵系数
    float kr = 0.2126f, kb = 0.0722f;
    const std::string& cs = vi.colorSpace;
    if (cs == "bt470bg" || cs == "smpte170m" || cs == "bt601") {
        kr = 0.299f;
        kb = 0.114f;
    } else if (cs.rfind("bt2020", 0) == 0) {
        kr = 0.2627f;
        kb = 0.0593f;
    }
    c.kr = kr;
    c.kb = kb;

    if (vi.fullRange()) {
        c.yMin = 0.f;
        c.yScale = 1.f / 1023.f;
        c.cMid = 512.f;
        c.cScale = 1.f / 1023.f;
    } else {
        c.yMin = 64.f;
        c.yScale = 1.f / 876.f;
        c.cMid = 512.f;
        c.cScale = 1.f / 896.f;
    }
    return c;
}

std::string fpsString(double fps) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", fps);
    return buf;
}

std::string transferName(const VideoInfo& vi) {
    const std::string& t = vi.colorTrc;
    if (t == "smpte2084" || t == "arib-std-b67" || t == "bt2020-10" || t == "bt2020-12") return t;
    if (t == "iec61966-2-1") return "iec61966-2-1";
    return t.empty() ? "bt709" : t;
}

std::string buildDecodeCmd(const Options& o, const VideoInfo& vi) {
    std::ostringstream os;
    os << quoteArg(o.ffmpeg) << " -v error -nostdin";
    if (o.start > 0) os << " -ss " << fpsString(o.start);
    os << " -i " << quoteArg(o.input) << " -map 0:v:0 -f rawvideo -pix_fmt " << vi.decodePixFmt()
       << " -fps_mode passthrough -";
#ifdef _WIN32
    os << " 2>NUL";
#else
    os << " 2>/dev/null";
#endif
    return os.str();
}

std::string buildEncodeCmd(const Options& o, const VideoInfo& vi, int outW, int outH, const std::string& logFile) {
    std::ostringstream os;
    os << quoteArg(o.ffmpeg) << " -v error -nostdin -y"
       << " -f rawvideo -pix_fmt yuv420p10le -s " << outW << "x" << outH << " -framerate " << fpsString(vi.fps)
       << " -i - -i " << quoteArg(o.input) << " -map 0:v:0";
    if (vi.hasAudio) os << " -map 1:a?";
    if (vi.hasSubs) os << " -map 1:s?";
    os << " -c:v " << o.encoder << " -pix_fmt " << o.outPixFmt << " -color_range "
       << (vi.fullRange() ? "pc" : "tv") << " -colorspace " << vi.colorSpace << " -color_primaries "
       << vi.colorPrimaries << " -color_trc " << transferName(vi);
    if (vi.hasAudio) os << " -c:a copy";
    if (vi.hasSubs) os << " -c:s copy";
    os << " -map_metadata 1 " << quoteArg(o.output);
    if (!logFile.empty()) os << " 2>>" << quoteArg(logFile);
#ifdef _WIN32
    else os << " 2>NUL";
#else
    else os << " 2>/dev/null";
#endif
    return os.str();
}

struct TilePlan {
    int stepX = 0, stepY = 0;
    int nx = 0, ny = 0;
    int tileW = 0, tileH = 0;
    int overlapX = 0, overlapY = 0;
};

// 单块 scratch 的像素预算。每像素 scratch = (4·dim + 2·dim + pdim + 3S²) × 2 B，
// dim=64 / pdim=16 / S=1 时是 798 B，取 900 B 留余量。
// 真正该限制的是显存而不是 L2：早期用「工作集 ≤ 1.5×tileW²」按 64 MB Infinity Cache
// 算，实测那个假设不成立（256×424 慢是因为白算多 18%，不是因为 L2 装不下）。
long tileBudgetPixels() {
    size_t freeB = 0, totalB = 0;
    if (hipMemGetInfo(&freeB, &totalB) != hipSuccess || freeB == 0) return 3L << 20;
    const size_t budget = std::min<size_t>((size_t)4 << 30, (size_t)((double)freeB * 0.35));
    long px = (long)(budget / 900);
    return px < (1L << 20) ? (1L << 20) : px;
}

// tile 宽度就是画面宽：激活缓冲每行自带左右各 kPadCols 个零列（见 src/layout.h），
// 卷积在画面左右边缘读到的是**真零**，所以 X 方向不需要 overlap 边距，也不需要为了
// 凑 128 的倍数把宽度抬上去（计算宽度在模型内部向上取整，多出来的列只算不写）。
// 1080p 因此从 2048 列降到 1920 列，640 宽从 768 降到 640。
//
// 高度同理，现在是 H 本身：卷积窗口读到画面外的行一律按零处理（见 ConvEngine::forwardT 的
// rLo/rHi），所以整帧一块时不需要上下那 overlapY 行边距，tile 就是 W×H，白算归零。
// 只有画面竖着切（ny>1）时才给每个块留 overlap，用来给块内靠近接缝的行提供真实上下文。
TilePlan makeTiling(int W, int H, int tile, int overlap, int forceTileH) {
    TilePlan tp;
    tp.overlapY = overlap;
    tp.overlapX = (tile <= 0) ? 0 : overlap;
    if (tile <= 0) tile = W;
    tp.tileW = tile;
    tp.stepX = tile - 2 * tp.overlapX;
    if (tp.stepX < 16) throw std::runtime_error("tile 太小：需 tile > 2*overlap + 16");
    tp.nx = std::max(1, (W - 2 * tp.overlapX + tp.stepX - 1) / tp.stepX);
    // 兜底：显式 --tile 给成「刚好等于画面宽」时，单块核心不足 W 列，右边会漏掉 2*overlap 列。
    // 这里把 tile 抬到 W+2*overlap，而不是静默丢列。
    if (tp.nx * tp.stepX < W) {
        const int need = W + 2 * tp.overlapX;
        std::fprintf(stderr, "[警告] tile 宽 %d 装不下 %d 宽画面 + 两侧 %d px 边距，右边会丢 %d 列；已改用 %d\n",
                     tile, W, tp.overlapX, W - tp.nx * tp.stepX, need);
        tp.tileW = tile = need;
        tp.stepX = tile - 2 * tp.overlapX;
        tp.nx = std::max(1, (W - 2 * tp.overlapX + tp.stepX - 1) / tp.stepX);
    }

    const int ovYmax = tp.overlapY;
    if (forceTileH > 0) {  // 显式给了高度就照办，不再自作聪明改 overlap
        tp.tileH = forceTileH;
        tp.stepY = forceTileH - 2 * ovYmax;
        if (tp.stepY < 16) throw std::runtime_error("--tile-h 太小");
        // 块数是「核心行数除以步长」，不是「(H-2*overlap)/步长」——后者少算一块，
        // 底部会剩一截没写过（残留上一帧的像素）。矮画面配小 --tile-h 时最容易踩到。
        tp.ny = (H + tp.stepY - 1) / tp.stepY;
        return tp;
    }

    // 在 scratch 预算内取总像素最少的切法（行数越少白算越少）。
    // 纵向 overlap 只在一整块装不下、必须竖着切的时候才有意义（给中间的块提供邻居上下文）；
    // 一块就能装下时 overlap 取 0 —— 卷积对画面外的行本来就按零处理（rLo/rHi），
    // 再算 2*overlap 行白像素纯属浪费。
    const long maxPx = tileBudgetPixels();
    long bestPx = -1;
    const int nyMax = std::max(1, (H + tp.stepX - 1) / tp.stepX);
    for (int ny = 1; ny <= nyMax; ++ny) {
        const int ovY = (ny == 1) ? 0 : ovYmax;
        int stepY = (H + ny - 1) / ny;
        int th = stepY + 2 * ovY;
        if ((long)th * tile > maxPx) continue;
        long px = (long)ny * tp.nx * th * tile;
        if (bestPx < 0 || px < bestPx) {
            bestPx = px;
            tp.ny = ny;
            tp.stepY = stepY;
            tp.tileH = th;
            tp.overlapY = ovY;
        }
    }
    if (bestPx < 0) {  // 画面本来就比一块小
        tp.tileH = H;
        tp.stepY = H;
        tp.ny = 1;
        tp.overlapY = 0;
    }
    tp.ny = (H + tp.stepY - 1) / tp.stepY;
    return tp;
}

}  // namespace

// 默认不要落到核显上：优先 gfx12xx（RDNA4 独显），否则挑显存最大的
static int autoPickGpu() {
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n <= 0) return 0;
    int best = 0;
    long long bestMem = -1;
    for (int i = 0; i < n; ++i) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, i) != hipSuccess) continue;
        if (std::strncmp(p.gcnArchName, "gfx12", 5) == 0) return i;
        if ((long long)p.totalGlobalMem > bestMem) {
            bestMem = (long long)p.totalGlobalMem;
            best = i;
        }
    }
    return best;
}

int main(int argc, char** argv) {
    Options opt;
    try {
        opt = parseArgs(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "参数错误: %s\n\n", e.what());
        usage();
        return 2;
    }
    // worker 模式：从环境变量补齐所有参数（对齐 rsr_rgba.py 契约），stdout 只走裸帧。
    if (opt.worker) {
        opt.pipeW = envInt("IN_W", 0);
        opt.pipeH = envInt("IN_H", 0);
        if (opt.model.empty()) opt.model = envOr("RSR_WEIGHT", "");
        opt.ffmpeg = envOr("FFMPEG", "ffmpeg");
    }
    if (opt.model.empty() && !opt.info) {
        std::fprintf(stderr, "缺少 --model\n\n");
        usage();
        return 2;
    }

    const int dev = (opt.gpu < 0) ? autoPickGpu() : opt.gpu;

    try {
        gpuInit(dev);
        // --pipe / --worker 下 stdout 是数据通道，一个字节的杂音都不能有，设备信息改走 stderr
        if (!opt.pipe && !opt.worker) gpuPrintInfo(dev);

        // ---- 视频 ----
        if (!opt.pipe && !opt.worker && opt.input.empty() && !opt.info && opt.bench <= 0) throw std::runtime_error("缺少 --input");
        VideoInfo vi;
        if (opt.pipe || opt.worker) {
            if (opt.pipeW <= 0 || opt.pipeH <= 0) throw std::runtime_error("worker/--pipe 需要有效尺寸（IN_W/IN_H 或 --size）");
            vi.width = opt.pipeW;
            vi.height = opt.pipeH;
            vi.chromaShift = 1;
            vi.fps = 30.0;
            vi.colorSpace = "bt709";
            vi.colorRange = "tv";
        } else if (!opt.input.empty()) {
            vi = probeVideo(opt.input, opt.ffprobe);
            std::printf("输入 : %dx%d @ %.3f fps, %s, %s/%s, %s 帧\n", vi.width, vi.height, vi.fps,
                        vi.pixFmt.c_str(), vi.colorSpace.c_str(), vi.colorRange.c_str(),
                        vi.nbFrames > 0 ? std::to_string(vi.nbFrames).c_str() : "?");
        }
        // bench 模式且没有输入：用 1080p 合成帧
        if (opt.bench > 0 && opt.input.empty()) {
            vi.width = 1920;
            vi.height = 1080;
            vi.pixFmt = "yuv420p10le";
            vi.chromaShift = 1;
            vi.colorSpace = "bt709";
            vi.colorRange = "tv";
            vi.fps = 30.0;
            std::printf("输入 : 合成 1920x1080 yuv420p10le（bench 模式）\n");
        }

        // 分块要在加载模型之前定下来：scratch 是按 tile 尺寸分配的
        TilePlan tp;
        int tileW = opt.tile > 0 ? opt.tile : 256, tileH = tileW;
        if (!opt.info) {
            tp = makeTiling(vi.width, vi.height, opt.tile, opt.overlap, opt.tileH);
            tileW = tp.tileW;
            tileH = tp.tileH;
        }

        // ---- 模型 ----
        if (opt.model.empty()) return 0;  // 只 --info 看设备
        RealPLKSR model;
        model.load(opt.model, tileH, tileW, opt.normGroups, dev, !opt.pipe && !opt.worker);
        const ModelInfo& mi = model.info();
        if (opt.info) return 0;

        const int W = vi.width, H = vi.height;
        const int outW = W * mi.scale, outH = H * mi.scale;
        if (!opt.pipe && ((outW & 1) || (outH & 1)))
            throw std::runtime_error("输出宽高为奇数，yuv420 无法编码；请先裁成偶数尺寸");
        if (opt.pipe || opt.worker) {
            // stdout 是裸帧数据通道，不打「超分 :」摘要；worker 的摘要已写 stderr
        } else {
            std::printf(
                "超分 : %dx%d -> %dx%d (%dx), tile %dx%d, overlap X%d/Y%d, %dx%d 块（算 %ld 万像素 / 有效 %d 万）\n",
                W, H, outW, outH, mi.scale, tp.tileW, tp.tileH, tp.overlapX, tp.overlapY, tp.nx, tp.ny,
                (long)tp.nx * tp.ny * tp.tileW * tp.tileH / 10000, W * H / 10000);
        }

        // 每个 tile 里哪些行是画面外的填充（贴上下边时各有 overlapY 行）。卷积窗口读到这些行
        // 一律按零处理（= Conv2d 的 zero padding），GroupNorm 的统计也跳过它们。
        auto setRows = [&](int cy) {
            model.setRowRange(std::max(0, tp.overlapY - cy), std::min(tp.tileH, tp.overlapY - cy + H));
        };

        // ---- 设备缓冲 ----
        // 全流程共用模型内部的 stream，保证 kernel / memcpy / 卷积 GEMM 顺序一致
        hipStream_t st = model.stream();

        const size_t yuvInBytes = vi.frameBytes();
        const size_t yuvOutBytes = (size_t)outW * outH * 3;  // yuv420p10le
        DevBuf dYuvIn, dRgbIn, dRgbOut, dYuvOut, dTileIn, dTileOut;
        dYuvIn.alloc(yuvInBytes);
        dRgbIn.alloc((size_t)W * H * 3 * 2);
        dRgbOut.alloc((size_t)outW * outH * 3 * 2);
        dYuvOut.alloc(yuvOutBytes);
        dTileIn.alloc((size_t)tp.tileW * tp.tileH * 3 * 2);
        dTileOut.alloc((size_t)(tp.tileW * mi.scale) * (tp.tileH * mi.scale) * 3 * 2);

        ColorCoeff coeff = makeCoeff(vi);

        uint16_t* yIn = dYuvIn.as<uint16_t>();
        uint16_t* uIn = yIn + (size_t)W * H;
        uint16_t* vIn = uIn + (size_t)(W >> vi.chromaShift) * (H >> vi.chromaShift);
        uint16_t* yOut = dYuvOut.as<uint16_t>();
        uint16_t* uOut = yOut + (size_t)outW * outH;
        uint16_t* vOut = uOut + (size_t)(outW / 2) * (outH / 2);

        // 一帧 RGB（fn16 planar，W×H）-> 输出帧 RGB（fn16 planar，outW×outH）。
        // 文件模式与 --pipe 模式共用这一段，两条路的推理逐比特相同。
        auto inferFrame = [&](const uint16_t* rgbIn, uint16_t* rgbOut) {
            const int TS = mi.scale;
            for (int ty = 0; ty < tp.ny; ++ty) {
                for (int tx = 0; tx < tp.nx; ++tx) {
                    const int coreX = tx * tp.stepX, coreY = ty * tp.stepY;
                    const int coreW = std::min(tp.stepX, W - coreX);
                    const int coreH = std::min(tp.stepY, H - coreY);
                    if (coreW <= 0 || coreH <= 0) continue;

                    kCopyTile(dTileIn.as<uint16_t>(), rgbIn, W, H, coreX - tp.overlapX, coreY - tp.overlapY, tp.tileW,
                              tp.tileH, st);
                    setRows(coreY);
                    model.forward(dTileIn.as<uint16_t>(), dTileOut.as<uint16_t>());
                    kBlit(rgbOut, dTileOut.as<uint16_t>(), outW, outH, tp.tileW * TS, tp.tileH * TS, coreX * TS,
                          coreY * TS, coreW * TS, coreH * TS, tp.overlapX * TS, tp.overlapY * TS, st);
                }
            }
        };

        // ---- 测速模式 ----
        if (opt.bench > 0) {
            std::printf("\n[bench] 合成帧 %dx%d, %d 次迭代...\n", W, H, opt.bench);
            // 造一个有结构的合成帧（纯色无法暴露前向/色彩链路的问题）
            std::vector<uint16_t> synth(yuvInBytes / 2, 512);
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                    synth[(size_t)y * W + x] = (uint16_t)(64 + (x * 876) / (W > 1 ? W - 1 : 1));
            for (int y = 0; y < H / 2; ++y)
                for (int x = 0; x < W / 2; ++x) {
                    synth[(size_t)W * H + (size_t)y * (W / 2) + x] = 512;                 // U
                    synth[(size_t)W * H + (size_t)(H / 2) * (W / 2) + (size_t)y * (W / 2) + x] = 512;  // V
                }
            HIP_OK(hipMemcpyAsync(dYuvIn.p, synth.data(), yuvInBytes, hipMemcpyHostToDevice, st));
            kYuv2Rgb(reinterpret_cast<uint16_t*>(dRgbIn.p), yIn, uIn, vIn, W, H, vi.chromaShift, coeff, st);
            HIP_OK(hipStreamSynchronize(st));

            // 查一下 RGB 输入本身有没有结构
            {
                size_t npx = (size_t)W * H;
                std::vector<uint16_t> chk(npx * 3);
                HIP_OK(hipMemcpy(chk.data(), dRgbIn.p, chk.size() * 2, hipMemcpyDeviceToHost));
                double lo = 1e9, hi = -1e9, sum = 0;
                for (uint16_t hh : chk) {
                    float v = __half2float(*reinterpret_cast<__half*>(&hh));
                    lo = std::min<double>(lo, v);
                    hi = std::max<double>(hi, v);
                    sum += v;
                }
                std::printf("[check] RGB 输入范围 [%.4f, %.4f], 均值 %.4f\n", lo, hi, sum / (double)chk.size());
            }

            // 预热（含 rocBLAS/Tensile 的 kernel 选择）
            for (int ty = 0; ty < tp.ny; ++ty)
                for (int tx = 0; tx < tp.nx; ++tx) {
                    int cx = tx * tp.stepX, cy = ty * tp.stepY;
                    kCopyTile(dTileIn.as<uint16_t>(), dRgbIn.as<uint16_t>(), W, H, cx - tp.overlapX, cy - tp.overlapY,
                              tp.tileW, tp.tileH, st);
                    setRows(cy);
                    model.forward(dTileIn.as<uint16_t>(), dTileOut.as<uint16_t>());
                }
            HIP_OK(hipStreamSynchronize(st));

            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < opt.bench; ++it) {
                for (int ty = 0; ty < tp.ny; ++ty)
                    for (int tx = 0; tx < tp.nx; ++tx) {
                        int cx = tx * tp.stepX, cy = ty * tp.stepY;
                        kCopyTile(dTileIn.as<uint16_t>(), dRgbIn.as<uint16_t>(), W, H, cx - tp.overlapX,
                                  cy - tp.overlapY, tp.tileW, tp.tileH, st);
                        setRows(cy);
                        model.forward(dTileIn.as<uint16_t>(), dTileOut.as<uint16_t>());
                    }
            }
            HIP_OK(hipStreamSynchronize(st));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
                        opt.bench;
            std::printf("[bench] %.1f ms/帧  = %.3f fps\n", ms, 1000.0 / ms);

            // 输出统计，便于发现 NaN / 全黑
            std::vector<uint16_t> probe((size_t)(tp.tileW * mi.scale) * (tp.tileH * mi.scale) * 3);
            HIP_OK(hipMemcpy(probe.data(), dTileOut.p, probe.size() * 2, hipMemcpyDeviceToHost));
            double mn = 1e9, mx = -1e9, sum = 0;
            for (uint16_t h : probe) {
                float v = __half2float(*reinterpret_cast<__half*>(&h));
                mn = std::min<double>(mn, v);
                mx = std::max<double>(mx, v);
                sum += v;
            }
            std::printf("[check] 末块输出范围 [%.4f, %.4f], 均值 %.4f（1x 去块模型应接近输入）\n", mn, mx,
                        sum / (double)probe.size());
            return 0;
        }

        // ---- worker 模式：替代 Python 桥接 rsr_rgba.py ----
        // 自己按 KEEPLIST（after/off）/ stdin（before）取帧，推理后写 stdout rgba8 裸帧。
        // 环境变量契约与 rsr_rgba.py 完全一致；进度写 stderr（span: n/total ...）。
        if (opt.worker) {
            setBinaryStdio();
            const int reqW = envInt("OUT_W", outW), reqH = envInt("OUT_H", outH);
            const int skip = envInt("SKIP", 0), limit = envInt("LIMIT", 0);
            const int every = envInt("STAT_EVERY", 50);
            const bool streamIn = envInt("INPUT_STDIN", 0) != 0;
            const bool needScale = (reqW != outW || reqH != outH);

            const size_t inBytes = (size_t)4 * W * H;              // rgba8 输入
            const size_t natBytes = (size_t)4 * outW * outH;       // 模型原生 2x 输出
            const size_t dstBytes = (size_t)4 * reqW * reqH;       // 下游期望输出

            std::fprintf(stderr, "rsr: C++/HIP worker %dx%d -> %dx%d scale=%d fmt=rgba8\n",
                         W, H, reqW, reqH, mi.scale);
            std::fflush(stderr);

            DevBuf dFrameIn, dFrameOut;
            dFrameIn.alloc(inBytes);
            dFrameOut.alloc(natBytes);
            std::vector<uint8_t> hostIn(inBytes), hostNat(natBytes), hostDst(needScale ? dstBytes : 0);

            // KEEPLIST -> 保留的源帧号集合（非流模式）
            std::unordered_set<int> keepSet;
            int maxKeep = -1;
            PipeProcess dec;
            if (!streamIn) {
                const std::string keepPath = envOr("KEEPLIST", "");
                if (keepPath.empty()) throw std::runtime_error("worker: 缺少 KEEPLIST（非 stdin 模式）");
                FILE* kf = std::fopen(keepPath.c_str(), "r");
                if (!kf) throw std::runtime_error("worker: 打不开 KEEPLIST: " + keepPath);
                std::vector<int> keep;
                long long v;
                while (std::fscanf(kf, "%lld", &v) == 1) {
                    if (v >= 0 && v <= 2147483647LL) keep.push_back((int)v);
                }
                std::fclose(kf);
                if (skip > 0 && skip < (int)keep.size())
                    keep.erase(keep.begin(), keep.begin() + std::min(skip, (int)keep.size()));
                if (limit > 0 && (int)keep.size() > limit) keep.resize(limit);
                if (keep.empty()) {
                    std::fprintf(stderr, "span: done 0 frames (keep 为空)\n");
                    return 0;
                }
                for (int k : keep) keepSet.insert(k);
                maxKeep = keep.back();
                const std::string src = envOr("SRC", "");
                if (src.empty()) throw std::runtime_error("worker: 缺少 SRC");
                // 只解到 keep 的最大帧号就收尾，避免解码整片；-frames:v 让 ffmpeg 自然 EOF，
                // _pclose 不会因下游提前停止而死锁。
                std::string cmd = quoteArg(opt.ffmpeg) + " -v error -nostdin -i " + quoteArg(src) +
                                  " -an -fps_mode passthrough -frames:v " + std::to_string(maxKeep + 1) +
                                  " -f rawvideo -pix_fmt rgba -";
                if (!dec.openRead(cmd)) throw std::runtime_error("worker: 启动 ffmpeg 解码失败: " + cmd);
            }

            const int total = streamIn ? (limit > 0 ? limit : 0) : (int)keepSet.size();
            long long frame = 0;
            auto tStart = std::chrono::steady_clock::now();
            // 流模式读到 EOF 或 LIMIT；非流模式读到 keep 最大帧号。
            for (long long k = 0; ; ++k) {
                if (streamIn && limit > 0 && frame >= limit) break;
                if (!streamIn && k > maxKeep) break;

                size_t got;
                if (streamIn) got = readFullStdin(hostIn.data(), inBytes);
                else {
                    got = dec.readFull(hostIn.data(), inBytes);
                    if (!keepSet.count((int)k)) {  // 读到的帧不保留：跳过推理
                        if (got < inBytes) break;
                        continue;
                    }
                }
                if (got == 0) break;
                if (got < inBytes) {  // 半帧：丢弃
                    std::fprintf(stderr, "[rsr] worker 末帧不完整（%zu/%zu 字节），已丢弃\n", got, inBytes);
                    break;
                }

                HIP_OK(hipMemcpyAsync(dFrameIn.p, hostIn.data(), inBytes, hipMemcpyHostToDevice, st));
                kRawToPlanar3(dRgbIn.as<uint16_t>(), dFrameIn.p, W, H, FMT_RGBA8, st);
                inferFrame(dRgbIn.as<uint16_t>(), dRgbOut.as<uint16_t>());
                // alpha 直接引用原始输入帧，逐比特直通
                kPlanarToRaw(dFrameOut.p, dRgbOut.as<uint16_t>(), dFrameIn.p, W, H, mi.scale, FMT_RGBA8, st);
                HIP_OK(hipMemcpyAsync(hostNat.data(), dFrameOut.p, natBytes, hipMemcpyDeviceToHost, st));
                HIP_OK(hipStreamSynchronize(st));

                const uint8_t* outPtr = hostNat.data();
                size_t outLen = natBytes;
                if (needScale) {
                    resizeRgbaLanczos4(hostNat.data(), outW, outH, hostDst.data(), reqW, reqH);
                    outPtr = hostDst.data();
                    outLen = dstBytes;
                }
                if (!writeFullStdout(outPtr, outLen)) throw std::runtime_error("worker: 写 stdout 失败（下游断开）");

                ++frame;
                if (every > 0 && frame % every == 0) {
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
                    double ms = 1000.0 * el / (double)frame;
                    if (total > 0) {
                        double eta = (total - frame) * el / (double)frame / 60.0;
                        std::fprintf(stderr, "span: %lld/%d  %.1f ms/frame  eta %.1f min\n",
                                     frame, total, ms, eta);
                    } else {
                        std::fprintf(stderr, "span: %lld  %.1f ms/frame\n", frame, ms);
                    }
                    std::fflush(stderr);
                }
            }
            if (!streamIn) dec.close();
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
            std::fprintf(stderr, "span: done %lld frames in %.1fs (%.1f ms/frame)\n",
                         frame, el, frame > 0 ? el * 1000.0 / (double)frame : 0.0);
            std::fflush(stderr);
            return 0;
        }

        // ---- 逐帧裸数据模式（--pipe）----
        // 契约：stdin 一帧进、stdout 一帧出，定长裸数据，无头无尾、无时间戳。
        // 日志一律走 stderr；stdout 在握手之后只有像素字节，可以放心接二进制管道。
        if (opt.pipe) {
            setBinaryStdio();
            const int bpp = frameFmtBytes(opt.frameFmt);
            const size_t inBytes = (size_t)bpp * (size_t)W * H;
            const size_t outBytes = (size_t)bpp * (size_t)outW * outH;

            // 握手行：调用方读完这一行就知道该按什么尺寸分发帧、该给多少字节
            std::fprintf(stderr, "[rsr] ready in=%dx%d out=%dx%d scale=%d fmt=%s tile=%dx%d\n", W, H, outW, outH,
                         mi.scale, opt.frameFmtName.c_str(), tp.tileW, tp.tileH);
            std::fflush(stderr);

            DevBuf dFrameIn, dFrameOut;
            dFrameIn.alloc(inBytes);
            dFrameOut.alloc(outBytes);
            std::vector<uint8_t> hostIn(inBytes), hostOut(outBytes);

            long long frame = 0;
            auto tStart = std::chrono::steady_clock::now();
            for (;;) {
                if (opt.frames > 0 && frame >= opt.frames) break;
                const size_t got = readFullStdin(hostIn.data(), inBytes);
                if (got == 0) break;  // 干净 EOF
                if (got < inBytes) {  // 半个帧：上游中途关闭，这一帧没法用，丢掉
                    std::fprintf(stderr, "[rsr] 末帧不完整（%zu/%zu 字节），已丢弃\n", got, inBytes);
                    break;
                }

                HIP_OK(hipMemcpyAsync(dFrameIn.p, hostIn.data(), inBytes, hipMemcpyHostToDevice, st));
                kRawToPlanar3(dRgbIn.as<uint16_t>(), dFrameIn.p, W, H, opt.frameFmt, st);
                inferFrame(dRgbIn.as<uint16_t>(), dRgbOut.as<uint16_t>());
                // alpha 直接引用 dFrameIn（原始输入帧），不经过 fp16
                kPlanarToRaw(dFrameOut.p, dRgbOut.as<uint16_t>(), dFrameIn.p, W, H, mi.scale, opt.frameFmt, st);
                HIP_OK(hipMemcpyAsync(hostOut.data(), dFrameOut.p, outBytes, hipMemcpyDeviceToHost, st));
                HIP_OK(hipStreamSynchronize(st));

                if (!writeFullStdout(hostOut.data(), outBytes)) throw std::runtime_error("写 stdout 失败（下游断开）");
                ++frame;
                if (frame % 50 == 0) {
                    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
                    std::fprintf(stderr, "[rsr] %lld 帧, %.2f s/帧, %.2f fps\n", frame, el / (double)frame,
                                 (double)frame / el);
                }
            }
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
            std::fprintf(stderr, "[rsr] 完成 %lld 帧, %.1f s, 平均 %.2f ms/帧\n", frame, el,
                         frame > 0 ? el * 1000.0 / (double)frame : 0.0);
            return 0;
        }

        // ---- 打开管道 ----
        std::string logFile = "rsr_ffmpeg.log";
        PipeProcess dec;
        if (!dec.openRead(buildDecodeCmd(opt, vi))) throw std::runtime_error("启动解码器失败");

        PipeProcess enc;
        bool doEncode = !opt.output.empty();
        if (doEncode) {
            std::string ec = buildEncodeCmd(opt, vi, outW, outH, logFile);
            if (opt.verbose) std::printf("编码命令: %s\n", ec.c_str());
            if (!enc.openWrite(ec)) throw std::runtime_error("启动编码器失败");
        }

        std::vector<uint8_t> hostIn(yuvInBytes);
        std::vector<uint8_t> hostOut(doEncode ? yuvOutBytes : 0);

        long long total = vi.nbFrames > 0 ? vi.nbFrames : 0;
        if (opt.frames > 0 && (total <= 0 || opt.frames < total)) total = opt.frames;

        auto tStart = std::chrono::steady_clock::now();
        long long frame = 0;

        for (;;) {
            if (opt.frames > 0 && frame >= opt.frames) break;
            size_t got = dec.readFull(hostIn.data(), yuvInBytes);
            if (got < yuvInBytes) break;  // 流结束

            HIP_OK(hipMemcpyAsync(dYuvIn.p, hostIn.data(), yuvInBytes, hipMemcpyHostToDevice, st));
            kYuv2Rgb(reinterpret_cast<uint16_t*>(dRgbIn.p), yIn, uIn, vIn, W, H, vi.chromaShift, coeff, st);

            const uint16_t* rgbIn = dRgbIn.as<uint16_t>();
            uint16_t* rgbOut = dRgbOut.as<uint16_t>();
            inferFrame(rgbIn, rgbOut);

            kRgb2Yuv(yOut, uOut, vOut, rgbOut, outW, outH, coeff, st);

            if (getenv("RSR_DBG")) {
                HIP_OK(hipStreamSynchronize(st));
                dbgStatsH(rgbOut, 3L * outW * outH, "rgbOut", st);
                dbgStatsH(reinterpret_cast<const uint16_t*>(dTileOut.p), 3L * tp.tileW * tp.tileH, "last tile", st);
                dbgStatsU(reinterpret_cast<const uint16_t*>(yOut), (long)outW * outH, "Y", st);
                dbgStatsU(reinterpret_cast<const uint16_t*>(uOut), (long)(outW / 2) * (outH / 2), "U", st);
                dbgStatsU(reinterpret_cast<const uint16_t*>(vOut), (long)(outW / 2) * (outH / 2), "V", st);
            }

            if (doEncode) {
                HIP_OK(hipMemcpyAsync(hostOut.data(), dYuvOut.p, yuvOutBytes, hipMemcpyDeviceToHost, st));
                HIP_OK(hipStreamSynchronize(st));
                if (!enc.writeFull(hostOut.data(), yuvOutBytes)) throw std::runtime_error("写入编码器失败（管道断开）");
            } else {
                HIP_OK(hipStreamSynchronize(st));
            }

            ++frame;
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
            double perFrame = el / (double)frame;
            if (total > 0) {
                double eta = perFrame * (double)(total - frame);
                std::printf("\r[%lld/%lld] %.2f s/帧  %.2f fps  ETA %02d:%02d:%02d   ", frame, total, perFrame,
                            1.0 / perFrame, (int)(eta / 3600), (int)((long long)eta % 3600 / 60), (int)((long long)eta % 60));
            } else {
                std::printf("\r[%lld] %.2f s/帧  %.2f fps   ", frame, perFrame, 1.0 / perFrame);
            }
            std::fflush(stdout);
        }
        std::printf("\n");

        int decRc = dec.close();
        int encRc = doEncode ? enc.close() : 0;
        if (doEncode && encRc != 0) {
            std::fprintf(stderr, "编码器退出码 %d，详见 %s\n", encRc, logFile.c_str());
            return 1;
        }
        (void)decRc;

        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        std::printf("完成: %lld 帧, %.1f s, 平均 %.2f s/帧\n", frame, el, frame > 0 ? el / (double)frame : 0.0);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\n[错误] %s\n", e.what());
        return 1;
    }
}
