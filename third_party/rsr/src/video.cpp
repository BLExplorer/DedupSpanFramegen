#include "video.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.h"

std::string quoteArg(const std::string& s) {
    bool need = s.empty();
    for (char c : s) {
        if (c == ' ' || c == '\t' || c == '"' || c == '&' || c == '|' || c == '<' || c == '>' || c == '(' ||
            c == ')' || c == '^') {
            need = true;
            break;
        }
    }
    if (!need) return s;
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}

bool VideoInfo::fullRange() const { return colorRange == "pc" || colorRange == "full" || colorRange == "jpeg"; }

std::string VideoInfo::decodePixFmt() const { return chromaShift == 1 ? "yuv420p10le" : "yuv444p10le"; }

size_t VideoInfo::frameBytes() const {
    size_t px = (size_t)width * height;
    if (chromaShift == 1) return px * 3 / 2 * 2;  // Y + U + V，10bit 每样本 2 字节
    return px * 3 * 2;
}

std::string runCapture(const std::string& cmd) {
    PipeProcess p;
    if (!p.openRead(cmd)) throw std::runtime_error("无法启动命令: " + cmd);
    std::string out;
    char buf[8192];
    for (;;) {
        size_t n = p.readFull(buf, sizeof(buf));
        if (n == 0) break;
        out.append(buf, n);
    }
    p.close();
    return out;
}

VideoInfo probeVideo(const std::string& path, const std::string& ffprobeExe) {
    std::string cmd = quoteArg(ffprobeExe) +
                      " -v error -show_entries stream=index,codec_type,width,height,r_frame_rate,avg_frame_rate,pix_fmt,"
                      "color_space,color_range,color_primaries,color_transfer,nb_frames -show_entries format=duration "
                      "-of json " +
                      quoteArg(path);
#ifdef _WIN32
    cmd += " 2>NUL";
#else
    cmd += " 2>/dev/null";
#endif
    std::string js = runCapture(cmd);
    if (js.empty()) throw std::runtime_error("ffprobe 没有输出，检查文件路径或 ffprobe 是否在 PATH");

    mnjson::Value root = mnjson::parse(js);
    const mnjson::Value* streams = root.get("streams");
    if (!streams || streams->arr.empty()) throw std::runtime_error("ffprobe: 没有流信息");

    VideoInfo vi;
    bool gotVideo = false;
    for (const mnjson::Value& s : streams->arr) {
        const mnjson::Value* ct = s.get("codec_type");
        std::string type = ct ? ct->asStr() : "";
        if (type == "audio") vi.hasAudio = true;
        if (type == "subtitle") vi.hasSubs = true;
        if (type != "video" || gotVideo) continue;

        auto num = [&](const char* k) -> double {
            const mnjson::Value* v = s.get(k);
            return v ? v->asNum() : 0.0;
        };
        auto str = [&](const char* k, const char* def) -> std::string {
            const mnjson::Value* v = s.get(k);
            std::string r = v ? v->asStr() : "";
            return r.empty() ? def : r;
        };

        vi.width = (int)num("width");
        vi.height = (int)num("height");
        vi.pixFmt = str("pix_fmt", "yuv420p");
        vi.colorSpace = str("color_space", "bt709");
        vi.colorRange = str("color_range", "tv");
        vi.colorPrimaries = str("color_primaries", "bt709");
        vi.colorTrc = str("color_transfer", "bt709");

        // 帧率：优先 r_frame_rate
        std::string rf = str("r_frame_rate", "0/0");
        auto parseFrac = [](const std::string& f) -> double {
            size_t slash = f.find('/');
            if (slash == std::string::npos) return std::atof(f.c_str());
            double a = std::atof(f.substr(0, slash).c_str());
            double b = std::atof(f.substr(slash + 1).c_str());
            return b > 0 ? a / b : 0.0;
        };
        vi.fps = parseFrac(rf);
        if (vi.fps <= 0) vi.fps = parseFrac(str("avg_frame_rate", "0/0"));

        if (s.get("nb_frames")) vi.nbFrames = s.get("nb_frames")->asInt();
        gotVideo = true;
    }
    if (!gotVideo) throw std::runtime_error("ffprobe: 没有视频流");

    const mnjson::Value* fmt = root.get("format");
    if (fmt && fmt->get("duration")) vi.duration = fmt->get("duration")->asNum();
    if (vi.nbFrames <= 0 && vi.duration > 0 && vi.fps > 0)
        vi.nbFrames = (long long)(vi.duration * vi.fps + 0.5);

    // 色度抽样判定
    if (vi.pixFmt.find("420") != std::string::npos) vi.chromaShift = 1;
    else vi.chromaShift = 0;  // 422 / 444 / 其他一律按 444 处理

    if (vi.width <= 0 || vi.height <= 0) throw std::runtime_error("ffprobe: 分辨率异常");
    if (vi.fps <= 0) vi.fps = 25.0;
    return vi;
}

PipeProcess::~PipeProcess() {
    if (f_) close();
}

bool PipeProcess::openRead(const std::string& cmd) {
#ifdef _WIN32
    f_ = _popen(cmd.c_str(), "rb");
#else
    f_ = popen(cmd.c_str(), "r");
#endif
    writing_ = false;
    return f_ != nullptr;
}

bool PipeProcess::openWrite(const std::string& cmd) {
#ifdef _WIN32
    f_ = _popen(cmd.c_str(), "wb");
#else
    f_ = popen(cmd.c_str(), "w");
#endif
    writing_ = true;
    return f_ != nullptr;
}

size_t PipeProcess::readFull(void* dst, size_t n) {
    if (!f_) return 0;
    size_t got = 0;
    uint8_t* p = (uint8_t*)dst;
    while (got < n) {
        size_t r = std::fread(p + got, 1, n - got, f_);
        if (r == 0) break;
        got += r;
    }
    return got;
}

bool PipeProcess::writeFull(const void* src, size_t n) {
    if (!f_) return false;
    const uint8_t* p = (const uint8_t*)src;
    size_t done = 0;
    while (done < n) {
        size_t w = std::fwrite(p + done, 1, n - done, f_);
        if (w == 0) return false;
        done += w;
    }
    return true;
}

int PipeProcess::close() {
    if (!f_) return -1;
    int rc;
#ifdef _WIN32
    rc = _pclose(f_);
#else
    rc = pclose(f_);
#endif
    f_ = nullptr;
    return rc;
}
