// 视频 I/O：ffprobe 取元数据 + 通过管道与 ffmpeg 进程做裸帧收发。
// 这样整个管线不依赖 FFmpeg 开发库（不需要 include/lib），只要 PATH 里有 ffmpeg/ffprobe。
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

struct VideoInfo {
    int width = 0, height = 0;
    double fps = 0.0;
    std::string pixFmt;
    int chromaShift = 1;  // 1 = 4:2:0, 0 = 4:4:4（4:2:2 源会先解成 4:4:4）
    std::string colorSpace = "bt709";
    std::string colorRange = "tv";
    std::string colorPrimaries = "bt709";
    std::string colorTrc = "bt709";
    long long nbFrames = -1;
    double duration = 0.0;
    bool hasAudio = false;
    bool hasSubs = false;

    bool fullRange() const;
    std::string decodePixFmt() const;  // 统一解成 10bit
    size_t frameBytes() const;         // 解码后单帧字节数
};

VideoInfo probeVideo(const std::string& path, const std::string& ffprobeExe);

// 子进程管道（Windows 下走 _popen，POSIX 下走 popen；二进制安全）
class PipeProcess {
public:
    ~PipeProcess();

    bool openRead(const std::string& cmd);
    bool openWrite(const std::string& cmd);

    size_t readFull(void* dst, size_t n);
    bool writeFull(const void* src, size_t n);
    int close();

private:
    FILE* f_ = nullptr;
    bool writing_ = false;
};

std::string quoteArg(const std::string& s);
std::string runCapture(const std::string& cmd);
