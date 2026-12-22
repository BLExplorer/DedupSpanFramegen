#include "safetensors.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "json.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

uint16_t f32_to_f16_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;

    if (((x >> 23) & 0xFF) == 0xFF) {  // inf / nan
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    if (exp >= 0x1F) return (uint16_t)(sign | 0x7C00u);  // overflow -> inf
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;  // underflow -> 0
        mant |= 0x800000u;
        int shift = 14 - exp;  // exp<=0
        uint32_t m = mant >> shift;
        // round to nearest even
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return (uint16_t)(sign | m);
    }
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    uint16_t out = (uint16_t)(sign | ((uint32_t)exp << 10) | m);
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) ++out;  // 进位可能进到指数，位运算天然正确
    return out;
}

SafeTensors::SafeTensors(const std::string& path) {
#ifdef _WIN32
    HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) throw std::runtime_error("无法打开模型文件: " + path);
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(hFile, &sz)) { CloseHandle(hFile); throw std::runtime_error("GetFileSizeEx 失败"); }
    fileSize_ = (size_t)sz.QuadPart;
    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(hFile);
    if (!hMap) throw std::runtime_error("CreateFileMapping 失败: " + path);
    map_ = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMap);
    if (!map_) throw std::runtime_error("MapViewOfFile 失败: " + path);
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("无法打开模型文件: " + path);
    struct stat st{};
    if (fstat(fd, &st) != 0) { ::close(fd); throw std::runtime_error("fstat 失败"); }
    fileSize_ = (size_t)st.st_size;
    map_ = mmap(nullptr, fileSize_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map_ == MAP_FAILED) { map_ = nullptr; throw std::runtime_error("mmap 失败: " + path); }
#endif

    if (fileSize_ < 10) throw std::runtime_error("文件太小，不是 safetensors");

    const uint8_t* base = reinterpret_cast<const uint8_t*>(map_);
    uint64_t headerLen = 0;
    std::memcpy(&headerLen, base, 8);
    if (headerLen == 0 || headerLen > fileSize_ - 8) throw std::runtime_error("safetensors header 长度异常");

    std::string header(reinterpret_cast<const char*>(base + 8), (size_t)headerLen);
    data_ = base + 8 + (size_t)headerLen;
    const size_t dataSize = fileSize_ - 8 - (size_t)headerLen;

    mnjson::Value root = mnjson::parse(header);
    if (root.type != mnjson::Value::Object) throw std::runtime_error("safetensors header 不是 JSON 对象");

    // 探测统一前缀（"module." / "model." ...）
    std::vector<std::string> rawKeys;
    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        rawKeys.push_back(kv.first);
    }
    const char* kKnownPrefixes[] = {"module.", "model.", "net.", "params.", "state_dict.", "model_ema."};
    for (const char* pfx : kKnownPrefixes) {
        size_t plen = std::strlen(pfx);
        bool all = !rawKeys.empty();
        for (const auto& k : rawKeys) {
            if (k.size() <= plen || k.compare(0, plen, pfx) != 0) { all = false; break; }
        }
        if (all) { prefix_ = pfx; break; }
    }

    for (const auto& kv : root.obj) {
        if (kv.first == "__metadata__") continue;
        const mnjson::Value& v = kv.second;
        if (v.type != mnjson::Value::Object) continue;

        StTensor t;
        t.dtype = v.at("dtype").asStr();
        const mnjson::Value& shape = v.at("shape");
        for (const auto& d : shape.arr) t.shape.push_back(d.asInt());
        const mnjson::Value& off = v.at("data_offsets");
        if (off.arr.size() != 2) throw std::runtime_error("data_offsets 异常: " + kv.first);
        t.begin = (size_t)off.arr[0].asInt();
        t.end = (size_t)off.arr[1].asInt();
        if (t.end > dataSize) {
            throw std::runtime_error("safetensors 文件不完整（张量 " + kv.first + " 越界，可能下载中断）");
        }

        std::string name = kv.first;
        if (!prefix_.empty()) name = name.substr(prefix_.size());
        tensors_.emplace(std::move(name), std::move(t));
    }
}

SafeTensors::~SafeTensors() {
#ifdef _WIN32
    if (map_) UnmapViewOfFile(map_);
#else
    if (map_) munmap(map_, fileSize_);
#endif
}

const StTensor* SafeTensors::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

const StTensor& SafeTensors::require(const std::string& name) const {
    const StTensor* t = find(name);
    if (!t) throw std::runtime_error("模型缺少张量: " + name);
    return *t;
}

std::vector<std::string> SafeTensors::names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& kv : tensors_) out.push_back(kv.first);
    return out;
}

const StTensor* SafeTensors::findAny(const std::string& suffix) const {
    if (const StTensor* t = find(suffix)) return t;
    for (const auto& kv : tensors_) {
        const std::string& k = kv.first;
        if (k.size() > suffix.size() && k.compare(k.size() - suffix.size(), suffix.size(), suffix) == 0 &&
            k[k.size() - suffix.size() - 1] == '.') {
            return &kv.second;
        }
    }
    return nullptr;
}

std::vector<uint16_t> SafeTensors::toHalf(const std::string& name) const {
    const StTensor& t = require(name);
    const uint8_t* p = data_ + t.begin;
    size_t n = (size_t)t.numel();
    std::vector<uint16_t> out(n);

    if (t.dtype == "F16") {
        if (t.end - t.begin != n * 2) throw std::runtime_error("F16 张量字节数不匹配: " + name);
        std::memcpy(out.data(), p, n * 2);
    } else if (t.dtype == "F32") {
        if (t.end - t.begin != n * 4) throw std::runtime_error("F32 张量字节数不匹配: " + name);
        const float* f = reinterpret_cast<const float*>(p);
        for (size_t i = 0; i < n; ++i) out[i] = f32_to_f16_bits(f[i]);
    } else if (t.dtype == "BF16") {
        if (t.end - t.begin != n * 2) throw std::runtime_error("BF16 张量字节数不匹配: " + name);
        const uint16_t* b = reinterpret_cast<const uint16_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)b[i] << 16;
            float f;
            std::memcpy(&f, &u, 4);
            out[i] = f32_to_f16_bits(f);
        }
    } else {
        throw std::runtime_error("不支持的 dtype '" + t.dtype + "' (张量 " + name + ")");
    }
    return out;
}
