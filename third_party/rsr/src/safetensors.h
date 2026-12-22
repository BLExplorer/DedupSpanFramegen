// .safetensors 读取器（mmap，无 PyTorch 依赖）。
// 支持 F32 / F16 / BF16 权重，统一转成 fp16 位模式（uint16_t）。
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct StTensor {
    std::string dtype;
    std::vector<long long> shape;
    size_t begin = 0;  // 相对数据区起始的字节偏移
    size_t end = 0;

    long long numel() const {
        long long n = 1;
        for (long long d : shape) n *= d;
        return n;
    }
    int dim(size_t i) const { return (i < shape.size()) ? (int)shape[i] : 0; }
};

class SafeTensors {
public:
    explicit SafeTensors(const std::string& path);
    ~SafeTensors();

    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;

    const StTensor* find(const std::string& name) const;
    const StTensor& require(const std::string& name) const;

    std::vector<std::string> names() const;

    // 权重被 "module." / "model." 之类前缀包过时，用去掉前缀的名字再查一次
    const StTensor* findAny(const std::string& suffix) const;

    // 转成 fp16 位模式。调用方负责按 shape 解释内存布局（PyTorch OIHW）。
    std::vector<uint16_t> toHalf(const std::string& name) const;

    bool has(const std::string& name) const { return find(name) != nullptr; }

private:
    void* map_ = nullptr;
    size_t fileSize_ = 0;
    const uint8_t* data_ = nullptr;
    std::unordered_map<std::string, StTensor> tensors_;
    std::string prefix_;  // 被剥掉的前缀（"module." 等），仅用于诊断输出
};

// fp32 -> fp16 位模式（RN），CPU 侧，不依赖 HIP。
uint16_t f32_to_f16_bits(float v);
