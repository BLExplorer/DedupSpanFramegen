#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

#include "model_spec.h"

class RealPLKSR {
public:
    RealPLKSR();
    ~RealPLKSR();

    RealPLKSR(const RealPLKSR&) = delete;
    RealPLKSR& operator=(const RealPLKSR&) = delete;

    // 载入 .safetensors；tileH/tileW 为本管线固定使用的 tile 尺寸（决定了所有卷积方案的形状）
    void load(const std::string& path, int tileH, int tileW, int normGroups, int deviceIndex, bool verbose);

    // 声明 tile 内哪些行属于画面真实内容：[rLo, rHi)。窗口读到这之外的行一律按零处理，
    // 等价于 Conv2d 的 zero padding —— 整帧一块时就是上下那 overlapY 行；
    // 分块时只有贴上下边的块需要收窄，中间的块传 0 / tileH（整块都是真实内容）。
    // GroupNorm 的统计也只覆盖这个范围（填充行不是像素，算进均值方差会把归一化拉偏）。
    // 每次 forward() 前调用即可；默认 0 / tileH。
    void setRowRange(int rLo, int rHi);

    const ModelInfo& info() const;

    // dIn: [3, tileH, tileW] fp16 RGB ∈ [0,1]
    // dOut: [3, tileH*scale, tileW*scale] fp16
    void forward(const uint16_t* dIn, uint16_t* dOut);

    // 模型内部使用的 HIP stream；管线里所有前处理/后处理都跑在同一个 stream 上，避免跨流不同步
    hipStream_t stream() const;

    size_t workspaceBytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
