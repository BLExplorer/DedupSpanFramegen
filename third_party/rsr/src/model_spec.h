// 结构与权重清单（纯 CPU，不依赖 HIP，便于离线校验）
#pragma once

#include <string>
#include <vector>

class SafeTensors;

// 从权重自动探测出的结构参数（RealPLKSR / PLKSR 家族）
struct ModelInfo {
    int dim = 64;       // 特征通道
    int blocks = 28;    // PLKBlock 数量
    int ksize = 17;     // 大核尺寸
    int pdim = 16;      // 大核作用的通道数（split_ratio * dim）
    int scale = 4;      // 放大倍数
    int groups = 4;     // GroupNorm 组数
};

// 只靠张量名/形状推断；遇到 DySample 或 ONNX 折过的权重会抛出明确异常
ModelInfo detectModel(const SafeTensors& st, int normGroups);

struct WeightSpec {
    std::string name;
    std::vector<long long> shape;
};

// 该结构下必须具备的全部权重（neosr 命名）
std::vector<WeightSpec> requiredWeights(const ModelInfo& mi, int lastConvIndex);
