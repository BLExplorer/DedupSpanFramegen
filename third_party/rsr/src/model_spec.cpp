#include "model_spec.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "safetensors.h"

namespace {

std::string shapeStr(const StTensor& t) {
    std::string s;
    for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? "x" : "") + std::to_string(t.shape[i]);
    return s;
}

}  // namespace

ModelInfo detectModel(const SafeTensors& st, int normGroups) {
    // 找 "feats.<n>.weight" 形式的最大 n —— 最后一个 3x3 输出卷积
    int maxConvIdx = -1;
    for (const std::string& n : st.names()) {
        if (n.rfind("feats.", 0) != 0 || n.size() < 8) continue;
        if (n.compare(n.size() - 7, 7, ".weight") != 0) continue;
        std::string mid = n.substr(6, n.size() - 6 - 7);
        if (mid.empty() || mid.find('.') != std::string::npos) continue;
        if (mid[0] < '0' || mid[0] > '9') continue;
        maxConvIdx = std::max(maxConvIdx, std::atoi(mid.c_str()));
    }
    if (maxConvIdx < 3) throw std::runtime_error("看起来不是 RealPLKSR 权重（找不到 feats.*.weight）");

    for (const std::string& n : st.names()) {
        if (n.find("to_img") != std::string::npos) {
            throw std::runtime_error("该权重使用 DySample 上采样，本管线只支持 PixelShuffle 变体");
        }
    }

    const StTensor& first = st.require("feats.0.weight");
    const StTensor& last = st.require("feats." + std::to_string(maxConvIdx) + ".weight");
    if (first.shape.size() != 4 || last.shape.size() != 4) throw std::runtime_error("feats.0 / 末层 不是 4 维卷积权重");

    ModelInfo mi;
    mi.dim = (int)first.shape[0];
    mi.blocks = maxConvIdx - 2;
    long long outCh = last.shape[0];
    if (outCh % 3 != 0) throw std::runtime_error("末层输出通道数不是 3 的倍数");
    int s2 = (int)(outCh / 3);
    int s = (int)std::lround(std::sqrt((double)s2));
    if (s * s != s2) throw std::runtime_error("末层输出通道数不是 3*scale^2");
    mi.scale = s;
    mi.groups = normGroups;

    const StTensor& lkw = st.require("feats.1.lk.conv.weight");
    if (lkw.shape.size() != 4) throw std::runtime_error("feats.1.lk.conv.weight 不是 4 维");
    mi.ksize = (int)lkw.shape[2];
    mi.pdim = (int)lkw.shape[0];

    if (!st.has("feats.1.norm.weight")) {
        throw std::runtime_error(
            "权重里没有 feats.N.norm.weight —— 这份文件可能是 ONNX 导出的（GroupNorm 被折成 Mul/Add）。\n"
            "请改用 neosr 原生 .safetensors（github.com/Phhofm/models 的 release 里都有）。");
    }
    if (mi.dim % mi.groups != 0) throw std::runtime_error("dim 不能被 norm-groups 整除");
    if (mi.blocks < 1) throw std::runtime_error("blocks 数异常");

    return mi;
}

std::vector<WeightSpec> requiredWeights(const ModelInfo& mi, int lastConvIndex) {
    std::vector<WeightSpec> out;
    const long long D = mi.dim, P = mi.pdim, K = mi.ksize;
    out.push_back({"feats.0.weight", {D, 3, 3, 3}});
    out.push_back({"feats.0.bias", {D}});

    for (int b = 1; b <= mi.blocks; ++b) {
        const std::string p = "feats." + std::to_string(b) + ".";
        out.push_back({p + "channel_mixer.0.weight", {2 * D, D, 3, 3}});
        out.push_back({p + "channel_mixer.0.bias", {2 * D}});
        out.push_back({p + "channel_mixer.2.weight", {D, 2 * D, 3, 3}});
        out.push_back({p + "channel_mixer.2.bias", {D}});
        out.push_back({p + "lk.conv.weight", {P, P, K, K}});
        out.push_back({p + "lk.conv.bias", {P}});
        out.push_back({p + "attn.f.0.weight", {D, D, 3, 3}});
        out.push_back({p + "attn.f.0.bias", {D}});
        out.push_back({p + "refine.weight", {D, D, 1, 1}});
        out.push_back({p + "refine.bias", {D}});
        out.push_back({p + "norm.weight", {D}});
        out.push_back({p + "norm.bias", {D}});
    }

    out.push_back({"feats." + std::to_string(lastConvIndex) + ".weight", {3LL * mi.scale * mi.scale, D, 3, 3}});
    out.push_back({"feats." + std::to_string(lastConvIndex) + ".bias", {3LL * mi.scale * mi.scale}});
    return out;
}
