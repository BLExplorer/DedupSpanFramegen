namespace DedupSpanFramegen.Models;

/// <summary>一个可选择的超分模型。倍率是模型原生倍率；管线统一缩放到目标分辨率（默认 2x=4K）。</summary>
public sealed record SuperResModel(string Id, string Name, int Scale, string License, string Note)
{
    public string Label => $"{Name}（{Scale}x · {Note}）";
}

/// <summary>随便携包内置的模型清单。Id 即 .param/.bin 的 basename。</summary>
public static class ModelCatalog
{
    /// <summary>ROCm 引擎（PyTorch / C++HIP）共用的模型 Id（权重在 engine/models/realplksr/，不走 .param/.bin）。</summary>
    public const string RocmModelId = "realplksr2x";

    public static readonly IReadOnlyList<SuperResModel> All = new[]
    {
        new SuperResModel("2xLiveActionV1_SPAN_fp16", "真人实拍 SPAN", 2, "CC-BY-NC-SA",
            "最保真，默认"),
        new SuperResModel("4xNomos8k_span_otf_weak", "Nomos8k OTF weak", 4, "CC-BY-4.0",
            "照片/轻降噪"),
        new SuperResModel("4xNomos8k_span_otf_medium", "Nomos8k OTF medium", 4, "CC-BY-4.0",
            "照片/中等"),
        new SuperResModel("4xNomos8k_span_otf_strong", "Nomos8k OTF strong", 4, "CC-BY-4.0",
            "照片/强细节"),
        new SuperResModel("ClearReality4x", "ClearReality V1", 4, "CC-BY-NC-SA",
            "真实感/去压缩"),
        new SuperResModel("4x_ClearRealityV1", "ClearReality V1(全)", 4, "CC-BY-NC-SA",
            "真实感/完整权重"),
        new SuperResModel("realesr-animevideov3-x2", "AnimeVideo v3 2x", 2, "BSD-3-Clause",
            "动漫视频"),
        new SuperResModel("realesr-animevideov3-x3", "AnimeVideo v3 3x", 3, "BSD-3-Clause",
            "动漫视频"),
        new SuperResModel("realesr-animevideov3-x4", "AnimeVideo v3 4x", 4, "BSD-3-Clause",
            "动漫视频"),
    };

    /// <summary>ROCm 引擎专用模型：非 GAN 的 RealPLKSR 2x，权重独立于便携包的 ncnn 模型。</summary>
    public static readonly IReadOnlyList<SuperResModel> Rocm = new[]
    {
        new SuperResModel(RocmModelId, "RealPLKSR", 2, "MIT", "ROCm 非GAN，无幻觉纹理"),
    };

    private static readonly IReadOnlyList<SuperResModel> Known = All.Concat(Rocm).ToArray();

    public static SuperResModel Default => All[0];

    /// <summary>某个引擎下真正可选的模型；切引擎时用它重建下拉，避免出现跑不了的选项。
    /// rocm（PyTorch）与 rocm-fast（C++/HIP）是同一 RealPLKSR 2x 模型，共用模型清单。</summary>
    public static IReadOnlyList<SuperResModel> ForEngine(string? engine) =>
        engine is "rocm" or "rocm-fast" ? Rocm : All;

    /// <summary>是否为 ROCm 系引擎（两者都用 RealPLKSR 权重，不走 .param/.bin）。</summary>
    public static bool IsRocm(string? engine) => engine is "rocm" or "rocm-fast";

    public static bool Supports(string? engine, string? id) =>
        ForEngine(engine).Any(m => m.Id.Equals(id, StringComparison.OrdinalIgnoreCase));

    public static SuperResModel Find(string? id) =>
        Known.FirstOrDefault(m => m.Id.Equals(id, StringComparison.OrdinalIgnoreCase)) ?? Default;
}
