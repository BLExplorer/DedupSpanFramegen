namespace DedupSpanFramegen.Models;

/// <summary>
/// 超分模型 Id -> ONNX 文件名映射。必须与 engine/scripts/span_onnx_rgba.py
/// 里的 ONNX_BY_MODEL 保持一致。用于在运行前判定 ONNX 是否齐备，
/// 齐备则走 vsncnn 快路径，否则回退 ncnn .param/.bin。
/// </summary>
public static class OnnxScript
{
    private static readonly IReadOnlyDictionary<string, string> Map =
        new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["2xLiveActionV1_SPAN_fp16"] = "2xLiveActionV1_SPAN_490000.onnx",
            ["4xNomos8k_span_otf_weak"] = "4xNomos8k_span_otf_weak.onnx",
            ["4xNomos8k_span_otf_medium"] = "4xNomos8k_span_otf_medium.onnx",
            ["4xNomos8k_span_otf_strong"] = "4xNomos8k_span_otf_strong.onnx",
            ["ClearReality4x"] = "ClearReality4x.onnx",
            ["4x_ClearRealityV1"] = "4x_ClearRealityV1.onnx",
            ["realesr-animevideov3-x2"] = "realesr-animevideov3-x2.onnx",
            ["realesr-animevideov3-x3"] = "realesr-animevideov3-x3.onnx",
            ["realesr-animevideov3-x4"] = "realesr-animevideov3-x4.onnx",
        };

    /// <summary>返回模型对应的 ONNX 文件名；未映射时返回 null。</summary>
    public static string? ModelToOnnx(string modelId) =>
        Map.TryGetValue(modelId, out var name) ? name : null;
}
