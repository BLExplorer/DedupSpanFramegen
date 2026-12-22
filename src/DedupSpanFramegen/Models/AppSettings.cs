using System.Text.Json;

namespace DedupSpanFramegen.Models;

/// <summary>所有可调参数与引擎位置，持久化到 %LOCALAPPDATA%。</summary>
public sealed class AppSettings
{
    public string EngineRoot { get; set; } = "";
    public string SourcePath { get; set; } = "";
    public string OutputPath { get; set; } = "";
    public double SlotFps { get; set; } = 24;
    public double OutFps { get; set; } = 0;      // 0 = 2 * SlotFps
    public string Bitrate { get; set; } = "28M";
    public string Encoder { get; set; } = "av1_amf";
    /// <summary>10-bit 输出：av1_amf/hevc_amf 用 p010le + bitdepth 10，libx264 用 yuv420p10le。
    /// 默认关（保持原 8-bit 行为），超分后渐变更平滑时可开以减少色带。</summary>
    public bool Output10Bit { get; set; } = false;
    public string FgProvider { get; set; } = "auto";
    /// <summary>插帧模式：after=超分后插帧（快，当前默认）/ before=超分前插帧（插帧帧也超分，画质更好但耗时翻倍）/ off=不插帧。</summary>
    public string FgMode { get; set; } = "after";
    /// <summary>锐化模式：edge=SPAN 后只锐轮廓（默认）/ strong=边缘覆盖更宽 / off=不锐化。约 11ms/帧纯 CPU。</summary>
    public string SharpenMode { get; set; } = "edge";
    /// <summary>边缘选择性 USM 强度。0.45 实测锐度≈RealESRGAN x2，但织纹更干净。</summary>
    public double SharpenAmount { get; set; } = 0.45;
    public string Model { get; set; } = "2xLiveActionV1_SPAN_fp16";   // 超分模型 Id（见 ModelCatalog）
    /// <summary>超分引擎：ncnn=内置 ncnn Vulkan（默认）；rocm-fast=RealPLKSR 2x C++/HIP（便携包自带 rsr.exe，
    /// 推荐，~0.5s/帧，复用系统 HIP 运行时）；rocm=RealPLKSR 2x PyTorch（需 RocmPython 指向 torch+spandrel 环境）；
    /// off=关闭超分，按源分辨率直通（保留原模型/倍率选择，重新启用时恢复）。</summary>
    public string SuperResEngine { get; set; } = "ncnn";
    /// <summary>ROCm 引擎用的 python.exe 路径（如 C:\remv\Scripts\python.exe）。留空时用默认探测。</summary>
    public string RocmPython { get; set; } = "";
    public int OutputScale { get; set; } = 2;                         // 目标倍率：2=4K，统一输出
    public int Gpu { get; set; } = -1;                      // Vulkan 设备：-1=自动（独显优先）
    public bool CpuFallback { get; set; } = false;          // Vulkan 全失败时 CPU 兜底（很慢）
    public string FlowOcl { get; set; } = "auto";           // 光流 OpenCL 设备：auto/dgpu/cpu/自定义
    public int Ns { get; set; } = 1;
    public double Tol { get; set; } = 1.6;
    public double DupThresh { get; set; } = 0.35;
    public double CutThresh { get; set; } = 22;
    public bool MixedAudio { get; set; } = true;
    public int Skip { get; set; } = 0;
    public int Limit { get; set; } = 0;
    public int ManualTarget { get; set; } = 0;   // 无音轨时手填时隙数，0=按音轨自动
    public bool Rebuild { get; set; } = false;
    public bool DryRun { get; set; } = false;
    public bool AutoParameters { get; set; } = true;   // 选片后自动推导 + 判重后校正

    public double EffectiveOutFps => OutFps > 0 ? OutFps : SlotFps * 2;
    public bool IsSegment => Skip > 0 || Limit > 0;

    /// <summary>队列项需要各自独立的一份参数；所有字段都是值类型/字符串，浅拷贝即深拷贝。</summary>
    public AppSettings Clone() => (AppSettings)MemberwiseClone();

    private static string SettingsFile
    {
        get
        {
            var dir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "DedupSpanFramegen");
            Directory.CreateDirectory(dir);
            return Path.Combine(dir, "settings.json");
        }
    }

    public static AppSettings Load()
    {
        try
        {
            if (File.Exists(SettingsFile))
            {
                var json = File.ReadAllText(SettingsFile);
                return JsonSerializer.Deserialize<AppSettings>(json) ?? new AppSettings();
            }
        }
        catch { /* 配置损坏时用默认值，不阻塞启动 */ }
        return new AppSettings();
    }

    public void Save()
    {
        try
        {
            File.WriteAllText(SettingsFile,
                JsonSerializer.Serialize(this, new JsonSerializerOptions { WriteIndented = true }));
        }
        catch { /* 保存失败不影响运行 */ }
    }
}
