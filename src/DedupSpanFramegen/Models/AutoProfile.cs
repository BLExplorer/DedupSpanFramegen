namespace DedupSpanFramegen.Models;

/// <summary>自动判定的结果。所有字段都带可解释的来源，界面会把 Notes/Warnings 显示出来。</summary>
public sealed class AutoProfile
{
    public int SourceWidth { get; set; }
    public int SourceHeight { get; set; }
    public int OutputWidth { get; set; }
    public int OutputHeight { get; set; }
    public int OutputScale { get; set; } = 2;
    public double ContainerFps { get; set; }
    public double AudioSeconds { get; set; }
    public bool HasAudio { get; set; }
    public double SlotFps { get; set; } = 24;
    public string Encoder { get; set; } = "av1_amf";
    public string FgProvider { get; set; } = "auto";
    public string Bitrate { get; set; } = "28M";
    public int Gpu { get; set; }
    public int Ns { get; set; } = 1;
    public bool MixedAudio { get; set; } = true;
    public double Confidence { get; set; }
    public string GpuName { get; set; } = "";
    public List<string> Notes { get; } = new();
    public List<string> Warnings { get; } = new();
}

/// <summary>时隙率判定：fps = 建议值，Confidence 低时管线会在判重后重判。</summary>
public sealed record SlotGuess(double Fps, double Confidence, string Reason);
