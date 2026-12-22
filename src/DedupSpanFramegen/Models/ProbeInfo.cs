namespace DedupSpanFramegen.Models;

public sealed class ProbeInfo
{
    public int Width { get; set; }
    public int Height { get; set; }
    public double ContainerFps { get; set; }
    public double AudioSeconds { get; set; }
    public int Target { get; set; }
    public double DupRatio { get; set; }

    /// <summary>解析 probe_target.py --shell 的 KEY=VALUE; ... 输出。</summary>
    public static ProbeInfo Parse(string text)
    {
        var dict = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var part in text.Split(';', StringSplitOptions.RemoveEmptyEntries))
        {
            var kv = part.Split('=', 2);
            if (kv.Length == 2) dict[kv[0].Trim()] = kv[1].Trim();
        }
        double D(string k) => double.TryParse(dict.GetValueOrDefault(k),
            System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out var v) ? v : 0;
        int I(string k) => int.TryParse(dict.GetValueOrDefault(k), out var v) ? v : 0;

        return new ProbeInfo
        {
            Width = I("SW"), Height = I("SH"),
            ContainerFps = D("CONT_FPS"), AudioSeconds = D("AUD"),
            Target = I("TARGET"), DupRatio = D("DUP_RATIO")
        };
    }
}
