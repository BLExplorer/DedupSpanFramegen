using System.Globalization;
using System.Text.Json;
using DedupSpanFramegen.Models;
using Microsoft.Win32;

namespace DedupSpanFramegen.Services;

/// <summary>
/// 管线参数自动判定。分三段：
/// 1) ffprobe 读片源（分辨率 / 容器帧率 / 音轨或容器时长）；
/// 2) 注册表读显卡，决定编码器与 FG 后端；
/// 3) 用容器帧率 + 判重比例 + 音轨时长反推内容时隙率，进而算 TARGET。
/// 第 3 步在判重预扫后会用真实 dups/frames 再跑一次，避免只看容器帧率猜错 24/25。
/// </summary>
public static class AutoConfigService
{
    // 与 probe_target.py 的 CANDS 一致，补了 29.97 容器（现实里比 29.0 更常见）。
    private static readonly (double Content, double Container)[] Pulldown =
    {
        (23.976, 29.0), (24.0, 29.0), (23.976, 29.97), (24.0, 29.97),
        (23.976, 30.0), (24.0, 30.0), (25.0, 30.0), (25.0, 29.97),
        (23.976, 25.0), (24.0, 25.0),
    };

    private enum GpuFamily { Unknown, Rdna4, Rdna3, Rdna2, Rdna1, Nvidia, Intel }

    private sealed record GpuInfo(string Name, GpuFamily Family, long VramBytes);

    public static async Task<AutoProfile> DetectAsync(string source, EngineLayout engine,
        CancellationToken ct = default, int outScale = 2)
    {
        var p = new AutoProfile();
        if (!File.Exists(source))
        {
            p.Warnings.Add("源视频不存在，无法判定");
            return p;
        }

        // ---------- 1) 片源 ----------
        var probe = await ProcessRunner.RunTextAsync(ProcessRunner.Create(engine.Ffprobe, new[]
        {
            "-v", "error", "-show_streams", "-show_format", "-of", "json", source
        }), ct: ct);
        if (!probe.Success)
        {
            p.Warnings.Add("ffprobe 读取失败：" + FirstLine(probe.StdErr));
            return p;
        }

        try
        {
            using var doc = JsonDocument.Parse(probe.StdOut);
            JsonElement video = default, audio = default;
            var hasVideo = false;
            p.HasAudio = false;
            foreach (var stream in doc.RootElement.GetProperty("streams").EnumerateArray())
            {
                var kind = Str(stream, "codec_type");
                if (kind == "video" && !hasVideo) { video = stream; hasVideo = true; }
                else if (kind == "audio" && !p.HasAudio) { audio = stream; p.HasAudio = true; }
            }
            if (!hasVideo)
            {
                p.Warnings.Add("片源里没有视频流");
                return p;
            }

            p.SourceWidth = Int(video, "width");
            p.SourceHeight = Int(video, "height");
            p.ContainerFps = Frac(Str(video, "r_frame_rate"));
            if (p.ContainerFps <= 0) p.ContainerFps = Frac(Str(video, "avg_frame_rate"));
            if (p.HasAudio) p.AudioSeconds = Dbl(audio, "duration");
            if (p.AudioSeconds <= 0 && doc.RootElement.TryGetProperty("format", out var fmt))
                p.AudioSeconds = Dbl(fmt, "duration");
        }
        catch (Exception ex)
        {
            p.Warnings.Add("解析 ffprobe 输出失败：" + ex.Message);
            return p;
        }

        // ---------- 2) 显卡 ----------
        var gpu = DetectGpu();
        p.GpuName = gpu.Name;
        p.Gpu = -1; // 由 ncnn 枚举 Vulkan 设备：独显优先，显式指定失败时自动换下一个
        p.FgProvider = gpu.Family switch
        {
            // RDNA4 用 auto：优先 ML 4.x，驱动不支持时自动回退 FSR3，比写死 ml 稳。
            GpuFamily.Rdna4 or GpuFamily.Unknown => "auto",
            GpuFamily.Rdna3 or GpuFamily.Rdna2 or GpuFamily.Rdna1 => "fsr3",
            _ => "auto"
        };
        p.Encoder = gpu.Family switch
        {
            GpuFamily.Rdna4 or GpuFamily.Rdna3 => "av1_amf",
            GpuFamily.Rdna2 or GpuFamily.Rdna1 => "hevc_amf",
            _ => "libx264"
        };
        if (gpu.Family == GpuFamily.Unknown)
            p.Warnings.Add("未识别到 AMD 显卡；FSR 插帧与 AMF 编码需要 AMD RDNA 显卡，先按通用 CPU 编码设置");
        else if (gpu.Family is GpuFamily.Nvidia or GpuFamily.Intel)
            p.Warnings.Add("检测到非 AMD 显卡（" + gpu.Name + "），FSR FG 可能不可用；已按通用 CPU 编码设置");
        if (gpu.VramBytes > 0 && gpu.VramBytes < 8L * 1024 * 1024 * 1024)
            p.Warnings.Add($"显存约 {gpu.VramBytes / (1024 * 1024)} MB，1080p→4K 全链需约 4.3 GB");
        var fgNote = gpu.Family == GpuFamily.Rdna4 ? "auto（优先 ML，自动回退 FSR3）" : p.FgProvider;
        p.Notes.Add($"显卡 {gpu.Name} → 编码器 {p.Encoder} / FG {fgNote}");
        if (gpu.VramBytes > 0) p.Notes.Add($"显存 {gpu.VramBytes / (1024 * 1024)} MB");

        // ---------- 3) 时隙率与码率 ----------
        var guess = GuessSlotFps(p.ContainerFps, p.AudioSeconds, 0, 0);
        p.SlotFps = guess.Fps;
        p.Confidence = guess.Confidence;
        p.Notes.Add(guess.Reason + "（判重后会再校正）");
        var targetScale = Math.Clamp(outScale > 0 ? outScale : 2, 1, 8);
        p.OutputScale = targetScale;
        p.OutputWidth = Even(p.SourceWidth * targetScale);
        p.OutputHeight = Even(p.SourceHeight * targetScale);
        p.Bitrate = SuggestBitrate(p.OutputWidth, p.OutputHeight, p.SlotFps * 2);
        p.MixedAudio = p.HasAudio;
        p.Ns = 1;
        if (p.HasAudio)
            p.Notes.Add($"音轨 {p.AudioSeconds:F3}s → TARGET 将在探源时按 {p.SlotFps:0.##} 时隙/秒自动计算");
        else
            p.Notes.Add("无音轨：TARGET 按容器时长自动计算，不需要手填");
        return p;
    }

    public static void Apply(AutoProfile p, AppSettings cfg)
    {
        if (p.SlotFps > 0) cfg.SlotFps = p.SlotFps;
        cfg.OutFps = 0;                  // 0 = 2 × SLOT_FPS，始终跟着时隙率走
        cfg.Bitrate = p.Bitrate;
        cfg.Encoder = p.Encoder;
        cfg.FgProvider = p.FgProvider;
        cfg.Gpu = p.Gpu;
        cfg.Ns = Math.Max(1, p.Ns);
        cfg.MixedAudio = p.MixedAudio;
        cfg.ManualTarget = 0;            // TARGET 永远由音轨/容器时长推导
    }

    /// <summary>
    /// 时隙率判定。有 drops 时用判重比例反查 pulldown 组合，再用「目标时隙 - 去重后真帧」
    /// 的差值排除 24/25 的歧义；没有 drops 时只按容器帧率给初值（低置信度）。
    /// </summary>
    public static SlotGuess GuessSlotFps(double containerFps, double audioSeconds,
        int frames, int dups)
    {
        if (containerFps <= 0) return new SlotGuess(24, 0.3, "容器帧率未知，暂用 24");

        var hasRatio = frames > 0 && dups >= 0 && containerFps > 0;
        var ratio = hasRatio ? (double)dups / frames : -1;
        var unique = frames - dups;
        var bestFps = FallbackSlot(containerFps);
        var bestScore = double.MaxValue;
        var bestReason = "";

        void Consider(double content, double container, double slot, string label, bool isNative = false)
        {
            if (Math.Abs(container - containerFps) > 0.6 &&
                Math.Abs(content - containerFps) > 0.6) return;

            var score = 0.0;
            var parts = new List<string>();
            if (hasRatio)
            {
                var expected = 1.0 - content / container;
                score += Math.Abs(ratio - expected) * 100.0;
                parts.Add($"判重 {100 * ratio:F2}% 对 {label} 理论 {100 * expected:F2}%");
            }
            if (audioSeconds > 0 && frames > 0 && unique > 0)
            {
                var target = audioSeconds * slot;
                var gap = (target - unique) / Math.Max(target, 1.0);
                // 正确时隙率下 TARGET 略大于去重后真帧；小很多就说明时隙率选低了
                score += Math.Abs(gap) * 5.0 + (gap < -0.02 ? 2.0 : 0.0);
                parts.Add($"目标差 {target - unique:+#;-#;0}");
            }
            score += Math.Abs(container - containerFps) * 0.3;
            // 判重证据尚未到位时，同一容器帧率下优先按「原生帧率」解释。
            // 否则 29.97 源会被第一个 pulldown 组合（23.976→29.97）以同分抢先判成 24 时隙。
            if (isNative && !hasRatio) score -= 0.05;
            if (score < bestScore)
            {
                bestScore = score;
                bestFps = slot;
                bestReason = hasRatio
                    ? string.Join("，", parts)
                    : $"容器 {containerFps:F3} fps，初判 {slot:0.##} 时隙/秒";
            }
        }

        foreach (var (content, container) in Pulldown)
            Consider(content, container, SlotOf(content), $"{content:F3}→{container:F3}");

        // 原生帧率（无 pulldown）：用精确容器帧率，不四舍五入。
        // 29.97 若按 30 算，115262 帧源会算出 115376 个目标时隙，build_keep 直接报「无法凭空造帧」。
        var native = containerFps >= 48 ? containerFps / 2 : containerFps;
        Consider(native, containerFps, native, $"原生 {native:0.###}", isNative: true);

        // 少量静场重复（如 4.7%）会让 bestScore 到 ~5；旧分母 3 直接把置信度压到
        // 下限 0.3，导致二次校正被 0.60 门槛挡掉——明明已判出 29.97 却仍沿用
        // 错误的 24 时隙，成片被写成 48fps。分母放宽到 20，只有真正接近 pulldown
        // 理论比例时才有高置信度。
        var confidence = hasRatio
            ? Math.Clamp(1.0 - bestScore / 20.0, 0.3, 0.98)
            : 0.55;
        return new SlotGuess(bestFps, confidence, bestReason);
    }

    /// <summary>
    /// 判断判重出来的帧到底是不是「容器 pulldown 强行提起来的重复帧」。
    /// 静场 / 黑场 / 定格也会让像素几乎一样，但它们不是原始帧的冗余副本，删掉就是丢画面。
    /// 只有三个条件同时满足才允许去重：
    ///   1) 时隙率确实对应某个 pulldown 组合（原生帧率一律不去重）；
    ///   2) 判重比例落在该组合理论值的 ±25/30% 内；
    ///   3) drops 在全片大致均匀分布，且间距集中在 1/理论重复率 附近。
    /// </summary>
    public static DupDecision EvaluateDup(double containerFps, double slotFps,
        int frames, int dups, string dropsPath)
    {
        var observed = frames > 0 ? (double)dups / frames : 0.0;
        var detail = $"判重 {dups}/{frames} = {100 * observed:F3}%（时隙 {slotFps:0.###}，容器 {containerFps:F3}）";

        (double Content, double Container)? match = null;
        var label = "";
        foreach (var (content, container) in Pulldown)
        {
            if (Math.Abs(container - containerFps) > 0.6) continue;
            if (Math.Abs(SlotOf(content) - slotFps) > 0.2) continue;
            match = (content, container);
            label = $"{content:F3}→{container:F3}";
            break;
        }

        if (match == null)
            return new DupDecision(false, slotFps,
                "时隙率与容器帧率之间没有 pulldown 组合（原生帧率），判重证据不足，不去重", detail);

        var expected = 1.0 - match.Value.Content / match.Value.Container;
        if (observed < expected * 0.75 || observed > expected * 1.30)
            return new DupDecision(false, slotFps,
                $"判重 {100 * observed:F3}% 与 {label} 理论 {100 * expected:F3}% 不符，疑似静场/黑场，不去重",
                detail + $"；理论 {100 * expected:F3}%");

        if (!File.Exists(dropsPath))
            return new DupDecision(false, slotFps, "缺少 drops 文件，无法核对重复帧分布，不去重", detail);

        List<int> drops;
        try
        {
            drops = File.ReadAllText(dropsPath)
                .Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)
                .Select(x => int.TryParse(x, out var n) ? n : -1)
                .Where(n => n >= 0).ToList();
        }
        catch
        {
            return new DupDecision(false, slotFps, "drops 文件读取失败，不去重", detail);
        }

        const int bins = 10;
        var counts = new int[bins];
        foreach (var d in drops)
        {
            var bin = frames > 0 ? Math.Min(bins - 1, d * bins / Math.Max(frames, 1)) : 0;
            if (bin >= 0) counts[bin]++;
        }
        var nonzero = counts.Count(x => x > 0);
        var average = drops.Count / (double)bins;
        var maxBin = counts.Max();
        var period = Math.Max(2, (int)Math.Round(1.0 / Math.Max(expected, 0.01)));
        var gaps = drops.Zip(drops.Skip(1), (a, b) => b - a).Where(g => g > 0).ToList();
        var onBeat = gaps.Count(g => Math.Abs(g - period) <= 1);
        var beatRatio = gaps.Count > 0 ? onBeat / (double)gaps.Count : 0;

        if (nonzero < 7 || maxBin > average * 4 || beatRatio < 0.5)
            return new DupDecision(false, slotFps,
                "重复帧集中在少数区段或间距不符合 pulldown 节奏，判重证据不足，不去重",
                detail + $"；分布 {nonzero}/10 段（最大 {maxBin} / 均值 {average:F1}），" +
                         $"间距 {100 * beatRatio:F0}% 落在 {period}±1");

        return new DupDecision(true, slotFps,
            $"判重 {100 * observed:F3}% 符合 {label}，且分布均匀，确认是容器重复帧，按判重结果去重",
            detail + $"；分布 {nonzero}/10 段，间距 {100 * beatRatio:F0}% 落在 {period}±1");
    }

    /// <summary>以 4K48 / 28M 为基准，按像素×帧率缩放码率。</summary>
    public static string SuggestBitrate(int width, int height, double fps)
    {
        if (width <= 0 || height <= 0 || fps <= 0) return "28M";
        var scale = width * (double)height * fps / (3840.0 * 2160 * 48);
        var mbps = Math.Clamp(28.0 * Math.Pow(scale, 0.85), 10, 80);
        mbps = Math.Round(mbps * 2, MidpointRounding.AwayFromZero) / 2;
        return mbps.ToString("0.#", CultureInfo.InvariantCulture) + "M";
    }

    private static GpuInfo DetectGpu()
    {
        var found = new List<GpuInfo>();
        try
        {
            using var root = Registry.LocalMachine.OpenSubKey(
                @"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}");
            if (root != null)
            {
                foreach (var name in root.GetSubKeyNames().Where(n => n.All(char.IsDigit)))
                {
                    using var key = root.OpenSubKey(name);
                    if (key == null) continue;
                    var desc = key.GetValue("DriverDesc") as string ?? "";
                    if (string.IsNullOrWhiteSpace(desc) ||
                        desc.Contains("Basic Display", StringComparison.OrdinalIgnoreCase)) continue;
                    long vram = 0;
                    var raw = key.GetValue("HardwareInformation.qwMemorySize");
                    if (raw is long l) vram = l;
                    else if (raw != null && long.TryParse(raw.ToString(), out var parsed)) vram = parsed;
                    found.Add(new GpuInfo(desc, FamilyOf(desc), vram));
                }
            }
        }
        catch { /* 注册表不可读时按未知显卡处理，不阻塞运行 */ }

        var amd = found.Where(g => g.Family is GpuFamily.Rdna4 or GpuFamily.Rdna3
                                             or GpuFamily.Rdna2 or GpuFamily.Rdna1)
            .OrderByDescending(g => g.VramBytes).FirstOrDefault();
        return amd ?? found.FirstOrDefault() ?? new GpuInfo("未识别", GpuFamily.Unknown, 0);
    }

    private static GpuFamily FamilyOf(string name)
    {
        var s = name.ToUpperInvariant();
        // 移动型号写成 6800M / 7800M / 9070M：4 位数字后面还跟着 M，
        // 旧正则 \b6\d{3}\b 会因 M 是单词字符而匹配失败，把独显误判成 Unknown。
        if (s.Contains("RDNA 4") || System.Text.RegularExpressions.Regex.IsMatch(s, @"\b(9\d{3}M?|9\d{2}M)\b"))
            return GpuFamily.Rdna4;
        if (s.Contains("RDNA 3") || System.Text.RegularExpressions.Regex.IsMatch(s, @"\b(7\d{3}M?|7\d{2}M)\b"))
            return GpuFamily.Rdna3;
        if (s.Contains("RDNA 2") || System.Text.RegularExpressions.Regex.IsMatch(s, @"\b(6\d{3}M?|6\d{2}M)\b"))
            return GpuFamily.Rdna2;
        if (System.Text.RegularExpressions.Regex.IsMatch(s, @"\b5\d{3}\b") || s.Contains("VEGA"))
            return GpuFamily.Rdna1;
        if (s.Contains("NVIDIA") || s.Contains("GEFORCE") || s.Contains("RTX") || s.Contains("GTX"))
            return GpuFamily.Nvidia;
        if (s.Contains("INTEL") || s.Contains("ARC") || s.Contains("UHD") || s.Contains("IRIS"))
            return GpuFamily.Intel;
        return GpuFamily.Unknown;
    }

    private static double FallbackSlot(double c)
    {
        if (c >= 58 && c <= 61) return 30;
        if (c >= 48 && c <= 51) return 25;
        if (c >= 28 && c <= 31) return 24;   // 29/30 容器多为 24p pulldown，判重后会校正
        if (c >= 23 && c <= 26) return c >= 24.5 ? 25 : 24;
        if (c >= 40 && c <= 48) return Math.Max(24, Math.Round(c / 2));
        return Math.Max(1, Math.Round(c));
    }

    private static int SlotOf(double content) =>
        content >= 29 ? 30 : content >= 24.5 ? 25 : 24;

    private static int Even(int v) => v / 2 * 2;

    private static double Frac(string s)
    {
        if (string.IsNullOrWhiteSpace(s)) return 0;
        var parts = s.Split('/');
        if (parts.Length == 2 &&
            double.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out var n) &&
            double.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out var d) &&
            d != 0) return n / d;
        return double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : 0;
    }

    private static string Str(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String
            ? v.GetString() ?? "" : "";

    private static int Int(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.TryGetInt32(out var n) ? n : 0;

    private static double Dbl(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) &&
        v.ValueKind == JsonValueKind.String &&
        double.TryParse(v.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out var d) ? d : 0;

    private static string FirstLine(string text) =>
        text.Split('\n').Select(x => x.Trim()).FirstOrDefault(x => x.Length > 0) ?? "";
}
