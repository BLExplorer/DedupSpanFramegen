using DedupSpanFramegen.Models;

namespace DedupSpanFramegen.Services;

public static class EnvironmentChecker
{
    public static async Task<List<CheckResult>> CheckAsync(EngineLayout engine, CancellationToken ct = default)
    {
        var results = new List<CheckResult>();

        foreach (var missing in engine.Missing())
            results.Add(new CheckResult(false, "文件缺失", missing));
        if (results.Count == 0)
            results.Add(new CheckResult(true, "便携包完整", engine.Root));

        if (File.Exists(engine.Ffmpeg))
        {
            var r = await ProcessRunner.RunTextAsync(
                ProcessRunner.Create(engine.Ffmpeg, new[] { "-version" }), ct: ct);
            var line = r.StdOut.Split('\n').FirstOrDefault()?.Trim() ?? "";
            results.Add(new CheckResult(r.Success, "ffmpeg", line));
        }
        if (File.Exists(engine.Ffprobe))
        {
            var r = await ProcessRunner.RunTextAsync(
                ProcessRunner.Create(engine.Ffprobe, new[] { "-version" }), ct: ct);
            var line = r.StdOut.Split('\n').FirstOrDefault()?.Trim() ?? "";
            results.Add(new CheckResult(r.Success, "ffprobe", line));
        }
        if (File.Exists(engine.Python))
        {
            var env = new Dictionary<string, string> { ["PYTHONPATH"] = engine.VsDir };
            var r = await ProcessRunner.RunTextAsync(ProcessRunner.Create(engine.Python,
                new[] { "-c", "import sys,numpy,cv2; print(sys.version.split()[0], numpy.__version__, cv2.__version__)" },
                env: env), ct: ct);
            results.Add(new CheckResult(r.Success, "Python + numpy + cv2",
                r.Success ? r.StdOut.Trim() : r.StdErr.Trim()));

            var vs = await ProcessRunner.RunTextAsync(ProcessRunner.Create(engine.Python,
                new[] { "-c", "import vapoursynth as vs; print(getattr(vs,'__version__','?'))" },
                env: env), ct: ct);
            results.Add(new CheckResult(vs.Success, "VapourSynth",
                vs.Success ? vs.StdOut.Trim() : vs.StdErr.Trim()));
            if (vs.Success && vs.StdOut.Contains("R82") || vs.StdOut.Contains("R83"))
                results.Add(new CheckResult(false, "VS 版本", "R82+ 是 API4，vsncnn 会拒绝加载；需要 R73"));
        }
        if (File.Exists(engine.FsrExe))
        {
            var dlls = Directory.Exists(Path.GetDirectoryName(engine.FsrExe))
                ? Directory.GetFiles(Path.GetDirectoryName(engine.FsrExe)!, "amd_fidelityfx_*.dll")
                : Array.Empty<string>();
            results.Add(new CheckResult(dlls.Length > 0, "FidelityFX DLL",
                dlls.Length > 0 ? $"{dlls.Length} 个，与 fsr_framegen.exe 同目录" : "未找到，FG 会启动失败"));
        }

        // GPU 名称只用于给 FG provider / 编码器建议，不作为硬性通过条件。
        try
        {
            var gpu = await ProcessRunner.RunTextAsync(ProcessRunner.Create("powershell.exe",
                new[] { "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ', '" }),
                ct: ct);
            var name = gpu.StdOut.Trim();
            if (!string.IsNullOrWhiteSpace(name))
            {
                var rdna4 = name.Contains("RX 9", StringComparison.OrdinalIgnoreCase);
                results.Add(new CheckResult(true, "显卡",
                    name + (rdna4 ? "（RDNA4：可用 ML FG 4.x / AV1 编码）"
                                  : "（非 RDNA4：建议 FG=fsr3；无 AV1 时编码器选 hevc_amf）")));
            }
        }
        catch { /* 没有 powershell 也不影响 */ }

        return results;
    }
}
