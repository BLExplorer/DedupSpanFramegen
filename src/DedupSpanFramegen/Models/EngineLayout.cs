namespace DedupSpanFramegen.Models;

/// <summary>
/// 便携包目录布局。与 99_make_portable.sh 的产物一一对应：
/// bin / lib/vapoursynth / plugins / models / python / scripts(_deps)。
/// </summary>
public sealed class EngineLayout
{
    public string Root { get; }
    public string Ffmpeg => Path.Combine(Root, "bin", "ffmpeg.exe");
    public string Ffprobe => Path.Combine(Root, "bin", "ffprobe.exe");
    public string FsrExe => Path.Combine(Root, "bin", "fsr_framegen.exe");
    /// <summary>可选 ROCm-fast 超分引擎（RealPLKSR C++/HIP）。rocBLAS 随包携带，HIP 运行时复用系统驱动。</summary>
    public string RsrExe => Path.Combine(Root, "bin", "rsr.exe");
    public string RocBlasDll => Path.Combine(Root, "bin", "rocblas.dll");
    public string RocBlasLibraryDir => Path.Combine(Root, "bin", "rocblas", "library");
    public string LibHipBlasLt => Path.Combine(Root, "bin", "libhipblaslt.dll");
    public string LibTensileLiteHost => Path.Combine(Root, "bin", "libtensilelite-host.dll");
    public string OrigamiDll => Path.Combine(Root, "bin", "origami.dll");
    public string VsDir => Path.Combine(Root, "lib", "vapoursynth");
    public string Plugins => Path.Combine(Root, "plugins");
    public string Models => Path.Combine(Root, "models");
    public string Onnx => Path.Combine(Models, "2xLiveActionV1_SPAN_490000.onnx");
    public string Python => Path.Combine(Root, "python", "python.exe");
    public string Scripts => Path.Combine(Root, "scripts");
    public string Deps => Path.Combine(Scripts, "_deps");

    public string ProbeScript => Path.Combine(Scripts, "probe_target.py");
    public string SpanScript => Path.Combine(Scripts, "span_vs_rgba.py");
    public string NcnnSpanScript => Path.Combine(Scripts, "span_ncnn_rgba.py");
    public string OnnxSpanScript => Path.Combine(Scripts, "span_onnx_rgba.py");
    /// <summary>可选 ROCm 超分引擎（RealPLKSR 2x, spandrel+torch）。老包没有此脚本时自动提示更新。</summary>
    public string RocmPlksrScript => Path.Combine(Scripts, "realplksr_rgba.py");
    /// <summary>旧版 ROCm-fast 桥接脚本；新版 rsr.exe 内置 --worker 模式，已不再需要，仅保留兼容旧包识别。</summary>
    public string RsrScript => Path.Combine(Scripts, "rsr_rgba.py");
    public string DetectScript => Path.Combine(Deps, "detect_dup.py");
    public string KeepScript => Path.Combine(Deps, "build_keep.py");
    public string FlowScript => Path.Combine(Deps, "fg_flow_stream.py");
    public string SourceScript => Path.Combine(Deps, "source_rgba.py");
    /// <summary>可选锐化滤镜（SPAN 后、插帧前）。老包没有此脚本时自动降级为不锐化。</summary>
    public string SharpenScript => Path.Combine(Deps, "sharpen_rgba.py");
    public string VerifyAlignScript => Path.Combine(Deps, "verify_align.py");
    public string SyncProbeScript => Path.Combine(Deps, "sync_probe.py");

    private EngineLayout(string root) => Root = root;

    /// <summary>按「配置 → 程序目录/engine → 同级便携包 → 开发机已知路径」定位。</summary>
    public static EngineLayout? Locate(string configuredRoot)
    {
        var candidates = new List<string>();
        if (!string.IsNullOrWhiteSpace(configuredRoot)) candidates.Add(configuredRoot);

        var app = AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar);
        candidates.Add(Path.Combine(app, "engine"));
        candidates.Add(Path.Combine(Directory.GetParent(app)?.FullName ?? app, "dedup-span-framegen"));
        candidates.Add(@"C:\Users\mxy47\WorkBuddy\2026-11-23-20-43-28\dist\dedup-span-framegen");

        foreach (var c in candidates)
        {
            if (!string.IsNullOrWhiteSpace(c) && Directory.Exists(c))
                return new EngineLayout(Path.GetFullPath(c));
        }
        return null;
    }

    /// <summary>
    /// 返回缺失的关键文件（空列表 = 完整）。selectedModel 为当前选择的超分模型 Id；
    /// engine 为 "rocm" 时改查 RealPLKSR 脚本与权重，不再拿模型 Id 找 .param/.bin。
    /// </summary>
    public List<string> Missing(string? selectedModel = null, string? engine = null)
    {
        var missing = new List<string>();
        var baseFiles = new[]
        {
            (Path: Ffmpeg, Label: "bin/ffmpeg.exe"),
            (Path: Ffprobe, Label: "bin/ffprobe.exe"),
            (Path: FsrExe, Label: "bin/fsr_framegen.exe"),
            (Path: Path.Combine(VsDir, "vapoursynth.pyd"), Label: "lib/vapoursynth/vapoursynth.pyd"),
            (Path: Path.Combine(VsDir, "vapoursynth.dll"), Label: "lib/vapoursynth/vapoursynth.dll"),
            (Path: Python, Label: "python/python.exe"),
            (Path: ProbeScript, Label: "scripts/probe_target.py"),
            (Path: NcnnSpanScript, Label: "scripts/span_ncnn_rgba.py"),
            (Path: Path.Combine(Root, "python", "Lib", "site-packages", "ncnn", "__init__.py"), Label: "python/ncnn 模块"),
            (Path: DetectScript, Label: "scripts/_deps/detect_dup.py"),
            (Path: KeepScript, Label: "scripts/_deps/build_keep.py"),
            (Path: FlowScript, Label: "scripts/_deps/fg_flow_stream.py"),
            (Path: SourceScript, Label: "scripts/_deps/source_rgba.py"),
        };
        // 关闭超分时不需要任何推理后端：仍需要 Python/VS/ffms2 取源帧。
        if (engine == "off")
            baseFiles = baseFiles.Where(x => x.Label is not ("scripts/span_ncnn_rgba.py" or "python/ncnn 模块")).ToArray();
        foreach (var (path, label) in baseFiles)
        {
            if (!File.Exists(path)) missing.Add(label);
        }
        if (!Directory.Exists(Plugins)) missing.Add("plugins/");
        else if (!FindDll(Plugins, "ffms2")) missing.Add("plugins/ffms2*.dll");

        if (engine == "rocm")
        {
            // ROCm(PyTorch) 超分走独立 worker + pth 权重，与 ncnn 的 .param/.bin 无关。
            if (!File.Exists(RocmPlksrScript)) missing.Add("scripts/realplksr_rgba.py");
            var weight = Path.Combine(Models, "realplksr", "2x_realplksr_mssim_pretrain.pth");
            if (!File.Exists(weight)) missing.Add("models/realplksr/2x_realplksr_mssim_pretrain.pth");
        }
        if (engine == "rocm-fast")
        {
            // C++/HIP 路径：rsr.exe 内置 --worker，无需 Python 桥接。
            // rocBLAS 及其 Tensile 内核随包携带；AMD HIP 运行时（amdhip64_7.dll）由系统驱动提供。
            if (!File.Exists(RsrExe)) missing.Add("bin/rsr.exe");
            if (!File.Exists(RocBlasDll)) missing.Add("bin/rocblas.dll");
            if (!Directory.Exists(RocBlasLibraryDir)) missing.Add("bin/rocblas/library/");
            if (!File.Exists(LibHipBlasLt)) missing.Add("bin/libhipblaslt.dll");
            if (!File.Exists(LibTensileLiteHost)) missing.Add("bin/libtensilelite-host.dll");
            if (!File.Exists(OrigamiDll)) missing.Add("bin/origami.dll");
            var st = Path.Combine(Models, "realplksr", "2xRealPLKSR.safetensors");
            if (!File.Exists(st)) missing.Add("models/realplksr/2xRealPLKSR.safetensors");
        }
        if (engine is not ("rocm" or "rocm-fast" or "off"))
        {
            // ncnn 路径至少要有内置模型；具体某模型缺失会在运行时按所选模型单独提示。
            // rocm/rocm-fast 查权重，off 不需要任何模型。
            var model = ModelCatalog.Find(selectedModel);
            if (!File.Exists(Path.Combine(Models, model.Id + ".param")) ||
                !File.Exists(Path.Combine(Models, model.Id + ".bin")))
                missing.Add("models/" + model.Id + ".param/.bin");
        }
        return missing;
    }

    private static bool FindDll(string root, string prefix)
    {
        try
        {
            return Directory.EnumerateFiles(root, prefix + "*.dll", SearchOption.AllDirectories).Any();
        }
        catch { return false; }
    }
}
