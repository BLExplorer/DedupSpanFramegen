using System.Diagnostics;
using System.Globalization;
using System.Text.RegularExpressions;
using DedupSpanFramegen.Models;

namespace DedupSpanFramegen.Services;

public sealed record RunOutcome(bool Success, string Message);

/// <summary>
/// 五步管线的 C# 编排。与 run_pipeline.sh 保持同一套帧号算术与参数语义，
/// 但不再依赖 Git Bash：外部 exe 由 ProcessRunner 直接启动，帧通过匿名管道传递。
/// </summary>
public sealed class PipelineService
{
    private readonly EngineLayout _engine;
    private readonly AppSettings _cfg;
    private readonly Action<PipelineEvent> _emit;
    private readonly List<string> _tail = new();
    // 按管道阶段单独保留 stderr 尾部：末级 enc 在音频 copy 完才收尾，日志量最大，
    // 若只看全局 Tail()，上游（如 ncnn span）启动即崩溃的报错会被 enc 的收尾刷出窗口。
    private readonly Dictionary<int, List<string>> _stageErr = new();
    private const int StageErrKeep = 24;
    private readonly string _work;

    public string LastKeep { get; private set; } = "";
    public string LastSource { get; private set; } = "";
    public string LastOutput { get; private set; } = "";
    public double LastContainerFps { get; private set; }
    public int LastSkip { get; private set; }

    /// <summary>
    /// 本次运行是否在「视频生产阶段刚开始」就失败（首段退出码非0且整条链秒级结束）。
    /// 典型表现：ncnn Vulkan 上下文与上一任务冲突导致启动即崩溃、视频 0 帧、
    /// 而音轨独立 copy 完整。这类瞬时失败值得在释放资源后重试一次。
    /// </summary>
    public bool LastFailureEarly { get; private set; }

    public PipelineService(EngineLayout engine, AppSettings cfg, Action<PipelineEvent> emit)
    {
        _engine = engine;
        _cfg = cfg;
        _emit = emit;
        var name = Path.GetFileNameWithoutExtension(cfg.SourcePath);
        var outDir = Path.GetDirectoryName(Path.GetFullPath(cfg.OutputPath)) ?? Environment.CurrentDirectory;
        _work = Path.Combine(outDir, "_dedup", name);
    }

    public string WorkDirectory => _work;

    public async Task<RunOutcome> RunAsync(CancellationToken ct)
    {
        LastFailureEarly = false;
        // FG 在核显上报 frame index mismatch 后可能不退出；Span 会继续跑满整片，
        // 管道两端都阻塞，界面看起来就是「卡住」。收到 FG 致命错误时主动终止整条链。
        var fatalFg = false;
        try
        {
            Directory.CreateDirectory(_work);
            var env = BaseEnv();

            // 插帧模式：after=超分后插帧（默认）/ before=超分前插帧 / off=不插帧。
            // off 时成片帧率等于时隙率、帧数等于保留帧数；其余两种都是 2×时隙率、2n-1 帧。
            var fgMode = _cfg.FgMode switch
            {
                "before" => "before",
                "off" => "off",
                _ => "after"
            };
            var fgOn = fgMode != "off";
            var fgBefore = fgMode == "before";
            // 超分可关闭：源分辨率直通，跳过最耗时的 SPAN 阶段；模型/倍率选择保留在设置里，
            // 用户重新启用时自动恢复，不被本次运行改写。
            var srOff = _cfg.SuperResEngine == "off";
            Step(1, srOff
                ? "超分：关闭（源分辨率直通，跳过 SPAN 推理）"
                : "超分：开启");
            // 必须是函数而不是开头算一次的局部变量：判重后「原生帧对齐」会再改一次
            // SlotFps（29.97 → 29.969405），旧代码里 outFps 仍停留在校正前的 48，
            // 编码器按 -r 48 写出，110257 帧被拉长到 2297s（音轨只有 1839s）。
            double OutFps() => fgOn ? _cfg.EffectiveOutFps : _cfg.SlotFps;
            Step(1, $"插帧模式：{fgMode switch { "after" => "超分后插帧", "before" => "超分前插帧（插帧帧也超分，耗时更长）", _ => "关闭插帧" }}，输出 {OutFps():0.####} fps");

            // 锐化放在 SPAN 之后、插帧之前：只对真实超分帧做一次，插帧帧继承锐利轮廓，
            // 且 after 模式下不必对 2n-1 帧全部跑一遍。纯 CPU，约 11ms/帧。
            var sharpenMode = _cfg.SharpenMode switch { "strong" => "strong", "off" => "off", _ => "edge" };
            var sharpenAmount = Math.Clamp(_cfg.SharpenAmount, 0, 1.5);
            if (sharpenMode != "off" && sharpenAmount <= 0.0001) sharpenMode = "off";
            var sharpenOn = sharpenMode != "off" && File.Exists(_engine.SharpenScript);
            if (sharpenMode != "off" && !sharpenOn)
                _emit(new PipelineEvent(1, "警告：引擎缺少 scripts/_deps/sharpen_rgba.py，本次跳过锐化（请更新便携包）", EventLevel.Warn));
            Step(1, sharpenMode == "off"
                ? "锐化：关闭"
                : $"锐化：{sharpenMode}（边缘 USM a={sharpenAmount:0.##}，SPAN 后 / 插帧前，约 11ms/帧）");

            // 自动模式：片源 + 显卡推导一次。判重后还会按真实比例再校正时隙率。
            if (_cfg.AutoParameters)
            {
                var profile = await AutoConfigService.DetectAsync(_cfg.SourcePath, _engine, ct,
                    srOff ? 1 : _cfg.OutputScale);
                foreach (var warning in profile.Warnings)
                    _emit(new PipelineEvent(1, "注意：" + warning, EventLevel.Warn));
                if (profile.SourceWidth > 0)
                {
                    AutoConfigService.Apply(profile, _cfg);
                    Step(1, "自动判定：" + string.Join("；", profile.Notes));
                }
            }

            async Task<ProbeInfo?> ProbeAsync(double slotFps)
            {
                var args = new[]
                {
                    "-u", _engine.ProbeScript,
                    "--src", _cfg.SourcePath,
                    "--slot-fps", Num(slotFps),
                    "--out-fps", Num(OutFps()),
                    "--shell"
                };
                var r = await ProcessRunner.RunTextAsync(
                    ProcessRunner.Create(_engine.Python, args, env: env),
                    line => Log(1, line), line => Log(1, line), ct);
                return r.Success ? ProbeInfo.Parse(r.StdOut) : null;
            }

            // ---------- 1/5 探源 ----------
            Step(1, "探源：读取分辨率 / 容器帧率 / 音轨时长，计算目标时隙数");
            var probe = await ProbeAsync(_cfg.SlotFps);
            if (probe == null) return Fail("探源失败：" + Tail());
            var info = probe;
            if (info.Width <= 0) return Fail("ffprobe 没拿到分辨率（检查便携包里的 ffprobe）");
            if (info.Target <= 0 && _cfg.ManualTarget > 0)
            {
                info.Target = _cfg.ManualTarget;
                Step(1, $"无音轨，使用手填 TARGET={info.Target}");
            }
            if (info.Target <= 0)
                return Fail("音轨时长读不到，无法计算目标帧数；请在高级参数里手填 TARGET");
            LastSource = _cfg.SourcePath;
            LastOutput = _cfg.OutputPath;
            LastContainerFps = info.ContainerFps;
            LastSkip = _cfg.Skip;
            Step(1, $"源 {info.Width}x{info.Height} @ {info.ContainerFps:F3} fps，音轨 {info.AudioSeconds:F3}s");
            Step(1, $"目标 {info.Target} 时隙，成片约 {(fgOn ? info.Target * 2 - 1 : info.Target)} 帧 @ {OutFps():F3} fps");

            // 输出分辨率按「输出倍率」统一（默认 2x=4K）；模型原生倍率由脚本内部
            // 先超到原生尺寸再 Lanczos 缩放到这里，故不同倍率模型共用同一管道。
            var model = ModelCatalog.Find(_cfg.Model);
            var scale = srOff ? 1 : Math.Clamp(_cfg.OutputScale, 1, 8);
            var w = Even(info.Width * scale);
            var h = Even(info.Height * scale);
            var mvw = ((w / 2) / 2) * 2;
            var mvh = ((h / 2) / 2) * 2;
            Step(1, srOff
                ? $"超分关闭：成片 {w}x{h}（= 源分辨率），光流 MV {mvw}x{mvh}"
                : $"模型 {model.Name}（原生 {model.Scale}x，{model.License}）→ 成片 {w}x{h}，光流 MV {mvw}x{mvh}");

            // ---------- 2/5 判重预扫 ----------
            var drops = Path.Combine(_work, "drops.txt");
            var dupInfo = Path.Combine(_work, "dupinfo.txt");
            if (_cfg.Rebuild || !File.Exists(drops) || !File.Exists(dupInfo))
            {
                Step(2, "判重预扫：96x54 灰度整片解码一次（首次约 2.5 分钟 / 30 分钟素材）");
                var ffArgs = new[]
                {
                    "-hide_banner", "-loglevel", "error", "-nostdin", "-i", _cfg.SourcePath, "-an",
                    "-vf", "scale=96:54:flags=area,format=gray", "-fps_mode", "passthrough",
                    "-f", "rawvideo", "-pix_fmt", "gray", "-"
                };
                var detEnv = new Dictionary<string, string>(env)
                {
                    ["SEEKED"] = "0",
                    ["DROP_OUT"] = drops,
                    ["INFO_OUT"] = dupInfo,
                    ["THRESH"] = Num(_cfg.DupThresh)
                };
                var rc = await ProcessRunner.RunPairAsync(
                    ProcessRunner.Create(_engine.Ffmpeg, ffArgs, env: env),
                    ProcessRunner.Create(_engine.Python, new[] { "-u", _engine.DetectScript }, env: detEnv, redirectStdIn: true),
                    line => Log(2, line), line => Log(2, line), line => Log(2, line), ct);
                if (rc.Any(x => x != 0) || !File.Exists(drops))
                    return Fail("判重预扫失败：" + Tail());
            }
            else Step(2, "判重预扫：复用缓存 " + drops + "（勾选强制重扫会重做）");

            var infoText = await File.ReadAllTextAsync(dupInfo);
            var mFrames = Regex.Match(infoText, @"frames=(\d+)");
            var mDups = Regex.Match(infoText, @"dups=(\d+)");
            if (!mFrames.Success) return Fail("判重预扫没报告总帧数");
            var nf = int.Parse(mFrames.Groups[1].Value, CultureInfo.InvariantCulture);
            var ndup = mDups.Success ? int.Parse(mDups.Groups[1].Value, CultureInfo.InvariantCulture) : 0;
            Step(2, $"源 {nf} 帧，判重 {ndup} 个（{100.0 * ndup / Math.Max(nf, 1):F3}%）");

            // 真实判重比例出来后校正时隙率：容器 29/30 的 24p 与 25p 只差 0.08 个百分点，
            // 只看 ffprobe 会猜错；判重率 + (TARGET - 去重真帧) 才能把两者分开。
            if (_cfg.AutoParameters && nf > 0)
            {
                var guess = AutoConfigService.GuessSlotFps(info.ContainerFps, info.AudioSeconds, nf, ndup);
                if (guess.Confidence >= 0.60 && Math.Abs(guess.Fps - _cfg.SlotFps) > 0.01)
                {
                    Step(2, $"自动校正：{guess.Reason} → 时隙率 {_cfg.SlotFps:0.##} 改为 {guess.Fps:0.##}");
                    _cfg.SlotFps = guess.Fps;
                    var reprobe = await ProbeAsync(_cfg.SlotFps);
                    if (reprobe == null) return Fail("重算 TARGET 失败：" + Tail());
                    info = reprobe;
                    if (info.Target <= 0 && _cfg.ManualTarget > 0) info.Target = _cfg.ManualTarget;
                    if (info.Target <= 0) return Fail("音轨时长读不到，无法计算目标帧数");
                    Step(2, $"TARGET 已随新时隙率重算：{info.Target} = {info.AudioSeconds:F3}s × {_cfg.SlotFps:0.##}");
                }
                else
                {
                    Step(2, $"自动校验：时隙率 {_cfg.SlotFps:0.##} 保持不变（置信度 {guess.Confidence:0.00}）");
                }
            }

            // 判重结论：只有确认重复帧是容器 pulldown 提起来的才允许删。
            // 静场 / 黑场 / 定格画面像素也几乎一样，但它们不是多余的原始帧，删了就是丢画面。
            var decision = AutoConfigService.EvaluateDup(
                info.ContainerFps, _cfg.SlotFps, nf, ndup, drops);
            Step(2, "判重结论：" + decision.Reason);
            Step(2, "  " + decision.Detail);
            var effectiveDrops = drops;
            if (!decision.Dedup)
            {
                var none = Path.Combine(_work, "drops_none.txt");
                await File.WriteAllTextAsync(none, "");
                effectiveDrops = none;
                Step(2, "证据不足 → 保留全部原始帧，生成 keep 时不删任何帧");
                // 不去重时让目标时隙数正好等于源帧数：既一帧不删，也避免 29.97 按
                // 整数/四舍五入换算带来的 2 帧端点偏移和 build_keep 的误报警告。
                if (_cfg.AutoParameters && info.AudioSeconds > 0 && Math.Abs(info.Target - nf) > 1)
                {
                    var exact = nf / info.AudioSeconds;
                    Step(2, $"原生帧对齐：时隙率 {_cfg.SlotFps:0.#####} 微调为 {exact:0.#####}");
                    _cfg.SlotFps = exact;
                    var reprobe = await ProbeAsync(_cfg.SlotFps);
                    if (reprobe == null) return Fail("重算 TARGET 失败：" + Tail());
                    info = reprobe;
                    Step(2, $"TARGET 已对齐源帧：{info.Target} = {nf}");
                }
            }

            // 目标帧数不能超过真实解码帧数：29.97 这类帧率即使按精确值算，取整也可能多 1 帧。
            if (info.Target > nf)
            {
                if (_cfg.AutoParameters && info.AudioSeconds > 0 && info.Target - nf > 2)
                {
                    var exact = nf / info.AudioSeconds;
                    Step(2, $"目标 {info.Target} 超过源帧 {nf}，自动时隙率改为 {exact:0.#####}");
                    _cfg.SlotFps = exact;
                    var reprobe = await ProbeAsync(_cfg.SlotFps);
                    if (reprobe == null) return Fail("重算 TARGET 失败：" + Tail());
                    info = reprobe;
                    Step(2, $"TARGET 已重算：{info.Target}");
                }
                else
                {
                    Step(2, $"目标 {info.Target} 比源帧 {nf} 多 {info.Target - nf} 帧（<0.1s），按源帧数截断");
                    info.Target = nf;
                }
            }

            // ---------- 3/5 生成 keep ----------
            var keep = Path.Combine(_work, $"keep_{Num(_cfg.SlotFps)}.txt");
            LastKeep = keep;
            Step(3, $"生成 keep 列表：按时间轴等分取帧，目标 {info.Target}");
            var keepRc = await ProcessRunner.RunTextAsync(ProcessRunner.Create(_engine.Python, new[]
            {
                "-u", _engine.KeepScript,
                "--drops", effectiveDrops, "--frames", nf.ToString(CultureInfo.InvariantCulture),
                "--src-fps", Num(info.ContainerFps), "--dst-fps", Num(_cfg.SlotFps),
                "--target", info.Target.ToString(CultureInfo.InvariantCulture),
                "--tol", Num(_cfg.Tol), "--out", keep
            }, env: env), line => Log(3, line), line => Log(3, line), ct);
            if (!keepRc.Success) return Fail("build_keep 失败：" + Tail());

            var nk = File.ReadAllLines(keep).Count(x => x.Trim().Length > 0);
            var isSeg = _cfg.IsSegment;
            var nfr = nk;
            if (isSeg) nfr = Math.Min(Math.Max(_cfg.Limit > 0 ? _cfg.Limit : nk - _cfg.Skip, 0), nk - _cfg.Skip);
            if (nfr <= 0) return Fail("段范围为空：SKIP 超出 keep 列表长度");
            var nOut = fgOn ? nfr * 2 - 1 : nfr;
            Step(3, $"keep {nk} 帧；本次输出 {nfr} 帧 → {(fgOn
                ? srOff ? $"插帧后 {nOut} 帧（源分辨率，无 SPAN）" : $"插帧后 {nOut} 帧（插帧在 SPAN{(fgBefore ? "前" : "后")}）"
                : "不插帧，直接输出 " + nOut + " 帧")}");

            // ---------- 4/5 主管道 ----------
            var pipelineEnv = new Dictionary<string, string>(env)
            {
                ["PYTHONPATH"] = _engine.VsDir,
                ["SRC"] = _cfg.SourcePath,
                ["MODEL"] = model.Id,
                ["MODELS_DIR"] = _engine.Models,
                ["KEEPLIST"] = keep,
                ["SKIP"] = _cfg.Skip.ToString(CultureInfo.InvariantCulture),
                ["LIMIT"] = nfr.ToString(CultureInfo.InvariantCulture),
                ["PLUGIN_DIR"] = _engine.Plugins,
                ["GPU"] = _cfg.Gpu.ToString(CultureInfo.InvariantCulture),
                ["CPU_FALLBACK"] = _cfg.CpuFallback ? "1" : "0",
                ["NS"] = _cfg.Ns.ToString(CultureInfo.InvariantCulture),
                ["IN_W"] = info.Width.ToString(CultureInfo.InvariantCulture),
                ["IN_H"] = info.Height.ToString(CultureInfo.InvariantCulture),
                ["OUT_W"] = w.ToString(CultureInfo.InvariantCulture),
                ["OUT_H"] = h.ToString(CultureInfo.InvariantCulture),
                ["STAT_EVERY"] = "50",
            };
            if (_cfg.FgProvider != "auto") pipelineEnv["FFX_FG_PROVIDER"] = _cfg.FgProvider;

            // 光流的 OpenCL 设备只作用于 flow 子进程：auto 自选 / dgpu 独显 / cpu 强制 CPU。
            // 混合显卡笔记本上 auto 可能落到核显，用户可切 dgpu 或 cpu 绕过。
            var flowEnv = new Dictionary<string, string>(pipelineEnv)
            {
                ["FLOW_OCL"] = string.IsNullOrWhiteSpace(_cfg.FlowOcl) ? "auto" : _cfg.FlowOcl.Trim()
            };

            // before 模式：FLOW/FG 在源分辨率跑（1920x1080），MV 取源的一半；
            // after 模式：在超分后的分辨率跑（4K）。both 输出 2n-1 帧给下游。
            var fw = fgBefore ? info.Width : w;
            var fh = fgBefore ? info.Height : h;
            var fmvw = ((fw / 2) / 2) * 2;
            var fmvh = ((fh / 2) / 2) * 2;
            var flowArgs = new[]
            {
                "-u", _engine.FlowScript,
                "--width", fw.ToString(), "--height", fh.ToString(),
                "--mv-width", fmvw.ToString(), "--mv-height", fmvh.ToString(),
                "--cut-thresh", Num(_cfg.CutThresh)
            };
            var frameMs = (1000.0 / _cfg.SlotFps).ToString("0.####", CultureInfo.InvariantCulture);
            var fgArgs = new[] { "--stream", fw.ToString(), fh.ToString(), fmvw.ToString(), fmvh.ToString(), frameMs };

            var encArgs = new List<string>
            {
                "-hide_banner", "-nostdin", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgba", "-s", $"{w}x{h}",
                "-r", Num(OutFps()), "-i", "-"
            };
            var audio = _cfg.MixedAudio && info.AudioSeconds > 0;
            if (_cfg.MixedAudio && !audio) Step(4, "源无音轨，跳过音轨映射与同步验收");
            if (audio)
            {
                if (isSeg)
                {
                    // 段模式只输出 nfr 帧，音轨必须按同样的时间窗裁切，否则整片音轨会被
                    // 原样塞进几帧的视频里：同步验收必然失败，且 AAC 重编码整片要几分钟。
                    var keepLines = await File.ReadAllLinesAsync(keep);
                    var idx = Math.Clamp(_cfg.Skip, 0, Math.Max(0, keepLines.Length - 1));
                    var baseFrame = int.TryParse(keepLines[idx].Trim(), out var bf) ? bf : _cfg.Skip;
                    var startSec = baseFrame / Math.Max(info.ContainerFps, 0.001);
                    var durSec = nfr / Math.Max(_cfg.SlotFps, 0.001);
                    encArgs.AddRange(new[]
                    {
                        "-ss", startSec.ToString("0.######", CultureInfo.InvariantCulture),
                        "-t", durSec.ToString("0.######", CultureInfo.InvariantCulture),
                        "-i", _cfg.SourcePath, "-map", "0:v:0", "-map", "1:a?",
                        "-c:a", "aac", "-b:a", "192k"
                    });
                    Step(4, $"段模式音轨：{startSec:F3}s 起裁 {durSec:F3}s → AAC 重编码（仅调试用）");
                }
                else
                {
                    encArgs.AddRange(new[] { "-i", _cfg.SourcePath, "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy" });
                }
            }
            // 10-bit 输出：默认关，保持原 8-bit 行为；开启后 amf 用 p010le，libx264 用 yuv420p10le。
            var tenBit = _cfg.Output10Bit;
            var amf = _cfg.Encoder is "av1_amf" or "hevc_amf";
            var vfFmt = !tenBit ? "yuv420p" : amf ? "p010le" : "yuv420p10le";
            encArgs.AddRange(new[]
            {
                "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=" + vfFmt,
                "-c:v", _cfg.Encoder
            });
            if (amf)
            {
                encArgs.AddRange(new[]
                {
                    "-usage", "transcoding", "-quality", "quality", "-rc", "vbr_peak",
                    "-b:v", _cfg.Bitrate, "-maxrate", MaxRate(_cfg.Bitrate),
                    "-g", Math.Max(1, (int)Math.Round(OutFps() * 5)).ToString(),
                    "-pix_fmt", vfFmt
                });
                if (tenBit) encArgs.AddRange(new[] { "-bitdepth", "10" });
            }
            encArgs.AddRange(new[]
            {
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                _cfg.OutputPath
            });

            // 超分引擎选择：ncnn（默认，便携包自带）/ rocm-fast（RealPLKSR C++/HIP，
            // 便携包自带 rsr.exe+权重，rsr.exe 内置 --worker 直接取帧，无 Python 进程；
            // HIP 运行时复用系统驱动）/ rocm（RealPLKSR PyTorch，需外部 python+torch+spandrel）。
            // 缺依赖逐级回退到 ncnn。
            var useRocm = !srOff && ModelCatalog.IsRocm(_cfg.SuperResEngine);
            var useRocmFast = !srOff && _cfg.SuperResEngine == "rocm-fast";
            string spanScript = _engine.NcnnSpanScript;
            string spanPython = _engine.Python;
            if (srOff) Step(4, "超分：关闭，跳过模型/权重检查与 SPAN 进程（源分辨率直通）");
            if (useRocmFast)
            {
                var stWeight = Path.Combine(_engine.Models, "realplksr", "2xRealPLKSR.safetensors");
                var fastFiles = new[]
                {
                    _engine.RsrExe, _engine.RocBlasDll, _engine.LibHipBlasLt,
                    _engine.LibTensileLiteHost, _engine.OrigamiDll, stWeight,
                };
                var missingFast = fastFiles.Where(f => !File.Exists(f)).ToList();
                if (missingFast.Count > 0 || !Directory.Exists(_engine.RocBlasLibraryDir))
                {
                    if (!Directory.Exists(_engine.RocBlasLibraryDir)) missingFast.Add(_engine.RocBlasLibraryDir);
                    _emit(new PipelineEvent(4, "ROCm-fast 引擎缺依赖，本次回退 ncnn（请更新到 v6 便携包）。"
                        + " 缺：" + string.Join("、", missingFast), EventLevel.Warn));
                    useRocm = false; useRocmFast = false;
                }
                else
                {
                    // rsr.exe 内置 --worker：按环境变量自行取帧/推理/输出，无 Python 中转。
                    Step(4, "超分引擎：ROCm-fast / RealPLKSR 2x（C++/HIP worker，自带 rocBLAS，无 Python，约 0.5s/帧）");
                }
            }
            else if (useRocm)
            {
                var rocmPy = string.IsNullOrWhiteSpace(_cfg.RocmPython) ? "C:\\remv\\Scripts\\python.exe" : _cfg.RocmPython.Trim();
                var weight = Path.Combine(_engine.Models, "realplksr", "2x_realplksr_mssim_pretrain.pth");
                if (!File.Exists(rocmPy) || !File.Exists(_engine.RocmPlksrScript) || !File.Exists(weight))
                {
                    _emit(new PipelineEvent(4, "ROCm 引擎缺依赖（python/脚本/权重），本次回退 ncnn。"
                        + $" 需：{rocmPy}、{_engine.RocmPlksrScript}、{weight}", EventLevel.Warn));
                    useRocm = false;
                }
                else
                {
                    spanPython = rocmPy;
                    spanScript = _engine.RocmPlksrScript;
                    Step(4, "超分引擎：ROCm / RealPLKSR 2x（PyTorch，非 GAN，MSSIM 预训练），python=" + rocmPy);
                }
            }
            if (!useRocm && !srOff)
            {
                // ncnn 路径：优先 vsncnn/ONNX（实测比 ncnn 快约 20%），
                // 但仅在脚本与该模型的 ONNX 都齐备时启用；否则回退到 ncnn .param/.bin。
                var onnxName = OnnxScript.ModelToOnnx(model.Id);
                var onnxPath = onnxName is null ? "" : Path.Combine(_engine.Models, onnxName);
                var useOnnx = !string.IsNullOrEmpty(onnxPath)
                    && File.Exists(_engine.OnnxSpanScript) && File.Exists(onnxPath);
                spanScript = useOnnx ? _engine.OnnxSpanScript : _engine.NcnnSpanScript;
                spanPython = _engine.Python;
                Step(4, useOnnx
                    ? $"超分引擎：vsncnn/ONNX（{Path.GetFileName(onnxPath)}，快约 20%）"
                    : "超分引擎：ncnn（ONNX 不可用，回退 .param/.bin）");
            }

            // SPAN 进程：after/off 从源片按 keep 取帧（LIMIT=nfr）；
            // before 改成从 stdin 取 FG 插帧后的 2n-1 帧（INPUT_STDIN=1，LIMIT=nOut）。
            var spanEnv = new Dictionary<string, string>(pipelineEnv);
            if (useRocmFast)
            {
                // rocblas kernel cache 落到 engine 下，避免写用户 HOME（原 Python 桥接也这么做）。
                var rocblasCache = Path.Combine(_engine.Root, ".rocblas_cache");
                try { Directory.CreateDirectory(rocblasCache); } catch { }
                spanEnv["ROCBLAS_CACHE_DIR"] = rocblasCache;
            }
            if (fgBefore)
            {
                spanEnv["INPUT_STDIN"] = "1";
                spanEnv["LIMIT"] = nOut.ToString(CultureInfo.InvariantCulture);
            }
            if (useRocm)
            {
                // ROCm worker 用 ffmpeg 取帧；给它显式路径和权重路径。
                spanEnv["FFMPEG"] = _engine.Ffmpeg;
                if (useRocmFast)
                {
                    // C++/HIP worker 从环境变量读 safetensors 权重；HIP PATH 走系统默认。
                    spanEnv["RSR_EXE"] = _engine.RsrExe;
                    spanEnv["RSR_WEIGHT"] = Path.Combine(_engine.Models, "realplksr", "2xRealPLKSR.safetensors");
                }
                else
                {
                    spanEnv["PLKSR_WEIGHT"] = Path.Combine(_engine.Models, "realplksr", "2x_realplksr_mssim_pretrain.pth");
                }
            }
            // rocm-fast：直接起 rsr.exe --worker（无 Python）；其余引擎仍走 python -u <script>。
            ProcessStartInfo? spanPsi = srOff ? null : useRocmFast
                ? ProcessRunner.Create(_engine.RsrExe, new[] { "--worker" }, env: spanEnv, redirectStdIn: fgBefore)
                : ProcessRunner.Create(spanPython, new[] { "-u", spanScript }, env: spanEnv, redirectStdIn: fgBefore);
            ProcessStartInfo? sharpenPsi = null;
            if (sharpenOn)
            {
                var sharpenEnv = new Dictionary<string, string>(pipelineEnv)
                {
                    ["SHARPEN_MODE"] = sharpenMode,
                    ["SHARPEN_AMOUNT"] = sharpenAmount.ToString("0.####", CultureInfo.InvariantCulture),
                };
                sharpenPsi = ProcessRunner.Create(_engine.Python, new[] { "-u", _engine.SharpenScript },
                    env: sharpenEnv, redirectStdIn: true);
            }
            var encPsi = ProcessRunner.Create(_engine.Ffmpeg, encArgs, env: pipelineEnv, redirectStdIn: true);

            List<ProcessStartInfo> psis;
            string[] labels;
            int fgIndex;   // FG 在链中的位置，用于致命错误检测
            var sharpText = sharpenOn ? "SHARPEN → " : "";
            // 关闭超分时链首发帧必须是 source_rgba（源分辨率直通），不能是 SPAN。
            var sourcePsi = ProcessRunner.Create(_engine.Python, new[] { "-u", _engine.SourceScript },
                env: pipelineEnv);
            if (srOff)
            {
                if (!fgOn)
                {
                    psis = sharpenOn
                        ? new List<ProcessStartInfo> { sourcePsi, sharpenPsi!, encPsi }
                        : new List<ProcessStartInfo> { sourcePsi, encPsi };
                    labels = sharpenOn ? new[] { "source", "sharpen", "enc" } : new[] { "source", "enc" };
                    fgIndex = -1;
                    Step(4, $"管线：SOURCE({w}x{h}) → {sharpText}ENC（{nfr} 帧 @ {OutFps():0.####} fps，无超分/无插帧）");
                }
                else if (fgBefore)
                {
                    psis = new List<ProcessStartInfo>
                    {
                        sourcePsi,
                        ProcessRunner.Create(_engine.Python, flowArgs, env: flowEnv, redirectStdIn: true),
                        ProcessRunner.Create(_engine.FsrExe, fgArgs, env: pipelineEnv, redirectStdIn: true),
                    };
                    if (sharpenOn) psis.Add(sharpenPsi!);
                    psis.Add(encPsi);
                    labels = sharpenOn
                        ? new[] { "source", "flow", "fg", "sharpen", "enc" }
                        : new[] { "source", "flow", "fg", "enc" };
                    fgIndex = 2;
                    Step(4, $"管线：SOURCE({w}x{h}) → FLOW → FG → {sharpText}ENC（{nOut} 帧 @ {OutFps():0.####} fps，无超分）");
                }
                else
                {
                    psis = new List<ProcessStartInfo> { sourcePsi };
                    if (sharpenOn) psis.Add(sharpenPsi!);
                    psis.Add(ProcessRunner.Create(_engine.Python, flowArgs, env: flowEnv, redirectStdIn: true));
                    psis.Add(ProcessRunner.Create(_engine.FsrExe, fgArgs, env: pipelineEnv, redirectStdIn: true));
                    psis.Add(encPsi);
                    labels = sharpenOn
                        ? new[] { "source", "sharpen", "flow", "fg", "enc" }
                        : new[] { "source", "flow", "fg", "enc" };
                    fgIndex = sharpenOn ? 3 : 2;
                    Step(4, $"管线：SOURCE({w}x{h}) → {sharpText}FLOW → FG → ENC（{nOut} 帧 @ {OutFps():0.####} fps，无超分）");
                }
            }
            else if (fgMode == "off")
            {
                psis = sharpenOn
                    ? new List<ProcessStartInfo> { spanPsi!, sharpenPsi!, encPsi }
                    : new List<ProcessStartInfo> { spanPsi!, encPsi };
                labels = sharpenOn ? new[] { "span", "sharpen", "enc" } : new[] { "span", "enc" };
                fgIndex = -1;
                Step(4, $"管线：SPAN → {sharpText}ENC（{nfr} 帧 @ {OutFps():0.####} fps，无插帧）");
            }
            else if (fgBefore)
            {
                // SOURCE(源分辨率) → FLOW → FG → SPAN(stdin 逐帧超分) → SHARPEN → ENC
                psis = new List<ProcessStartInfo>
                {
                    sourcePsi,
                    ProcessRunner.Create(_engine.Python, flowArgs, env: flowEnv, redirectStdIn: true),
                    ProcessRunner.Create(_engine.FsrExe, fgArgs, env: pipelineEnv, redirectStdIn: true),
                    spanPsi!,
                };
                if (sharpenOn) psis.Add(sharpenPsi!);
                psis.Add(encPsi);
                labels = sharpenOn
                    ? new[] { "source", "flow", "fg", "span", "sharpen", "enc" }
                    : new[] { "source", "flow", "fg", "span", "enc" };
                fgIndex = 2;
                Step(4, $"管线：SOURCE({info.Width}x{info.Height}) → FLOW → FG → SPAN(stdin 逐帧超分) → {sharpText}ENC（{nOut} 帧 @ {OutFps():0.####} fps）");
            }
            else
            {
                // SPAN(超分) → SHARPEN → FLOW(4K) → FG → ENC
                psis = new List<ProcessStartInfo> { spanPsi! };
                if (sharpenOn) psis.Add(sharpenPsi!);
                psis.Add(ProcessRunner.Create(_engine.Python, flowArgs, env: flowEnv, redirectStdIn: true));
                psis.Add(ProcessRunner.Create(_engine.FsrExe, fgArgs, env: pipelineEnv, redirectStdIn: true));
                psis.Add(encPsi);
                labels = sharpenOn
                    ? new[] { "span", "sharpen", "flow", "fg", "enc" }
                    : new[] { "span", "flow", "fg", "enc" };
                fgIndex = sharpenOn ? 3 : 2;
                Step(4, $"管线：SPAN → {sharpText}FLOW({w}x{h}) → FG → ENC（{nOut} 帧 @ {OutFps():0.####} fps）");
            }

            if (_cfg.DryRun)
            {
                Step(4, "DRYRUN：仅预览命令，不执行（前三步已实际完成）");
                for (var i = 0; i < psis.Count; i++)
                    Log(4, labels[i] + ": " + Format(psis[i]));
                return new RunOutcome(true, "预览完成");
            }

            using var runCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            _stageErr.Clear();
            void OnErr(int i, string line)
            {
                // 每个阶段留自己的尾部缓冲，失败时才能定位真正的崩溃阶段。
                if (!_stageErr.TryGetValue(i, out var stageBuf))
                    _stageErr[i] = stageBuf = new List<string>();
                stageBuf.Add(line);
                if (stageBuf.Count > StageErrKeep) stageBuf.RemoveAt(0);

                if (i == fgIndex && (line.Contains("frame index mismatch", StringComparison.OrdinalIgnoreCase)
                               || Regex.IsMatch(line, @"\bERROR\b", RegexOptions.IgnoreCase))
                    && !fatalFg)
                {
                    fatalFg = true;
                    Step(4, "FG 致命错误，终止整条管道：" + line);
                    runCts.Cancel();
                }
                if (Regex.IsMatch(line, @"\berror\b|\bfail\b|Error|失败", RegexOptions.IgnoreCase))
                    _emit(new PipelineEvent(4, $"[{labels[i]}] {line}", EventLevel.Warn));
                else Log(4, $"[{labels[i]}] {line}");
            }
            void OnOut(string line)
            {
                Log(4, line);
                var pm = Regex.Match(line, @"span:\s*(\d+)/(\d+)");
                if (pm.Success && int.TryParse(pm.Groups[1].Value, out var cur) &&
                    int.TryParse(pm.Groups[2].Value, out var tot) && tot > 0)
                    _emit(new PipelineEvent(4, line, EventLevel.Info, 60.0 + 40.0 * cur / tot));
            }

            // before 模式超分量翻倍（2n-1 帧），耗时约为 after 的 2 倍。
            var spanFrames = fgBefore ? nOut : nfr;
            var spanSecPerFrame = useRocmFast ? 0.5 : useRocm ? 0.79 : 0.198;  // C++HIP / PyTorch / ncnn 实测
            Step(4, srOff
                ? $"生产：{nfr} 帧 → {nOut} 帧（{w}x{h}），超分关闭，无推理耗时"
                : $"生产：{nfr} 帧 → {nOut} 帧，超分侧 {spanFrames} 帧，预估 {spanFrames * spanSecPerFrame / 60:F0} 分钟");
            var t0 = DateTime.Now;
            var codes = await ProcessRunner.RunChainAsync(psis, OnErr, OnOut, runCts.Token);
            var elapsed = DateTime.Now - t0;
            Step(4, $"{psis.Count} 段管道结束 rc=[{string.Join(",", codes)}] 用时 {elapsed.TotalMinutes:F1} 分钟");
            if (codes.Any(x => x != 0))
            {
                // 首段（视频生产端：span/source）崩溃 + 整链秒级结束 = 启动即断流，可安全重试。
                // 音频是独立 -c:a copy，不受影响，所以成片会只剩音轨；这类失败不应归咎于源片或参数。
                LastFailureEarly = !fatalFg && codes[0] != 0 && elapsed.TotalSeconds < 60;
                return Fail(DescribeChainFailure(codes, labels));
            }

            // ---------- 5/5 验收 ----------
            Step(5, $"验收：帧数 {(fgOn ? "2n-1" : "n")} 与音画同步");
            // 一次 ffprobe 同时取帧数、成片真实帧率与视频流时长。
            // 旧版只用「帧数 ÷ 配置帧率」算视频时长，成片实际写成 48fps 时仍报同步 PASS。
            var count = await ProcessRunner.RunTextAsync(ProcessRunner.Create(_engine.Ffprobe, new[]
            {
                "-v", "error", "-count_frames", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_frames,avg_frame_rate,r_frame_rate,duration",
                "-of", "default=nw=1", _cfg.OutputPath
            }), ct: ct);
            var vf = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var line in count.StdOut.Split('\n'))
            {
                var kv = line.Trim().Split('=', 2);
                if (kv.Length == 2) vf[kv[0]] = kv[1];
            }
            var vn = int.TryParse(vf.GetValueOrDefault("nb_read_frames"), NumberStyles.Integer,
                CultureInfo.InvariantCulture, out var parsedFrames) ? parsedFrames : 0;
            var actualFps = Frac(vf.GetValueOrDefault("avg_frame_rate"));
            if (actualFps <= 0) actualFps = Frac(vf.GetValueOrDefault("r_frame_rate"));
            var streamVideoSec = double.TryParse(vf.GetValueOrDefault("duration"), NumberStyles.Float,
                CultureInfo.InvariantCulture, out var parsedVideoSec) ? parsedVideoSec : 0;
            var expected = nOut;
            var passFrames = vn == expected;
            _emit(new PipelineEvent(5,
                $"帧数：{nfr} → {vn}（期望 {(fgOn ? "2n-1" : "n")}={expected}）[{(passFrames ? "PASS" : "FAIL")}]",
                passFrames ? EventLevel.Success : EventLevel.Error));
            if (!passFrames) return Fail("帧数不符：多 1 = warm-up 泄漏，少 1 = 末次 flush 丢了");

            var passFps = actualFps > 0 && Math.Abs(actualFps - OutFps()) <= Math.Max(0.05, OutFps() * 0.001);
            _emit(new PipelineEvent(5,
                $"帧率：成片 {actualFps:F3} / 期望 {OutFps():F3} fps [{(passFps ? "PASS" : "FAIL")}]",
                passFps ? EventLevel.Success : EventLevel.Error));
            if (!passFps)
                return Fail($"成片帧率不符：{actualFps:F3} fps（期望 {OutFps():F3}），请核对时隙率/编码参数");

            if (audio)
            {
                // 段模式裁过的 AAC 在 Matroska 里 stream.duration 常为 N/A，回退到源音轨
                // 时长会误报成整片。先读流时长，拿不到就读输出容器时长（已含音轨尾帧）。
                var dur = await ProcessRunner.RunTextAsync(ProcessRunner.Create(_engine.Ffprobe, new[]
                {
                    "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration",
                    "-of", "csv=p=0", _cfg.OutputPath
                }), ct: ct);
                var ad = dur.StdOut.Trim();
                if (!double.TryParse(ad, NumberStyles.Float, CultureInfo.InvariantCulture, out var av))
                {
                    var fmt = await ProcessRunner.RunTextAsync(ProcessRunner.Create(_engine.Ffprobe, new[]
                    {
                        "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", _cfg.OutputPath
                    }), ct: ct);
                    av = double.TryParse(fmt.StdOut.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var fv)
                        ? fv : info.AudioSeconds;
                }
                var audioSec = av;
                var videoSec = streamVideoSec > 0 ? streamVideoSec : vn / Math.Max(actualFps, 0.001);
                var diff = videoSec - audioSec;
                var passAudio = Math.Abs(diff) <= 0.100;
                _emit(new PipelineEvent(5,
                    $"同步：视频 {videoSec:F3}s / 音频 {audioSec:F3}s，差 {diff:+.3f}s [{(passAudio ? "PASS" : "FAIL 超过 100ms")}]",
                    passAudio ? EventLevel.Success : EventLevel.Error));
                if (passAudio) Finish();
                return new RunOutcome(passAudio, passAudio ? "完成，全部验收通过" : "同步验收未通过");
            }

            Finish();
            return new RunOutcome(true, "完成，帧数验收通过");
        }
        catch (OperationCanceledException)
        {
            if (fatalFg)
                return Fail("FSR 插帧失败：frame index mismatch（FG 落在核显上）。已终止管道，未写出有效成片。请把 fsr_framegen.exe 绑定到独显后重试。");
            return new RunOutcome(false, "已取消");
        }
        catch (Exception ex)
        {
            return Fail("异常：" + ex.Message + Environment.NewLine + Tail());
        }
    }

    /// <summary>段模式的内容级核对；段起点秒 = keep[SKIP] / 容器帧率。</summary>
    public async Task<string> VerifyAlignAsync(CancellationToken ct = default)
    {
        if (!File.Exists(LastKeep) || LastContainerFps <= 0) return "请先完整跑一次管线。";
        var lines = File.ReadAllLines(LastKeep);
        var idx = Math.Min(LastSkip, lines.Length - 1);
        if (!int.TryParse(lines[idx], out var frame)) return "keep 列表读取失败。";
        var srcBase = frame / LastContainerFps;
        var r = await ProcessRunner.RunTextAsync(ProcessRunner.Create(_engine.Python, new[]
        {
            "-u", _engine.VerifyAlignScript,
            "--out", LastOutput, "--src", LastSource, "--keep", LastKeep,
            "--src-base", srcBase.ToString("0.####", CultureInfo.InvariantCulture)
        }, env: BaseEnv()), ct: ct);
        return r.StdOut + r.StdErr;
    }

    public async Task<string> SyncProbeAsync(CancellationToken ct = default)
    {
        if (!File.Exists(LastKeep)) return "请先完整跑一次管线。";
        var r = await ProcessRunner.RunTextAsync(ProcessRunner.Create(_engine.Python, new[]
        {
            "-u", _engine.SyncProbeScript,
            "--out", LastOutput, "--src", LastSource, "--keep", LastKeep, "--points", "7"
        }, env: BaseEnv()), ct: ct);
        return r.StdOut + r.StdErr;
    }

    private Dictionary<string, string> BaseEnv()
    {
        var bin = Path.Combine(_engine.Root, "bin");
        var py = Path.Combine(_engine.Root, "python");
        var path = Environment.GetEnvironmentVariable("PATH") ?? "";
        return new Dictionary<string, string>
        {
            ["PATH"] = bin + Path.PathSeparator + py + Path.PathSeparator + path,
            ["FFPROBE"] = _engine.Ffprobe,
        };
    }

    private void Step(int step, string message) =>
        _emit(new PipelineEvent(step, message, EventLevel.Info, (step - 1) * 20.0));

    private void Log(int step, string message)
    {
        if (string.IsNullOrWhiteSpace(message)) return;
        if (_tail.Count >= 120) _tail.RemoveAt(0);
        _tail.Add(message);
        _emit(new PipelineEvent(step, message));
    }

    private void Finish() =>
        _emit(new PipelineEvent(5, "验收完成", EventLevel.Success, 100));

    private RunOutcome Fail(string message) =>
        new(false, message);

    private string Tail() => string.Join(Environment.NewLine, _tail.TakeLast(12));

    /// <summary>
    /// 管道失败诊断：给出每段的退出码与各失败阶段自己的 stderr 尾部。
    /// 关键：不能只看全局 Tail()——末级 enc 因为音轨 copy 最后收尾，日志量最大，
    /// 会把上游（ncnn span 等）真正的启动崩溃信息挤出最后 12 行，误导排障。
    /// </summary>
    private string DescribeChainFailure(int[] codes, string[] labels)
    {
        var lines = new List<string>();
        lines.Add("主管道失败：各段退出码 [" + string.Join(", ", codes.Select((c, i) => $"{labels[i]}={c}")) + "]");
        var bad = Enumerable.Range(0, codes.Length).Where(i => codes[i] != 0).ToArray();
        foreach (var i in bad)
        {
            lines.Add($"—— 阶段 [{labels[i]}] 退出码 {codes[i]} 的 stderr 尾部 ——");
            if (_stageErr.TryGetValue(i, out var buf) && buf.Count > 0)
                lines.AddRange(buf.Skip(Math.Max(0, buf.Count - StageErrKeep)));
            else
                lines.Add("(该阶段无 stderr 输出，可能为启动即崩溃 / DLL 缺失)");
        }
        return string.Join(Environment.NewLine, lines);
    }

    private static int Even(int v) => v / 2 * 2;

    private static string Num(double v) => v.ToString("0.######", CultureInfo.InvariantCulture);

    private static double Frac(string? s)
    {
        if (string.IsNullOrWhiteSpace(s)) return 0;
        var parts = s!.Split('/');
        if (parts.Length == 2 &&
            double.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out var n) &&
            double.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out var d) &&
            d != 0) return n / d;
        return double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : 0;
    }

    private static string MaxRate(string bitrate)
    {
        var m = Regex.Match(bitrate.Trim(), @"^(\d+(?:\.\d+)?)\s*([MmKk])?$");
        if (!m.Success) return bitrate;
        var v = double.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture) * 1.5;
        var unit = m.Groups[2].Value.ToUpperInvariant() == "K" ? "K" : "M";
        return $"{Math.Round(v, 1):0.#}{unit}";
    }

    private static string Format(ProcessStartInfo psi)
    {
        static string Q(string s) => s.Any(char.IsWhiteSpace) ? "\"" + s + "\"" : s;
        return Q(psi.FileName) + " " + string.Join(" ", psi.ArgumentList.Select(Q));
    }
}
