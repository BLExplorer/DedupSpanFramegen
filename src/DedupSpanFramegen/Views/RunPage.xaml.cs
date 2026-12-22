using System.Collections.ObjectModel;
using System.Diagnostics;
using DedupSpanFramegen.Models;
using DedupSpanFramegen.Services;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.Storage.Pickers;

namespace DedupSpanFramegen.Views;

public sealed partial class RunPage : UserControl
{
    public static RunPage? Instance { get; private set; }

    public ObservableCollection<string> Logs { get; } = new();
    private readonly AppSettings _cfg = AppState.Settings;
    private readonly DispatcherQueue _ui;
    private CancellationTokenSource? _cts;
    private PipelineService? _service;
    private string? _autoDetectedSource;
    private bool _running;
    private bool _uiReady;   // XAML 初始化 IsChecked 时不要提前跑 ReadUi
    private bool _syncingSegment;
    private bool _refreshingModels;  // 重建模型下拉时不要触发 ReadUi/Save
    private string _lastNcnnModel = ModelCatalog.Default.Id;  // 切到 ROCm 前用的 ncnn 模型，切回来时恢复

    private static string RunLogPath => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "DedupSpanFramegen", "run.log");

    // 引擎下拉索引 <-> 配置值：0=ncnn / 1=rocm(PyTorch) / 2=rocm-fast(C++HIP) / 3=off(关闭超分)。
    private static string EngineByIndex(int idx) => idx switch { 1 => "rocm", 2 => "rocm-fast", 3 => "off", _ => "ncnn" };
    private static int IndexByEngine(string? engine) => engine switch { "rocm" => 1, "rocm-fast" => 2, "off" => 3, _ => 0 };
    private static bool IsRocmEngine(string? engine) => ModelCatalog.IsRocm(engine);

    public RunPage()
    {
        InitializeComponent();
        Instance = this;
        _ui = DispatcherQueue.GetForCurrentThread();
        RefreshModelList(IsRocmEngine(_cfg.SuperResEngine) ? ModelCatalog.RocmModelId : _cfg.Model);
        _uiReady = true;
        Loaded += RunPage_Loaded;
    }

    /// <summary>按当前引擎重建模型下拉；preferredId 不可用时退回列表第一项。</summary>
    private void RefreshModelList(string? preferredId)
    {
        // 关闭超分时保持原模型列表与选择不变（控件禁用），重新启用时直接恢复。
        if (EngineCombo.SelectedIndex == 3) return;
        _refreshingModels = true;
        try
        {
            var engine = EngineByIndex(EngineCombo.SelectedIndex);
            var models = ModelCatalog.ForEngine(engine);
            ModelCombo.Items.Clear();
            foreach (var m in models)
                ModelCombo.Items.Add(new ComboBoxItem { Content = m.Label, Tag = m.Id });

            var target = models.Any(m => m.Id.Equals(preferredId, StringComparison.OrdinalIgnoreCase))
                ? preferredId!
                : models[0].Id;
            for (var i = 0; i < ModelCombo.Items.Count; i++)
                if ((ModelCombo.Items[i] as ComboBoxItem)?.Tag as string == target)
                { ModelCombo.SelectedIndex = i; break; }
        }
        finally { _refreshingModels = false; }
    }

    private void RunPage_Loaded(object sender, RoutedEventArgs e)
    {
        SourceBox.Text = _cfg.SourcePath;
        OutputBox.Text = _cfg.OutputPath;
        SlotFpsBox.Value = _cfg.SlotFps;
        OutFpsBox.Value = _cfg.OutFps;
        BitrateBox.Text = _cfg.Bitrate;
        ScaleBox.Value = _cfg.OutputScale > 0 ? _cfg.OutputScale : 2;
        RocmPythonBox.Text = _cfg.RocmPython;
        EngineCombo.SelectedIndex = IndexByEngine(_cfg.SuperResEngine);
        RefreshModelList(_cfg.Model);
        UpdateEngineNote();
        UpdateModelNote();
        EncoderCombo.SelectedIndex = _cfg.Encoder switch
        {
            "hevc_amf" => 1, "libx264" => 2, _ => 0
        };
        FgCombo.SelectedIndex = _cfg.FgProvider switch
        {
            "fsr3" => 1, "ml" => 2, _ => 0
        };
        FgModeCombo.SelectedIndex = _cfg.FgMode switch { "before" => 1, "off" => 2, _ => 0 };
        SharpenModeCombo.SelectedIndex = _cfg.SharpenMode switch { "strong" => 1, "off" => 2, _ => 0 };
        SharpenAmountBox.Value = Math.Clamp(_cfg.SharpenAmount, 0, 1.5);
        TenBitCheck.IsChecked = _cfg.Output10Bit;
        AudioCheck.IsChecked = _cfg.MixedAudio;
        GpuBox.Value = _cfg.Gpu;
        CpuFallbackCheck.IsChecked = _cfg.CpuFallback;
        FlowOclBox.SelectedIndex = _cfg.FlowOcl switch { "dgpu" => 1, "cpu" => 2, _ => 0 };
        NsBox.Value = _cfg.Ns;
        TolBox.Value = _cfg.Tol;
        DupBox.Value = _cfg.DupThresh;
        CutBox.Value = _cfg.CutThresh;
        SkipBox.Value = _cfg.Skip;
        LimitBox.Value = _cfg.Limit;
        _syncingSegment = true;
        try { SegSecondsBox.Value = _cfg.Limit > 0 ? Math.Round(_cfg.Limit / Math.Max(1, _cfg.SlotFps), 2) : 0; }
        finally { _syncingSegment = false; }
        TargetBox.Value = _cfg.ManualTarget;
        RebuildCheck.IsChecked = _cfg.Rebuild;
        DryCheck.IsChecked = _cfg.DryRun;
        AutoCheck.IsChecked = _cfg.AutoParameters;
        RefreshEngineStatus();
        Append("提示：自动判定已默认开启；选片后会推导时隙率 / 码率 / 编码器 / FG 后端，判重后再校正一次。");
        if (_cfg.AutoParameters && File.Exists(_cfg.SourcePath)) _ = AutoDetectAsync(quiet: true);
    }

    private void Page_Unloaded(object sender, RoutedEventArgs e)
    {
        if (!_running) ReadUi();
        _cfg.Save();
    }

    private void RefreshEngineStatus()
    {
        var engine = EngineLayout.Locate(_cfg.EngineRoot);
        AppState.Engine = engine;
        if (engine == null)
        {
            EngineStatus.Severity = Microsoft.UI.Xaml.Controls.InfoBarSeverity.Error;
            EngineStatus.Message = "未找到便携包引擎。请在「引擎设置」里选择引擎目录（含 bin / python / scripts / models）。";
            return;
        }
        var missing = engine.Missing(_cfg.Model, _cfg.SuperResEngine);
        if (missing.Count == 0)
        {
            EngineStatus.Severity = Microsoft.UI.Xaml.Controls.InfoBarSeverity.Success;
            EngineStatus.Message = "就绪：" + engine.Root;
        }
        else
        {
            EngineStatus.Severity = Microsoft.UI.Xaml.Controls.InfoBarSeverity.Warning;
            EngineStatus.Message = engine.Root + " 缺少：" + string.Join("、", missing);
        }
    }

    private void ReadUi()
    {
        _cfg.SourcePath = SourceBox.Text.Trim();
        _cfg.OutputPath = OutputBox.Text.Trim();
        _cfg.SlotFps = SlotFpsBox.Value;
        _cfg.OutFps = OutFpsBox.Value;
        _cfg.Bitrate = BitrateBox.Text.Trim();
        if ((ModelCombo.SelectedItem as ComboBoxItem)?.Tag is string mid) _cfg.Model = mid;
        _cfg.OutputScale = Math.Clamp((int)(ScaleBox.Value > 0 ? ScaleBox.Value : 2), 1, 8);
        _cfg.SuperResEngine = EngineByIndex(EngineCombo.SelectedIndex);
        _cfg.RocmPython = RocmPythonBox.Text.Trim();
        _cfg.Encoder = EncoderCombo.SelectedIndex switch { 1 => "hevc_amf", 2 => "libx264", _ => "av1_amf" };
        _cfg.FgProvider = FgCombo.SelectedIndex switch { 1 => "fsr3", 2 => "ml", _ => "auto" };
        _cfg.FgMode = FgModeCombo.SelectedIndex switch { 1 => "before", 2 => "off", _ => "after" };
        _cfg.SharpenMode = SharpenModeCombo.SelectedIndex switch { 1 => "strong", 2 => "off", _ => "edge" };
        _cfg.SharpenAmount = Math.Clamp(double.IsNaN(SharpenAmountBox.Value) ? 0.45 : SharpenAmountBox.Value, 0, 1.5);
        _cfg.Output10Bit = TenBitCheck.IsChecked == true;
        _cfg.MixedAudio = AudioCheck.IsChecked == true;
        _cfg.Gpu = (int)(GpuBox.Value);
        _cfg.CpuFallback = CpuFallbackCheck.IsChecked == true;
        _cfg.FlowOcl = FlowOclBox.SelectedIndex switch { 1 => "dgpu", 2 => "cpu", _ => "auto" };
        _cfg.Ns = Math.Max(1, (int)(NsBox.Value));
        _cfg.Tol = TolBox.Value;
        _cfg.DupThresh = DupBox.Value;
        _cfg.CutThresh = CutBox.Value;
        _cfg.Skip = Math.Max(0, (int)(SkipBox.Value));
        _cfg.Limit = Math.Max(0, (int)(LimitBox.Value));
        _cfg.ManualTarget = Math.Max(0, (int)(TargetBox.Value));
        _cfg.Rebuild = RebuildCheck.IsChecked == true;
        _cfg.DryRun = DryCheck.IsChecked == true;
        _cfg.AutoParameters = AutoCheck.IsChecked == true;
    }

    private void UpdateModelNote()
    {
        if (EngineByIndex(EngineCombo.SelectedIndex) == "off")
        {
            ModelNote.Text = "超分关闭：模型与输出倍率保留原选择，成片按源分辨率输出。";
            return;
        }
        if ((ModelCombo.SelectedItem as ComboBoxItem)?.Tag is not string mid) return;
        var m = ModelCatalog.Find(mid);
        var scale = ScaleBox.Value > 0 ? (int)ScaleBox.Value : 2;
        ModelNote.Text = $"{m.Name}：原生 {m.Scale}x，输出到 {scale}x（约 4K），协议 {m.License}。" +
            (m.Scale > scale ? "超分后高质量缩放到目标分辨率。" : "同分辨率直通。");
    }

    private void ModelCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_uiReady || _refreshingModels) return;
        UpdateModelNote();
        ReadUi();
        _cfg.Save();
    }

    private void UpdateEngineNote()
    {
        var engine = EngineByIndex(EngineCombo.SelectedIndex);
        var isRocm = engine is "rocm" or "rocm-fast";
        var isOff = engine == "off";
        RocmNote.Visibility = isRocm ? Visibility.Visible : Visibility.Collapsed;
        SrOffNote.Visibility = isOff ? Visibility.Visible : Visibility.Collapsed;
        // 关闭超分时禁用模型/倍率，但保留其值，重新启用时原样恢复。
        ModelCombo.IsEnabled = !isOff;
        ScaleBox.IsEnabled = !isOff;
        // python 路径只对 PyTorch 引擎有意义；rocm-fast 用便携包内置 python。
        RocmPythonBox.Visibility = EngineCombo.SelectedIndex == 1
            ? Visibility.Visible
            : Visibility.Collapsed;
    }

    private void EngineCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_uiReady) return;
        var engine = EngineByIndex(EngineCombo.SelectedIndex);
        var toRocm = ModelCatalog.IsRocm(engine);
        var current = (ModelCombo.SelectedItem as ComboBoxItem)?.Tag as string;

        // 离开 ncnn 前记下用户选的模型；切回 ncnn 时恢复，不动其他参数。
        if (toRocm && !string.IsNullOrEmpty(current) && ModelCatalog.Supports("ncnn", current))
            _lastNcnnModel = current;
        var preferred = toRocm
            ? ModelCatalog.RocmModelId
            : (ModelCatalog.Supports("ncnn", current) ? current! : _lastNcnnModel);

        RefreshModelList(preferred);
        // RealPLKSR 只有 2x；用户从 4x 模型切过来时把它拉回原生倍率。
        if (toRocm) ScaleBox.Value = 2;
        UpdateEngineNote();
        UpdateModelNote();
        ReadUi();
        RefreshEngineStatus();
        _cfg.Save();
    }

    private void ScaleBox_ValueChanged(Microsoft.UI.Xaml.Controls.NumberBox sender,
        Microsoft.UI.Xaml.Controls.NumberBoxValueChangedEventArgs args)
    {
        if (!_uiReady || double.IsNaN(ScaleBox.Value)) return;
        UpdateModelNote();
        ReadUi();
        _cfg.Save();
        if (_cfg.AutoParameters && File.Exists(SourceBox.Text.Trim()) && _autoDetectedSource == SourceBox.Text.Trim())
            _ = AutoDetectAsync(quiet: true);
    }

    /// <summary>用户填「秒」→ 自动换算成 keep 帧数 LIMIT。</summary>
    private void SegSecondsBox_ValueChanged(Microsoft.UI.Xaml.Controls.NumberBox sender,
        Microsoft.UI.Xaml.Controls.NumberBoxValueChangedEventArgs args)
    {
        if (!_uiReady || _syncingSegment) return;
        var seconds = SegSecondsBox.Value;
        if (double.IsNaN(seconds) || seconds <= 0) return;
        var fps = SlotFpsBox.Value > 0 ? SlotFpsBox.Value : 24;
        _syncingSegment = true;
        try { LimitBox.Value = Math.Max(1, Math.Round(seconds * fps)); }
        finally { _syncingSegment = false; }
        ReadUi();
        _cfg.Save();
    }

    /// <summary>用户直接改 LIMIT → 回显约等于多少秒，防止把帧数当秒。</summary>
    private void LimitBox_ValueChanged(Microsoft.UI.Xaml.Controls.NumberBox sender,
        Microsoft.UI.Xaml.Controls.NumberBoxValueChangedEventArgs args)
    {
        if (!_uiReady || _syncingSegment) return;
        var fps = SlotFpsBox.Value > 0 ? SlotFpsBox.Value : 24;
        _syncingSegment = true;
        try { SegSecondsBox.Value = LimitBox.Value > 0 ? Math.Round(LimitBox.Value / fps, 2) : 0; }
        finally { _syncingSegment = false; }
    }

    /// <summary>选片 / 启动 / 点按钮时执行：用片源与显卡推导全部可判定参数。</summary>
    private async Task AutoDetectAsync(bool quiet)
    {
        if (AutoCheck.IsChecked != true) return;
        var source = SourceBox.Text.Trim();
        if (!File.Exists(source))
        {
            if (!quiet) Append("[提示] 请先选择源视频，再自动判定参数");
            return;
        }
        var engine = EngineLayout.Locate(_cfg.EngineRoot);
        if (engine == null)
        {
            AutoSummary.Text = "未找到引擎目录，无法探测片源。请先到「引擎设置」选择。";
            if (!quiet) Append("[提示] " + AutoSummary.Text);
            return;
        }
        AppState.Engine = engine;
        AutoDetectButton.IsEnabled = false;
        try
        {
            var detectScale = EngineCombo.SelectedIndex == 3
                ? 1 : Math.Max(1, (int)(ScaleBox.Value > 0 ? ScaleBox.Value : 2));
            var profile = await AutoConfigService.DetectAsync(source, engine, default, detectScale);
            if (profile.SourceWidth <= 0)
            {
                AutoSummary.Text = "自动判定失败：" + string.Join("；", profile.Warnings);
                if (!quiet) Append("[警告] " + AutoSummary.Text);
                return;
            }

            AutoConfigService.Apply(profile, _cfg);
            SlotFpsBox.Value = _cfg.SlotFps;
            OutFpsBox.Value = _cfg.OutFps;
            BitrateBox.Text = _cfg.Bitrate;
            EncoderCombo.SelectedIndex = _cfg.Encoder switch { "hevc_amf" => 1, "libx264" => 2, _ => 0 };
            FgCombo.SelectedIndex = _cfg.FgProvider switch { "fsr3" => 1, "ml" => 2, _ => 0 };
            GpuBox.Value = _cfg.Gpu;
            CpuFallbackCheck.IsChecked = _cfg.CpuFallback;
            FlowOclBox.SelectedIndex = _cfg.FlowOcl switch { "dgpu" => 1, "cpu" => 2, _ => 0 };
            NsBox.Value = _cfg.Ns;
            AudioCheck.IsChecked = _cfg.MixedAudio;
            TargetBox.Value = _cfg.ManualTarget;

            ProbeInfo.Text = $"源 {profile.SourceWidth}x{profile.SourceHeight} @ {profile.ContainerFps:F3} fps，" +
                             (profile.HasAudio ? $"音轨 {profile.AudioSeconds:F3}s" : "无音轨") +
                             $"；成片 {profile.OutputWidth}x{profile.OutputHeight}（{profile.OutputScale}x）@ {profile.SlotFps * 2:0.##} fps";
            AutoSummary.Text = string.Join("；", profile.Notes);
            if (profile.Warnings.Count > 0)
                AutoSummary.Text += "；注意：" + string.Join("；", profile.Warnings);
            _autoDetectedSource = source;
            _cfg.Save();

            if (!quiet)
            {
                Append("=== 自动判定结果 ===");
                foreach (var note in profile.Notes) Append("  " + note);
                foreach (var warning in profile.Warnings) Append("  [注意] " + warning);
                Append($"  已填：SLOT={_cfg.SlotFps:0.##}，OUT={_cfg.EffectiveOutFps:0.##}，码率={_cfg.Bitrate}，编码器={_cfg.Encoder}，FG={_cfg.FgProvider}");
            }
        }
        catch (Exception ex)
        {
            AutoSummary.Text = "自动判定异常：" + ex.Message;
            if (!quiet) Append("[警告] " + AutoSummary.Text);
        }
        finally
        {
            AutoDetectButton.IsEnabled = true;
        }
    }

    private async void AutoDetect_Click(object sender, RoutedEventArgs e) => await AutoDetectAsync(quiet: false);

    private void AutoCheck_Changed(object sender, RoutedEventArgs e)
    {
        if (!_uiReady) return;
        ReadUi();
        _cfg.Save();
        if (_cfg.AutoParameters && File.Exists(SourceBox.Text.Trim()) && _autoDetectedSource != SourceBox.Text.Trim())
            _ = AutoDetectAsync(quiet: true);
        else if (!_cfg.AutoParameters)
            AutoSummary.Text = "自动判定已关闭：以下参数按手填值使用。判重后也不会再校正时隙率。";
    }

    private async void BrowseSource_Click(object sender, RoutedEventArgs e)
    {
        var picker = new FileOpenPicker { SuggestedStartLocation = PickerLocationId.VideosLibrary };
        picker.FileTypeFilter.Add(".mp4");
        picker.FileTypeFilter.Add(".mkv");
        picker.FileTypeFilter.Add(".mov");
        picker.FileTypeFilter.Add(".m2ts");
        picker.FileTypeFilter.Add(".ts");
        picker.FileTypeFilter.Add(".avi");
        picker.FileTypeFilter.Add("*");
        PickerHelper.Bind(picker);
        var file = await picker.PickSingleFileAsync();
        if (file == null) return;
        SourceBox.Text = file.Path;
        if (string.IsNullOrWhiteSpace(OutputBox.Text))
            OutputBox.Text = Path.Combine(Path.GetDirectoryName(file.Path)!,
                Path.GetFileNameWithoutExtension(file.Path) + "_4K48.mkv");
        _cfg.SourcePath = file.Path;
        _cfg.OutputPath = OutputBox.Text;
        RefreshEngineStatus();
        if (_cfg.AutoParameters) await AutoDetectAsync(quiet: true);
    }

    private async void BrowseOutput_Click(object sender, RoutedEventArgs e)
    {
        var picker = new FileSavePicker
        {
            SuggestedStartLocation = PickerLocationId.VideosLibrary,
            SuggestedFileName = string.IsNullOrWhiteSpace(_cfg.SourcePath)
                ? "output" : Path.GetFileNameWithoutExtension(_cfg.SourcePath) + "_4K48",
            DefaultFileExtension = ".mkv"
        };
        picker.FileTypeChoices.Add("Matroska", new List<string> { ".mkv" });
        PickerHelper.Bind(picker);
        var file = await picker.PickSaveFileAsync();
        if (file != null) OutputBox.Text = file.Path;
    }

    private async void Run_Click(object sender, RoutedEventArgs e)
    {
        if (_running) return;
        ReadUi();
        _cfg.Save();

        if (!File.Exists(_cfg.SourcePath)) { Append("[错误] 源视频不存在"); return; }
        if (string.IsNullOrWhiteSpace(_cfg.OutputPath)) { Append("[错误] 请指定输出文件"); return; }
        if (_cfg.AutoParameters && _autoDetectedSource != _cfg.SourcePath)
        {
            Append("自动判定参数：" + _cfg.SourcePath);
            await AutoDetectAsync(quiet: true);
            ReadUi();
            _cfg.Save();
        }
        var engine = EngineLayout.Locate(_cfg.EngineRoot);
        if (engine == null) { Append("[错误] 未找到引擎目录，请先到「引擎设置」选择"); return; }
        var missing = engine.Missing(_cfg.Model, _cfg.SuperResEngine);
        if (missing.Count > 0)
        {
            Append("[错误] 引擎不完整：" + string.Join("、", missing));
            return;
        }
        AppState.Engine = engine;

        _cts = new CancellationTokenSource();
        _service = new PipelineService(engine, _cfg, ev => _ui.TryEnqueue(() => HandleEvent(ev)));
        SetRunning(true);
        try { File.WriteAllText(RunLogPath, ""); } catch { /* 日志失败不影响运行 */ }
        Append($"=== 开始 {DateTime.Now:HH:mm:ss} ===");
        Append("引擎：" + engine.Root);
        if (_cfg.IsSegment)
        {
            var secs = _cfg.Limit / Math.Max(_cfg.SlotFps, 1);
            Append($"段模式：SKIP={_cfg.Skip} LIMIT={_cfg.Limit} 帧 ≈ {secs:F2} 秒（帧号按整片 keep 列表）");
            if (_cfg.Limit > 0 && secs < 1)
                Append($"[提示] LIMIT 是帧数不是秒。要截取 3 秒请填约 {_cfg.SlotFps * 3:0} 帧，或直接用「段长（秒）」输入框。");
        }

        try
        {
            var outcome = await _service.RunAsync(_cts.Token);
            Append(outcome.Success ? "[完成] " + outcome.Message : "[失败] " + outcome.Message);
        }
        finally
        {
            SetRunning(false);
        }
    }

    /// <summary>让批量页拿到「当前界面上的参数」，而不是可能过期的配置文件。</summary>
    public AppSettings Snapshot()
    {
        ReadUi();
        return _cfg;
    }

    private void AddToQueue_Click(object sender, RoutedEventArgs e)
    {
        ReadUi();
        _cfg.Save();
        if (!File.Exists(_cfg.SourcePath))
        {
            Append("[错误] 请先选择源视频，再加入队列");
            return;
        }
        var job = QueueJob.FromSettings(_cfg);
        if (QueuePage.Instance != null)
        {
            QueuePage.Instance.AddJob(job);
        }
        else
        {
            var jobs = QueueStore.Load();
            jobs.Add(job);
            QueueStore.Save(jobs);
        }
        Append("已加入批量队列：" + job.Name);

        // 切到批量队列页，方便立刻看到这一项。
        try
        {
            var tabs = (App.MainWindow?.Content as Microsoft.UI.Xaml.Controls.Grid)?
                .Children.OfType<Microsoft.UI.Xaml.Controls.TabView>().FirstOrDefault();
            if (tabs != null && tabs.TabItems.Count > 1) tabs.SelectedIndex = 1;
        }
        catch { /* 切页失败不影响入队 */ }
    }

    private void Cancel_Click(object sender, RoutedEventArgs e)
    {
        _cts?.Cancel();
        Append("已请求取消，正在终止子进程…");
    }

    private void SetRunning(bool running)
    {
        _running = running;
        RunButton.IsEnabled = !running;
        CancelButton.IsEnabled = running;
        if (!running) StatusText.Text = "就绪";
    }

    private void HandleEvent(PipelineEvent ev)
    {
        Append((ev.Step > 0 ? $"[{ev.Step}/5] " : "") + ev.Message);
        if (ev.Progress.HasValue) ProgressBar.Value = Math.Clamp(ev.Progress.Value, 0, 100);
        else ProgressBar.Value = Math.Max(ProgressBar.Value, ev.Step * 20);
        StatusText.Text = ev.Message.Length > 160 ? ev.Message[..160] : ev.Message;
    }

    private void Append(string line)
    {
        foreach (var part in line.Replace("\r", "").Split('\n'))
        {
            if (string.IsNullOrWhiteSpace(part)) continue;
            Logs.Add(part);
            try { File.AppendAllText(RunLogPath, DateTime.Now.ToString("HH:mm:ss") + " " + part + "\n"); }
            catch { /* 日志写盘失败不影响界面 */ }
        }
        while (Logs.Count > 3000) Logs.RemoveAt(0);
        if (Logs.Count > 0) LogList.ScrollIntoView(Logs[^1]);
    }

    private void ClearLog_Click(object sender, RoutedEventArgs e) => Logs.Clear();

    private void OpenWork_Click(object sender, RoutedEventArgs e)
    {
        var dir = _service?.WorkDirectory;
        if (string.IsNullOrEmpty(dir) || !Directory.Exists(dir)) { Append("还没有工作目录，先跑一次管线。"); return; }
        Process.Start(new ProcessStartInfo("explorer.exe") { ArgumentList = { dir }, UseShellExecute = true });
    }

    private async void VerifyAlign_Click(object sender, RoutedEventArgs e)
    {
        if (_service == null) { Append("请先跑一次管线。"); return; }
        Append("=== verify_align：内容级对齐核对 ===");
        var text = await _service.VerifyAlignAsync();
        Append(string.IsNullOrWhiteSpace(text) ? "(无输出)" : text);
    }

    private async void SyncProbe_Click(object sender, RoutedEventArgs e)
    {
        if (_service == null) { Append("请先跑一次管线。"); return; }
        Append("=== sync_probe：全片 7 点同步抽查 ===");
        var text = await _service.SyncProbeAsync();
        Append(string.IsNullOrWhiteSpace(text) ? "(无输出)" : text);
    }
}
