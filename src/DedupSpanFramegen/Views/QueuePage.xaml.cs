using System.Collections.ObjectModel;
using DedupSpanFramegen.Models;
using DedupSpanFramegen.Services;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.Storage.Pickers;

namespace DedupSpanFramegen.Views;

public sealed partial class QueuePage : UserControl
{
    public static QueuePage? Instance { get; private set; }

    public ObservableCollection<QueueJob> Jobs { get; } = new();
    public ObservableCollection<string> CurrentLog { get; } = new();

    private readonly AppSettings _cfg = AppState.Settings;
    private readonly DispatcherQueue _ui;
    private QueueRunner? _runner;
    private QueueJob? _selected;
    private bool _uiReady;
    private bool _loadingItem;
    private bool _refreshingModels;
    private string _lastNcnnModel = ModelCatalog.Default.Id;

    // 引擎下拉索引 <-> 配置值：0=ncnn / 1=rocm(PyTorch) / 2=rocm-fast(C++HIP) / 3=off(关闭超分)。
    private static string EngineByIndex(int idx) => idx switch { 1 => "rocm", 2 => "rocm-fast", 3 => "off", _ => "ncnn" };
    private static int IndexByEngine(string? engine) => engine switch { "rocm" => 1, "rocm-fast" => 2, "off" => 3, _ => 0 };

    public QueuePage()
    {
        InitializeComponent();
        Instance = this;
        _ui = DispatcherQueue.GetForCurrentThread();
        RefreshModelList(null);
        _uiReady = true;
        Loaded += Page_Loaded;
    }

    /// <summary>按当前任务的引擎重建模型下拉；只动模型框，不碰 Enabled 勾选。</summary>
    private void RefreshModelList(string? preferredId)
    {
        // 关闭超分时保留原模型列表与选择，重新启用时直接恢复。
        if (ItemEngineCombo.SelectedIndex == 3) return;
        _refreshingModels = true;
        try
        {
            var engine = EngineByIndex(ItemEngineCombo.SelectedIndex);
            var models = ModelCatalog.ForEngine(engine);
            ItemModelCombo.Items.Clear();
            foreach (var m in models)
                ItemModelCombo.Items.Add(new ComboBoxItem { Content = m.Label, Tag = m.Id });

            var target = models.Any(m => m.Id.Equals(preferredId, StringComparison.OrdinalIgnoreCase))
                ? preferredId!
                : models[0].Id;
            for (var i = 0; i < ItemModelCombo.Items.Count; i++)
                if ((ItemModelCombo.Items[i] as ComboBoxItem)?.Tag as string == target)
                { ItemModelCombo.SelectedIndex = i; break; }
        }
        finally { _refreshingModels = false; }
    }

    private void ItemEngineCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        // 载入任务、队列运行中都不回写；绝不触碰 Enabled。
        if (!_uiReady || _loadingItem || _running) return;
        var engine = EngineByIndex(ItemEngineCombo.SelectedIndex);
        var toRocm = ModelCatalog.IsRocm(engine);
        var isOff = engine == "off";
        ItemModelCombo.IsEnabled = !isOff;
        ItemScaleBox.IsEnabled = !isOff;
        if (isOff)
        {
            // 只切引擎，模型/倍率选择原样保留。
            ApplyEditorToSelected();
            return;
        }
        var current = (ItemModelCombo.SelectedItem as ComboBoxItem)?.Tag as string;
        if (toRocm && !string.IsNullOrEmpty(current) && ModelCatalog.Supports("ncnn", current))
            _lastNcnnModel = current;
        var preferred = toRocm
            ? ModelCatalog.RocmModelId
            : (ModelCatalog.Supports("ncnn", current) ? current! : _lastNcnnModel);
        RefreshModelList(preferred);
        // RealPLKSR 只有原生 2x。
        if (toRocm) ItemScaleBox.Value = 2;
        ApplyEditorToSelected();
    }

    private void Page_Loaded(object sender, RoutedEventArgs e)
    {
        RefreshEngineStatus();
        // 运行页可能在队列页首次加载前就「加入队列」了；按 Id 合并避免重复。
        foreach (var job in QueueStore.Load())
            if (!Jobs.Any(x => x.Id == job.Id)) Jobs.Add(job);
        UpdateQueueHint();
        if (Jobs.Count > 0) QueueList.SelectedIndex = 0;
        else EditorHint.Text = "先在上面添加项目，再在这里逐项设置参数。";
    }

    private void Page_Unloaded(object sender, RoutedEventArgs e)
    {
        if (!_running) ApplyEditorToSelected();
        QueueStore.Save(Jobs);
    }

    private void RefreshEngineStatus()
    {
        var engine = EngineLayout.Locate(_cfg.EngineRoot);
        AppState.Engine = engine;
        if (engine == null)
        {
            EngineStatus.Severity = InfoBarSeverity.Error;
            EngineStatus.Message = "未找到便携包引擎。请在「引擎设置」里选择引擎目录。";
            return;
        }
        var missing = engine.Missing(_cfg.Model, _cfg.SuperResEngine);
        EngineStatus.Severity = missing.Count == 0 ? InfoBarSeverity.Success : InfoBarSeverity.Warning;
        EngineStatus.Message = missing.Count == 0
            ? "就绪：" + engine.Root
            : engine.Root + " 缺少：" + string.Join("、", missing);
    }

    private bool _running => _runner?.IsRunning == true;

    private void UpdateQueueHint()
    {
        var enabled = Jobs.Count(x => x.Enabled);
        QueueHint.Text = Jobs.Count == 0
            ? "队列为空。可用「添加当前项目」把运行页的参数存成一项，或「批量添加文件」一次导入多个视频。"
            : $"共 {Jobs.Count} 项，启用 {enabled} 项；未勾选的项会跳过。每项参数独立保存，下次打开程序仍在。";
    }

    /// <summary>运行页「加入队列」调用。页面可能还没 Loaded，SelectedItem 设置不会阻塞。</summary>
    public void AddJob(QueueJob job)
    {
        Jobs.Add(job);
        QueueList.SelectedItem = job;
        QueueStore.Save(Jobs);
        UpdateQueueHint();
    }

    // ---------------- 编辑器 ----------------

    private static int ComboIndex(string value, params string[] options)
    {
        for (var i = 0; i < options.Length; i++) if (options[i] == value) return i;
        return 0;
    }

    private static double Num(double v) => double.IsNaN(v) ? 0 : v;

    private void LoadEditor(QueueJob? job)
    {
        _loadingItem = true;
        try
        {
            CurrentLog.Clear();
            if (job == null)
            {
                EditorHint.Text = "未选中项目。";
                return;
            }
            var c = job.Settings;
            ItemNameBox.Text = job.Name;
            ItemEnabledBox.IsChecked = job.Enabled;
            ItemSourceBox.Text = c.SourcePath;
            ItemOutputBox.Text = c.OutputPath;
            ItemAutoCheck.IsChecked = c.AutoParameters;
            ItemAutoSummary.Text = string.IsNullOrWhiteSpace(job.Message) ? "" : job.Message;
            ItemScaleBox.Value = c.OutputScale > 0 ? c.OutputScale : 2;
            ItemEngineCombo.SelectedIndex = IndexByEngine(c.SuperResEngine);
            ItemModelCombo.IsEnabled = c.SuperResEngine != "off";
            ItemScaleBox.IsEnabled = c.SuperResEngine != "off";
            if (!ModelCatalog.IsRocm(c.SuperResEngine) && ModelCatalog.Supports("ncnn", c.Model))
                _lastNcnnModel = c.Model;
            RefreshModelList(c.Model);
            ItemSlotFpsBox.Value = c.SlotFps > 0 ? c.SlotFps : 24;
            ItemOutFpsBox.Value = c.OutFps;
            ItemEncoderCombo.SelectedIndex = ComboIndex(c.Encoder, "av1_amf", "hevc_amf", "libx264");
            ItemBitrateBox.Text = c.Bitrate;
            ItemFgCombo.SelectedIndex = ComboIndex(c.FgProvider, "auto", "fsr3", "ml");
            ItemFgModeCombo.SelectedIndex = c.FgMode switch { "before" => 1, "off" => 2, _ => 0 };
            ItemSharpenModeCombo.SelectedIndex = c.SharpenMode switch { "strong" => 1, "off" => 2, _ => 0 };
            ItemSharpenAmountBox.Value = Math.Clamp(Num(c.SharpenAmount) > 0 ? c.SharpenAmount : 0.45, 0, 1.5);
            ItemTenBitCheck.IsChecked = c.Output10Bit;
            ItemAudioCheck.IsChecked = c.MixedAudio;
            ItemGpuBox.Value = c.Gpu;
            ItemNsBox.Value = c.Ns > 0 ? c.Ns : 1;
            ItemTolBox.Value = c.Tol;
            ItemDupBox.Value = c.DupThresh;
            ItemCutBox.Value = c.CutThresh;
            ItemSkipBox.Value = c.Skip;
            ItemLimitBox.Value = c.Limit;
            ItemTargetBox.Value = c.ManualTarget;
            ItemSegSecondsBox.Value = c.Limit > 0
                ? Math.Round(c.Limit / Math.Max(1, c.SlotFps), 2) : 0;
            ItemFlowOclBox.SelectedIndex = ComboIndex(c.FlowOcl, "auto", "dgpu", "cpu");
            ItemRebuildCheck.IsChecked = c.Rebuild;
            ItemDryCheck.IsChecked = c.DryRun;
            ItemCpuFallbackCheck.IsChecked = c.CpuFallback;
            EditorHint.Text = c.SuperResEngine == "off"
                ? $"{job.StatusText}：{job.Name}　超分关闭（源分辨率直通），{c.EffectiveOutFps:0.##} fps。修改后点「保存参数」。"
                : $"{job.StatusText}：{job.Name}　模型 {ModelCatalog.Find(c.Model).Name} → " +
                  $"{c.OutputScale}x，{c.EffectiveOutFps:0.##} fps。修改后点「保存参数」。";
            foreach (var line in job.Log.TakeLast(2000)) CurrentLog.Add(line);
        }
        finally { _loadingItem = false; }
    }

    private void ApplyEditorToSelected()
    {
        // 队列运行中 PipelineService 正在使用这一份参数，禁止界面回写。
        if (_running || _selected == null || _loadingItem) return;
        var c = _selected.Settings;
        _selected.Name = string.IsNullOrWhiteSpace(ItemNameBox.Text) ? "未命名项目" : ItemNameBox.Text.Trim();
        // Enabled 由列表复选框和编辑器复选框各自的事件直接管理，
        // 不在这里回写，避免切换选中项时用旧的 UI 值覆盖刚改过的勾选状态。
        c.SourcePath = ItemSourceBox.Text.Trim();
        c.OutputPath = ItemOutputBox.Text.Trim();
        c.AutoParameters = ItemAutoCheck.IsChecked == true;
        if ((ItemModelCombo.SelectedItem as ComboBoxItem)?.Tag is string mid) c.Model = mid;
        c.OutputScale = Math.Clamp((int)(Num(ItemScaleBox.Value) > 0 ? ItemScaleBox.Value : 2), 1, 8);
        // 只写引擎字段，绝不碰 Enabled（勾选状态由各自事件管理）。
        c.SuperResEngine = EngineByIndex(ItemEngineCombo.SelectedIndex);
        c.SlotFps = Math.Max(1, Num(ItemSlotFpsBox.Value));
        c.OutFps = Math.Max(0, Num(ItemOutFpsBox.Value));
        c.Encoder = ItemEncoderCombo.SelectedIndex switch { 1 => "hevc_amf", 2 => "libx264", _ => "av1_amf" };
        c.Bitrate = ItemBitrateBox.Text.Trim();
        c.FgProvider = ItemFgCombo.SelectedIndex switch { 1 => "fsr3", 2 => "ml", _ => "auto" };
        c.FgMode = ItemFgModeCombo.SelectedIndex switch { 1 => "before", 2 => "off", _ => "after" };
        // 只写锐化字段，绝不碰 Enabled（勾选状态由各自事件管理，避免切选项误改勾选）。
        c.SharpenMode = ItemSharpenModeCombo.SelectedIndex switch { 1 => "strong", 2 => "off", _ => "edge" };
        c.SharpenAmount = Math.Clamp(double.IsNaN(ItemSharpenAmountBox.Value) ? 0.45 : ItemSharpenAmountBox.Value, 0, 1.5);
        c.Output10Bit = ItemTenBitCheck.IsChecked == true;
        c.MixedAudio = ItemAudioCheck.IsChecked == true;
        c.Gpu = (int)Num(ItemGpuBox.Value);
        c.Ns = Math.Max(1, (int)Num(ItemNsBox.Value));
        c.Tol = Num(ItemTolBox.Value);
        c.DupThresh = Num(ItemDupBox.Value);
        c.CutThresh = Num(ItemCutBox.Value);
        c.Skip = Math.Max(0, (int)Num(ItemSkipBox.Value));
        c.Limit = Math.Max(0, (int)Num(ItemLimitBox.Value));
        c.ManualTarget = Math.Max(0, (int)Num(ItemTargetBox.Value));
        c.FlowOcl = ItemFlowOclBox.SelectedIndex switch { 1 => "dgpu", 2 => "cpu", _ => "auto" };
        c.Rebuild = ItemRebuildCheck.IsChecked == true;
        c.DryRun = ItemDryCheck.IsChecked == true;
        c.CpuFallback = ItemCpuFallbackCheck.IsChecked == true;
        QueueStore.Save(Jobs);
    }

    private void QueueList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_uiReady || _loadingItem) return;
        ApplyEditorToSelected();
        _selected = e.AddedItems.FirstOrDefault() as QueueJob;
        LoadEditor(_selected);
    }

    /// <summary>列表项里的勾选框：只改它自己那一项，并同步编辑器（若正是选中项）。</summary>
    private void ItemEnabled_Toggled(object sender, RoutedEventArgs e)
    {
        if (!_uiReady || _loadingItem) return;
        if (sender is CheckBox box && box.DataContext is QueueJob job)
        {
            var enabled = box.IsChecked == true;
            job.Enabled = enabled;
            if (job == _selected && ItemEnabledBox.IsChecked != enabled)
            {
                _loadingItem = true;
                ItemEnabledBox.IsChecked = enabled;
                _loadingItem = false;
            }
        }
        QueueStore.Save(Jobs);
        UpdateQueueHint();
    }

    /// <summary>编辑器里的「启用」复选框：只改当前选中项，不影响任何其他项。</summary>
    private void EditorEnabled_Toggled(object sender, RoutedEventArgs e)
    {
        if (!_uiReady || _loadingItem || _selected == null) return;
        var enabled = ItemEnabledBox.IsChecked == true;
        if (_selected.Enabled == enabled) return;
        _selected.Enabled = enabled;
        QueueStore.Save(Jobs);
        UpdateQueueHint();
    }

    private void SaveItem_Click(object sender, RoutedEventArgs e)
    {
        ApplyEditorToSelected();
        if (_selected != null)
            EditorHint.Text = "参数已保存：" + _selected.Name;
    }

    // ---------------- 队列操作 ----------------

    private static AppSettings Snapshot()
    {
        try { return (RunPage.Instance?.Snapshot() ?? AppState.Settings).Clone(); }
        catch { return AppState.Settings.Clone(); }
    }

    private void AddCurrent_Click(object sender, RoutedEventArgs e)
    {
        var cfg = Snapshot();
        if (!File.Exists(cfg.SourcePath))
        {
            EditorHint.Text = "运行页还没有选源视频，请先到「运行管线」选片。";
            return;
        }
        var job = QueueJob.FromSettings(cfg);
        Jobs.Add(job);
        QueueList.SelectedItem = job;
        QueueStore.Save(Jobs);
        UpdateQueueHint();
    }

    private async void AddFiles_Click(object sender, RoutedEventArgs e)
    {
        var picker = new FileOpenPicker { SuggestedStartLocation = PickerLocationId.VideosLibrary };
        foreach (var ext in new[] { ".mp4", ".mkv", ".mov", ".m2ts", ".ts", ".avi", "*" })
            picker.FileTypeFilter.Add(ext);
        PickerHelper.Bind(picker);
        var files = await picker.PickMultipleFilesAsync();
        if (files.Count == 0) return;

        var template = Snapshot();
        foreach (var file in files)
        {
            var cfg = template.Clone();
            cfg.SourcePath = file.Path;
            var dir = Path.GetDirectoryName(file.Path) ?? "";
            cfg.OutputPath = Path.Combine(dir, Path.GetFileNameWithoutExtension(file.Path) + "_4K48.mkv");
            Jobs.Add(QueueJob.FromSettings(cfg, file.Name));
        }
        QueueList.SelectedItem = Jobs[^1];
        QueueStore.Save(Jobs);
        UpdateQueueHint();
    }

    private void Remove_Click(object sender, RoutedEventArgs e)
    {
        if (_selected == null) return;
        if (_selected.Status == QueueJobStatus.Running)
        {
            EditorHint.Text = "正在运行的项不能移除，请先取消队列。";
            return;
        }
        var idx = Jobs.IndexOf(_selected);
        Jobs.Remove(_selected);
        _selected = null;
        QueueList.SelectedIndex = Math.Min(idx, Jobs.Count - 1);
        QueueStore.Save(Jobs);
        UpdateQueueHint();
    }

    private void MoveUp_Click(object sender, RoutedEventArgs e)
    {
        if (_selected == null) return;
        var idx = Jobs.IndexOf(_selected);
        if (idx <= 0) return;
        Jobs.Move(idx, idx - 1);
        QueueStore.Save(Jobs);
    }

    private void MoveDown_Click(object sender, RoutedEventArgs e)
    {
        if (_selected == null) return;
        var idx = Jobs.IndexOf(_selected);
        if (idx < 0 || idx >= Jobs.Count - 1) return;
        Jobs.Move(idx, idx + 1);
        QueueStore.Save(Jobs);
    }

    private void ClearDone_Click(object sender, RoutedEventArgs e)
    {
        var done = Jobs.Where(j => j.Status is QueueJobStatus.Succeeded or QueueJobStatus.Failed
                                   or QueueJobStatus.Canceled or QueueJobStatus.Skipped).ToList();
        foreach (var j in done) Jobs.Remove(j);
        _selected = null;
        QueueList.SelectedIndex = -1;
        QueueStore.Save(Jobs);
        UpdateQueueHint();
    }

    private void ResetAll_Click(object sender, RoutedEventArgs e)
    {
        foreach (var j in Jobs) j.ResetForRun();
        CurrentLog.Clear();
        OverallBar.Value = 0;
        OverallText.Text = "队列空闲";
        QueueStore.Save(Jobs);
    }

    private async void ItemBrowseSource_Click(object sender, RoutedEventArgs e)
    {
        if (_selected == null) return;
        var picker = new FileOpenPicker { SuggestedStartLocation = PickerLocationId.VideosLibrary };
        foreach (var ext in new[] { ".mp4", ".mkv", ".mov", ".m2ts", ".ts", ".avi", "*" })
            picker.FileTypeFilter.Add(ext);
        PickerHelper.Bind(picker);
        var file = await picker.PickSingleFileAsync();
        if (file == null) return;
        _loadingItem = true;
        ItemSourceBox.Text = file.Path;
        _loadingItem = false;
        if (string.IsNullOrWhiteSpace(ItemOutputBox.Text))
        {
            _loadingItem = true;
            ItemOutputBox.Text = Path.Combine(Path.GetDirectoryName(file.Path) ?? "",
                Path.GetFileNameWithoutExtension(file.Path) + "_4K48.mkv");
            _loadingItem = false;
        }
        ApplyEditorToSelected();
    }

    private async void ItemBrowseOutput_Click(object sender, RoutedEventArgs e)
    {
        if (_selected == null) return;
        var picker = new FileSavePicker
        {
            SuggestedStartLocation = PickerLocationId.VideosLibrary,
            SuggestedFileName = string.IsNullOrWhiteSpace(ItemSourceBox.Text)
                ? "output" : Path.GetFileNameWithoutExtension(ItemSourceBox.Text) + "_4K48",
            DefaultFileExtension = ".mkv"
        };
        picker.FileTypeChoices.Add("Matroska", new List<string> { ".mkv" });
        PickerHelper.Bind(picker);
        var file = await picker.PickSaveFileAsync();
        if (file == null) return;
        _loadingItem = true;
        ItemOutputBox.Text = file.Path;
        _loadingItem = false;
        ApplyEditorToSelected();
    }

    private void OverwriteFromRun_Click(object sender, RoutedEventArgs e)
    {
        if (_selected == null) return;
        var cfg = Snapshot();
        var name = _selected.Name;
        var enabled = _selected.Enabled;
        _selected.Settings = cfg;
        _selected.Name = name;
        _selected.Enabled = enabled;
        LoadEditor(_selected);
        QueueStore.Save(Jobs);
    }

    private async void AutoItem_Click(object sender, RoutedEventArgs e)
    {
        if (_selected == null) return;
        ApplyEditorToSelected();
        var job = _selected;
        var source = job.Settings.SourcePath;
        if (!File.Exists(source))
        {
            EditorHint.Text = "请先在选中项里指定源视频。";
            return;
        }
        var engine = EngineLayout.Locate(_cfg.EngineRoot);
        if (engine == null)
        {
            EditorHint.Text = "未找到引擎，无法自动判定。";
            return;
        }
        AutoItemButton.IsEnabled = false;
        try
        {
            var detectScale = job.Settings.SuperResEngine == "off"
                ? 1 : Math.Max(1, (int)job.Settings.OutputScale);
            var profile = await AutoConfigService.DetectAsync(source, engine, default, detectScale);
            if (profile.SourceWidth <= 0)
            {
                EditorHint.Text = "自动判定失败：" + string.Join("；", profile.Warnings);
                return;
            }
            AutoConfigService.Apply(profile, job.Settings);
            LoadEditor(job);
            EditorHint.Text = "已自动判定：" + string.Join("；", profile.Notes);
            if (profile.Warnings.Count > 0) EditorHint.Text += "；注意：" + string.Join("；", profile.Warnings);
            QueueStore.Save(Jobs);
        }
        catch (Exception ex)
        {
            EditorHint.Text = "自动判定异常：" + ex.Message;
        }
        finally { AutoItemButton.IsEnabled = true; }
    }

    // ---------------- 执行 ----------------

    private async void RunQueue_Click(object sender, RoutedEventArgs e)
    {
        if (_running) return;
        ApplyEditorToSelected();
        QueueStore.Save(Jobs);
        var engine = EngineLayout.Locate(_cfg.EngineRoot);
        if (engine == null)
        {
            EditorHint.Text = "未找到引擎目录，请先到「引擎设置」选择。";
            return;
        }
        if (Jobs.Count == 0)
        {
            EditorHint.Text = "队列为空，先添加项目。";
            return;
        }
        AppState.Engine = engine;
        _runner = new QueueRunner(engine, Jobs,
            job => _ui.TryEnqueue(() => OnJobChanged(job)),
            (job, line) => _ui.TryEnqueue(() => OnJobLog(job, line)),
            (done, total, progress) => _ui.TryEnqueue(() => OnOverall(done, total, progress)));
        SetRunning(true);
        OverallText.Text = "队列开始：" + DateTime.Now.ToString("HH:mm:ss");
        try
        {
            await _runner.RunAsync(RerunDoneCheck.IsChecked == true);
            OverallText.Text = "队列结束：" + DateTime.Now.ToString("HH:mm:ss") +
                               $"，成功 {Jobs.Count(j => j.Status == QueueJobStatus.Succeeded)} / {Jobs.Count}";
        }
        finally
        {
            SetRunning(false);
            QueueStore.Save(Jobs);
        }
    }

    private void CancelQueue_Click(object sender, RoutedEventArgs e)
    {
        _runner?.Cancel();
        OverallText.Text = "已请求取消，正在终止当前项…";
    }

    private void SetRunning(bool running)
    {
        QueueRunButton.IsEnabled = !running;
        QueueCancelButton.IsEnabled = running;
        EditorButtonsEnabled(!running);
        AddCurrentButtonEnabled(!running);
        if (!running)
        {
            OverallBar.Value = 100;
            RefreshEngineStatus();
        }
    }

    private void AddCurrentButtonEnabled(bool enabled)
    {
        // 运行期间禁止改队列结构；按钮通过名称查找，避免额外字段。
        foreach (var b in new[] { "AddCurrent", "AddFiles", "Remove", "MoveUp", "MoveDown", "ClearDone", "ResetAll" })
            if (FindName(b) is Button btn) btn.IsEnabled = enabled;
    }

    private void EditorButtonsEnabled(bool enabled)
    {
        AutoItemButton.IsEnabled = enabled;
        foreach (var b in new[] { "SaveItem", "OverwriteFromRun", "ItemBrowseSource", "ItemBrowseOutput" })
            if (FindName(b) is Button btn) btn.IsEnabled = enabled;
    }

    private void OnJobChanged(QueueJob job)
    {
        if (job == _selected)
        {
            ItemAutoSummary.Text = job.Message;
            EditorHint.Text = $"{job.StatusText}：{job.Name}";
        }
    }

    private void OnJobLog(QueueJob job, string line)
    {
        job.Log.Add(line);
        while (job.Log.Count > 3000) job.Log.RemoveAt(0);
        if (job == _selected)
        {
            CurrentLog.Add(line);
            while (CurrentLog.Count > 3000) CurrentLog.RemoveAt(0);
            ItemLogList.ScrollIntoView(CurrentLog[^1]);
        }
    }

    private void OnOverall(int done, int total, double progress)
    {
        if (total <= 0) { OverallBar.Value = 0; return; }
        var p = 100.0 * (done + Math.Clamp(progress, 0, 100) / 100.0) / total;
        OverallBar.Value = Math.Clamp(p, 0, 100);
        OverallText.Text = $"队列 {done}/{total} 项完成";
    }
}
