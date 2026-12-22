using System.Collections.ObjectModel;
using DedupSpanFramegen.Models;
using DedupSpanFramegen.Services;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.Storage.Pickers;

namespace DedupSpanFramegen.Views;

public sealed partial class SettingsPage : UserControl
{
    public ObservableCollection<CheckRow> Results { get; } = new();
    private readonly AppSettings _cfg = AppState.Settings;

    public SettingsPage()
    {
        InitializeComponent();
        Loaded += (_, _) => EngineRootBox.Text = _cfg.EngineRoot;
    }

    private async void BrowseEngine_Click(object sender, RoutedEventArgs e)
    {
        var picker = new FolderPicker { SuggestedStartLocation = PickerLocationId.ComputerFolder };
        picker.FileTypeFilter.Add("*");
        PickerHelper.Bind(picker);
        var folder = await picker.PickSingleFolderAsync();
        if (folder == null) return;
        EngineRootBox.Text = folder.Path;
        _cfg.EngineRoot = folder.Path;
        _cfg.Save();
        AppState.Engine = EngineLayout.Locate(_cfg.EngineRoot);
    }

    private void AutoDetect_Click(object sender, RoutedEventArgs e)
    {
        var engine = EngineLayout.Locate("");
        if (engine == null)
        {
            SummaryText.Text = "自动检测失败：请手动选择便携包目录。";
            return;
        }
        EngineRootBox.Text = engine.Root;
        _cfg.EngineRoot = engine.Root;
        _cfg.Save();
        AppState.Engine = engine;
        SummaryText.Text = "找到：" + engine.Root;
    }

    private void Save_Click(object sender, RoutedEventArgs e)
    {
        _cfg.EngineRoot = EngineRootBox.Text.Trim();
        _cfg.Save();
        AppState.Engine = EngineLayout.Locate(_cfg.EngineRoot);
        SummaryText.Text = "已保存。";
    }

    private async void Test_Click(object sender, RoutedEventArgs e)
    {
        _cfg.EngineRoot = EngineRootBox.Text.Trim();
        _cfg.Save();
        var engine = EngineLayout.Locate(_cfg.EngineRoot);
        if (engine == null)
        {
            SummaryText.Text = "未找到引擎目录。";
            return;
        }
        AppState.Engine = engine;
        Results.Clear();
        TestButton.IsEnabled = false;
        SummaryText.Text = "正在自检（只读）…";
        try
        {
            var checks = await EnvironmentChecker.CheckAsync(engine);
            foreach (var c in checks) Results.Add(new CheckRow(c));
            var bad = checks.Count(x => !x.Ok);
            SummaryText.Text = bad == 0
                ? "结论：可以跑（全部检查通过）"
                : $"结论：有 {bad} 项 FAIL，先修再跑";
        }
        finally
        {
            TestButton.IsEnabled = true;
        }
    }
}
