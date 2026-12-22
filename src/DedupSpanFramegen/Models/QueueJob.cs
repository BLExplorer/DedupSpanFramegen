using System.ComponentModel;
using System.Text.Json.Serialization;

namespace DedupSpanFramegen.Models;

public enum QueueJobStatus
{
    Pending,    // 等待执行
    Running,    // 正在执行
    Succeeded,  // 完成且验收通过
    Failed,     // 失败
    Canceled,   // 被取消
    Skipped,    // 未启用，跳过
}

/// <summary>
/// 批量队列中的一项。每项持有独立的 AppSettings 副本，
/// 因此自动判定 / 判重后的时隙率校正只会改自己，不会串到别的项。
/// </summary>
public sealed class QueueJob : INotifyPropertyChanged
{
    public event PropertyChangedEventHandler? PropertyChanged;
    private void Raise(string name) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));

    private string _id = Guid.NewGuid().ToString("N")[..8];
    private string _name = "";
    private bool _enabled = true;
    private AppSettings _settings = new();
    private QueueJobStatus _status = QueueJobStatus.Pending;
    private double _progress;
    private string _message = "";
    private DateTime? _startedAt;
    private DateTime? _finishedAt;

    public string Id { get => _id; set { _id = value; Raise(nameof(Id)); } }
    public string Name { get => _name; set { _name = value; Raise(nameof(Name)); } }
    public bool Enabled { get => _enabled; set { _enabled = value; Raise(nameof(Enabled)); } }
    public AppSettings Settings { get => _settings; set { _settings = value; Raise(nameof(Settings)); } }

    public QueueJobStatus Status
    {
        get => _status;
        set { _status = value; Raise(nameof(Status)); Raise(nameof(StatusText)); }
    }
    public double Progress { get => _progress; set { _progress = value; Raise(nameof(Progress)); } }
    public string Message { get => _message; set { _message = value; Raise(nameof(Message)); } }
    public DateTime? StartedAt { get => _startedAt; set { _startedAt = value; Raise(nameof(StartedAt)); } }
    public DateTime? FinishedAt { get => _finishedAt; set { _finishedAt = value; Raise(nameof(FinishedAt)); } }

    /// <summary>本项运行日志，仅内存使用，不写进队列文件。</summary>
    [JsonIgnore]
    public List<string> Log { get; } = new();

    public string SourcePath => Settings.SourcePath;
    public string OutputPath => Settings.OutputPath;

    public string StatusText => Status switch
    {
        QueueJobStatus.Pending => "等待",
        QueueJobStatus.Running => "运行中",
        QueueJobStatus.Succeeded => "完成",
        QueueJobStatus.Failed => "失败",
        QueueJobStatus.Canceled => "已取消",
        QueueJobStatus.Skipped => "跳过",
        _ => "未知",
    };

    public static QueueJob FromSettings(AppSettings cfg, string? name = null)
    {
        var source = cfg.SourcePath.Trim();
        return new QueueJob
        {
            Name = string.IsNullOrWhiteSpace(name)
                ? (string.IsNullOrWhiteSpace(source) ? "新项目" : Path.GetFileName(source))
                : name,
            Settings = cfg.Clone(),
        };
    }

    public void ResetForRun()
    {
        Status = QueueJobStatus.Pending;
        Progress = 0;
        Message = "";
        StartedAt = null;
        FinishedAt = null;
        Log.Clear();
    }
}
