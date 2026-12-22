using System.Text.Json;
using DedupSpanFramegen.Models;

namespace DedupSpanFramegen.Services;

/// <summary>队列的 JSON 持久化。与 settings.json 同目录，程序重启后可继续。</summary>
public static class QueueStore
{
    private static string QueueFile => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "DedupSpanFramegen", "queue.json");

    public static List<QueueJob> Load()
    {
        try
        {
            if (!File.Exists(QueueFile)) return new();
            var jobs = JsonSerializer.Deserialize<List<QueueJob>>(File.ReadAllText(QueueFile)) ?? new();
            foreach (var j in jobs)
            {
                // 上次退出时正在跑的项不可能续跑，重置为等待；日志是运行时数据，不恢复。
                if (j.Status == QueueJobStatus.Running) j.ResetForRun();
                j.Settings ??= new AppSettings();
            }
            return jobs;
        }
        catch
        {
            return new();
        }
    }

    public static void Save(IEnumerable<QueueJob> jobs)
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(QueueFile)!);
            File.WriteAllText(QueueFile,
                JsonSerializer.Serialize(jobs, new JsonSerializerOptions { WriteIndented = true }));
        }
        catch { /* 队列保存失败不阻塞运行 */ }
    }
}
