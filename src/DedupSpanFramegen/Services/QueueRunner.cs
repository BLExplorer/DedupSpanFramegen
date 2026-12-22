using DedupSpanFramegen.Models;

namespace DedupSpanFramegen.Services;

/// <summary>
/// 批量队列执行器：按顺序跑，每项用自己的 AppSettings 副本构造 PipelineService。
/// 失败项默认不中断后面的项；取消会终止当前项并停止整队。
/// </summary>
public sealed class QueueRunner
{
    // 连续任务之间留几秒，让上一个任务占用的 Vulkan/GPU 上下文和文件句柄释放干净。
    // ncnn 在零间隔接手时偶发初始化失败（视频 0 帧、音轨完整、秒级结束）。
    private static readonly TimeSpan InterJobCooldown = TimeSpan.FromSeconds(4);
    // 启动即断流的瞬时失败自动重试次数（只对 LastFailureEarly 生效）。
    private const int StartupRetryLimit = 1;

    private readonly EngineLayout _engine;
    private readonly IReadOnlyList<QueueJob> _jobs;
    private readonly Action<QueueJob> _onChanged;
    private readonly Action<QueueJob, string> _onLog;
    private readonly Action<int, int, double> _onOverall;
    private CancellationTokenSource? _cts;

    public QueueRunner(
        EngineLayout engine,
        IReadOnlyList<QueueJob> jobs,
        Action<QueueJob> onChanged,
        Action<QueueJob, string> onLog,
        Action<int, int, double> onOverall)
    {
        _engine = engine;
        _jobs = jobs;
        _onChanged = onChanged;
        _onLog = onLog;
        _onOverall = onOverall;
    }

    public bool IsRunning => _cts != null;

    public void Cancel() => _cts?.Cancel();

    public async Task RunAsync(bool rerunDone = false, CancellationToken ct = default)
    {
        using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct);
        _cts = linked;
        var finished = 0;
        var prevRan = false;
        try
        {
            foreach (var job in _jobs)
            {
                if (linked.IsCancellationRequested) break;

                if (!job.Enabled)
                {
                    job.Status = QueueJobStatus.Skipped;
                    job.Message = "未启用，跳过";
                    job.FinishedAt = DateTime.Now;
                    _onChanged(job);
                    finished++;
                    _onOverall(finished, _jobs.Count, 0);
                    continue;
                }
                if (!rerunDone && job.Status == QueueJobStatus.Succeeded)
                {
                    job.Message = "已完成，跳过（勾选重跑已完成项可覆盖）";
                    _onChanged(job);
                    finished++;
                    _onOverall(finished, _jobs.Count, 0);
                    continue;
                }

                // 相邻任务之间稍作冷却：上一个刚结束时 GPU/Vulkan 上下文、显存可能未释放干净，
                // ncnn 在零间隔接手时偶发启动即崩溃（视频 0 帧、音轨照常 copy）。
                if (prevRan && !linked.IsCancellationRequested)
                {
                    _onLog(job, $"任务衔接：等待 {InterJobCooldown.TotalSeconds:0} 秒释放 GPU 上下文…");
                    try { await Task.Delay(InterJobCooldown, linked.Token); }
                    catch (OperationCanceledException) { break; }
                }
                prevRan = true;

                job.ResetForRun();
                job.Status = QueueJobStatus.Running;
                job.StartedAt = DateTime.Now;
                _onChanged(job);
                _onOverall(finished, _jobs.Count, 0);

                try
                {
                    var cfg = job.Settings;
                    if (!File.Exists(cfg.SourcePath))
                        throw new InvalidOperationException("源视频不存在：" + cfg.SourcePath);
                    if (string.IsNullOrWhiteSpace(cfg.OutputPath))
                        throw new InvalidOperationException("请指定输出文件");
                    var missing = _engine.Missing(cfg.Model, cfg.SuperResEngine);
                    if (missing.Count > 0)
                        throw new InvalidOperationException("引擎不完整：" + string.Join("、", missing));

                    RunOutcome outcome = new(false, "");
                    var retries = 0;
                    for (var attempt = 0; attempt <= StartupRetryLimit; attempt++)
                    {
                        var service = new PipelineService(_engine, cfg, ev => HandleEvent(job, ev));
                        outcome = await service.RunAsync(linked.Token);

                        // 仅对「视频生产首段启动即崩溃」重试：释放资源后大概率能恢复。
                        // 判重/探源等其它失败不重试，避免掩盖真正的问题。
                        if (outcome.Success || !service.LastFailureEarly || linked.IsCancellationRequested)
                            break;
                        if (attempt == StartupRetryLimit) break;
                        retries++;
                        _onLog(job, "检测到视频生产阶段启动即断流，冷却后自动重试一次…");
                        job.Progress = 0;
                        _onChanged(job);
                        try { await Task.Delay(InterJobCooldown, linked.Token); }
                        catch (OperationCanceledException) { throw; }
                    }

                    job.Status = outcome.Success ? QueueJobStatus.Succeeded : QueueJobStatus.Failed;
                    job.Message = outcome.Message + (retries > 0 && !outcome.Success
                        ? $"（启动失败，已自动重试 {retries} 次仍失败）" : "");
                    if (outcome.Success) job.Progress = 100;
                }
                catch (OperationCanceledException)
                {
                    job.Status = QueueJobStatus.Canceled;
                    job.Message = "已取消";
                }
                catch (Exception ex)
                {
                    job.Status = QueueJobStatus.Failed;
                    job.Message = "异常：" + ex.Message;
                }

                job.FinishedAt = DateTime.Now;
                _onChanged(job);
                finished++;
                _onOverall(finished, _jobs.Count, job.Progress);
            }
        }
        finally
        {
            _cts = null;
            _onOverall(finished, _jobs.Count, 0);
        }
    }

    private void HandleEvent(QueueJob job, PipelineEvent ev)
    {
        var prefix = ev.Step > 0 ? $"[{ev.Step}/5] " : "";
        _onLog(job, prefix + ev.Message);
        if (ev.Progress.HasValue)
            job.Progress = Math.Clamp(ev.Progress.Value, 0, 100);
        else
            job.Progress = Math.Max(job.Progress, ev.Step * 20.0);
        _onChanged(job);
    }
}
