using System.Diagnostics;
using System.Text;

namespace DedupSpanFramegen.Services;

public sealed record CommandResult(int ExitCode, string StdOut, string StdErr)
{
    public bool Success => ExitCode == 0;
}

/// <summary>
/// 进程与二进制管道的统一封装。所有外部命令都从这里起，
/// 保证环境变量、取消、日志回收行为一致。
/// </summary>
public static class ProcessRunner
{
    public static ProcessStartInfo Create(string exe, IEnumerable<string> args,
        string? workDir = null, IReadOnlyDictionary<string, string>? env = null,
        bool redirectStdIn = false, bool redirectStdOut = true, bool redirectStdErr = true)
    {
        var psi = new ProcessStartInfo(exe)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = redirectStdIn,
            RedirectStandardOutput = redirectStdOut,
            RedirectStandardError = redirectStdErr,
        };
        foreach (var a in args) psi.ArgumentList.Add(a);
        if (!string.IsNullOrWhiteSpace(workDir)) psi.WorkingDirectory = workDir;
        if (env != null)
            foreach (var kv in env) psi.Environment[kv.Key] = kv.Value;
        return psi;
    }

    public static async Task<CommandResult> RunTextAsync(ProcessStartInfo psi,
        Action<string>? onStdout = null, Action<string>? onStderr = null,
        CancellationToken ct = default)
    {
        using var p = new Process { StartInfo = psi };
        p.Start();
        var outSb = new StringBuilder();
        var errSb = new StringBuilder();
        var outTask = ReadAsync(p.StandardOutput, line =>
        {
            lock (outSb) outSb.AppendLine(line);
            onStdout?.Invoke(line);
        }, ct);
        var errTask = ReadAsync(p.StandardError, line =>
        {
            lock (errSb) errSb.AppendLine(line);
            onStderr?.Invoke(line);
        }, ct);
        await WaitAsync(p, ct);
        await Task.WhenAll(outTask, errTask);
        return new CommandResult(p.ExitCode, outSb.ToString(), errSb.ToString());
    }

    /// <summary>
    /// 把 n 个进程用 stdout -> stdin 串成管道（第 0 个无 stdin）。
    /// 返回每个进程的退出码；任意一个非 0 视为失败（等价 bash pipefail）。
    /// </summary>
    public static async Task<int[]> RunChainAsync(IReadOnlyList<ProcessStartInfo> psis,
        Action<int, string>? onStderr = null, Action<string>? onLastStdout = null,
        CancellationToken ct = default)
    {
        var processes = new List<Process>();
        try
        {
            foreach (var psi in psis)
            {
                var p = new Process { StartInfo = psi };
                p.Start();
                processes.Add(p);
            }

            // 所有 stderr 必须并发抽干，否则 4K 管道会因日志缓冲区满而死锁。
            var errTasks = processes.Select((p, i) => ReadAsync(p.StandardError,
                line => onStderr?.Invoke(i, line), ct)).ToArray();
            var lastOutTask = ReadAsync(processes[^1].StandardOutput,
                line => onLastStdout?.Invoke(line), ct);

            var pumpTasks = new List<Task>();
            for (var i = 0; i < processes.Count - 1; i++)
                pumpTasks.Add(PumpAsync(processes[i].StandardOutput.BaseStream,
                    processes[i + 1].StandardInput.BaseStream, ct));

            await Task.WhenAll(pumpTasks);
            // 末级 stdin 收到 EOF；ffmpeg 才会正常收尾并写出 moov。
            try { processes[^1].StandardInput.Close(); } catch { /* 已由 pump 关闭 */ }

            foreach (var p in processes) await WaitAsync(p, ct);
            await Task.WhenAll(errTasks.Append(lastOutTask));
            return processes.Select(p => p.ExitCode).ToArray();
        }
        finally
        {
            foreach (var p in processes)
            {
                if (!p.HasExited) TryKill(p);
                p.Dispose();
            }
        }
    }

    /// <summary>两级管道：producer stdout -> consumer stdin（判重预扫用）。</summary>
    public static async Task<int[]> RunPairAsync(ProcessStartInfo producer, ProcessStartInfo consumer,
        Action<string>? producerErr = null, Action<string>? consumerOut = null,
        Action<string>? consumerErr = null, CancellationToken ct = default)
        => await RunChainAsync(
            new[] { producer, consumer },
            (i, line) => { if (i == 0) producerErr?.Invoke(line); else consumerErr?.Invoke(line); },
            line => consumerOut?.Invoke(line), ct);

    private static async Task ReadAsync(StreamReader reader, Action<string> onLine, CancellationToken ct)
    {
        try
        {
            string? line;
            while ((line = await reader.ReadLineAsync(ct)) != null)
            {
                onLine(line);
                ct.ThrowIfCancellationRequested();
            }
        }
        catch (OperationCanceledException) { }
        catch (ObjectDisposedException) { }
        catch (IOException) { }
    }

    private static async Task PumpAsync(Stream src, Stream dst, CancellationToken ct)
    {
        var buffer = new byte[1 << 20]; // 1 MiB，4K RGBA 一帧 33 MB，分块搬运不占大内存
        try
        {
            int n;
            while ((n = await src.ReadAsync(buffer, ct)) > 0)
            {
                await dst.WriteAsync(buffer.AsMemory(0, n), ct);
                ct.ThrowIfCancellationRequested();
            }
            await dst.FlushAsync(ct);
        }
        finally
        {
            try { dst.Dispose(); } catch { /* 下游可能已退出 */ }
        }
    }

    private static async Task WaitAsync(Process p, CancellationToken ct)
    {
        try { await p.WaitForExitAsync(ct); }
        catch (OperationCanceledException)
        {
            TryKill(p);
            await p.WaitForExitAsync(CancellationToken.None);
            throw;
        }
    }

    public static void TryKill(Process p)
    {
        try { if (!p.HasExited) p.Kill(entireProcessTree: true); }
        catch { /* 进程可能刚好退出 */ }
    }
}
