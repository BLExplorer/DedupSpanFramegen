namespace DedupSpanFramegen.Models;

/// <summary>
/// 判重预扫的结论。只有确认重复帧是容器 pulldown 强行提起来的，Dedup 才为 true；
/// 静场/黑场造成的相似帧一律不删。
/// </summary>
public sealed record DupDecision(bool Dedup, double SlotFps, string Reason, string Detail);
