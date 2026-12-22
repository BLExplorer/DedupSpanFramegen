namespace DedupSpanFramegen.Models;

public enum EventLevel { Info, Warn, Error, Success }

public sealed record PipelineEvent(int Step, string Message, EventLevel Level = EventLevel.Info,
    double? Progress = null, DateTime? Time = null);
