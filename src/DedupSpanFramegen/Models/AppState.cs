namespace DedupSpanFramegen.Models;

public static class AppState
{
    public static AppSettings Settings { get; } = AppSettings.Load();
    public static EngineLayout? Engine { get; set; }
}
