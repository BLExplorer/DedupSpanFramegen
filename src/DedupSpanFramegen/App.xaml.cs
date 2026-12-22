using Microsoft.UI.Xaml;

namespace DedupSpanFramegen;

public partial class App : Application
{
    public static MainWindow? MainWindow { get; private set; }

    public App()
    {
        InitializeComponent();
        AppDomain.CurrentDomain.UnhandledException += (_, e) =>
            Diag("Unhandled: " + e.ExceptionObject);
        TaskScheduler.UnobservedTaskException += (_, e) =>
            Diag("Unobserved: " + e.Exception);
    }

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        try
        {
            Diag("OnLaunched");
            MainWindow = new MainWindow();
            Diag("MainWindow created");
            MainWindow.Activate();
            Diag("Activated");
        }
        catch (Exception ex)
        {
            Diag("Startup failed: " + ex);
            throw;
        }
    }

    internal static void Diag(string message)
    {
        try
        {
            var dir = Path.Combine(Environment.GetFolderPath(
                Environment.SpecialFolder.LocalApplicationData), "DedupSpanFramegen");
            Directory.CreateDirectory(dir);
            File.AppendAllText(Path.Combine(dir, "startup.log"),
                $"{DateTime.Now:yyyy-MM-dd HH:mm:ss} {message}{Environment.NewLine}");
        }
        catch { /* 诊断失败不能影响启动 */ }
    }
}
