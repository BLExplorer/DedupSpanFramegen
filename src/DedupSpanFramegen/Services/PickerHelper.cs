using Microsoft.UI.Xaml;
using Windows.Storage.Pickers;

namespace DedupSpanFramegen.Services;

/// <summary>未打包 WinUI 3 里，文件选择器必须显式绑定窗口句柄。</summary>
public static class PickerHelper
{
    public static void Bind(FileOpenPicker picker) => Initialize(picker);
    public static void Bind(FolderPicker picker) => Initialize(picker);
    public static void Bind(FileSavePicker picker) => Initialize(picker);

    private static void Initialize(object picker)
    {
        var window = App.MainWindow;
        if (window == null) return;
        var hwnd = WinRT.Interop.WindowNative.GetWindowHandle(window);
        WinRT.Interop.InitializeWithWindow.Initialize(picker, hwnd);
    }
}
