using DedupSpanFramegen.Models;

namespace DedupSpanFramegen.Views;

public sealed class CheckRow
{
    public CheckRow(CheckResult result) => Result = result;

    public CheckResult Result { get; }
    public string OkText => Result.Ok ? "OK" : "FAIL";
    public string Name => Result.Name;
    public string Detail => Result.Detail;
}
