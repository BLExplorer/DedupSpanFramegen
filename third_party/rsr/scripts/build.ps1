# ============================================================================
#  Windows 构建入口（薄封装，真正干活的是 build.bat）
#
#  为什么不用 CMake：AMD 文档明确写着 CMake HIP Language 在 Windows 上
#  是 "Unsupported"；而 vcvars64.bat 内部依赖 reg.exe，在受限环境会被拦。
#  所以 build.bat 直接调 hipcc，并手工拼 INCLUDE/LIB（走无空格 junction）。
#
#  用法:
#    powershell -ExecutionPolicy Bypass -File scripts\build.ps1
#    $env:RSR_HIP = "C:\Program Files\AMD\ROCm\7.2"; ...\build.ps1   # 指定 SDK
# ============================================================================
param(
    [string]$RocmRoot = ""
)

$ErrorActionPreference = "Stop"
$projRoot = Split-Path -Parent $PSScriptRoot

if ($RocmRoot) { $env:RSR_HIP = $RocmRoot }

$bat = Join-Path $PSScriptRoot "build.bat"
if (-not (Test-Path $bat)) { throw "找不到 scripts\build.bat" }

Push-Location $projRoot
try {
    & cmd.exe /c "`"$bat`""
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}

if ($code -ne 0) {
    Write-Host ""
    Write-Host "构建失败（exit $code）。常见原因：" -ForegroundColor Red
    Write-Host "  1) 没有 HIP SDK      -> 先跑 scripts\install_toolchain.ps1"
    Write-Host "  2) 没有 MSVC 头文件  -> 装 VS BuildTools 的「使用 C++ 的桌面开发」"
    Write-Host "  3) gfx 架构不匹配    -> 改 build.bat 里的 --offload-arch（如 gfx1200/gfx1100）"
    exit $code
}

$exe = Join-Path $projRoot "out\rsr.exe"
if (Test-Path $exe) {
    Write-Host ""
    Write-Host "下一步：" -ForegroundColor Cyan
    Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\run.ps1 --info"
    Write-Host "  powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -i in.mkv -o out.mkv -m models\2x.safetensors"
}
