param(
    [string]$EnginePath = 'C:\Users\mxy47\WorkBuddy\2026-11-23-20-43-28\dist\dedup-span-framegen',
    [string]$Output     = (Join-Path $PSScriptRoot 'publish\DedupSpanFramegen'),
    [switch]$Zip,
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'

if (-not $SkipBuild) {
    Write-Host '>>> Publishing self-contained WinUI 3 app (no .NET / Windows App SDK needed on target)'
    dotnet publish (Join-Path $PSScriptRoot 'src\DedupSpanFramegen\DedupSpanFramegen.csproj') `
        -c Release -r win-x64 --self-contained true -o $Output
    if ($LASTEXITCODE -ne 0) { throw 'dotnet publish failed' }
}

# Base portable engine files required before bundling extra assets.
$required = @(
    'bin\ffmpeg.exe', 'bin\ffprobe.exe', 'bin\fsr_framegen.exe',
    'lib\vapoursynth\vapoursynth.pyd',
    'python\python.exe', 'scripts\probe_target.py', 'scripts\span_vs_rgba.py',
    'scripts\_deps\detect_dup.py', 'scripts\_deps\build_keep.py',
    'scripts\_deps\fg_flow_stream.py'
)
foreach ($rel in $required) {
    if (-not (Test-Path (Join-Path $EnginePath $rel))) { throw "Missing engine file: $rel (use -EnginePath)" }
}

Write-Host ">>> Copying portable engine to $Output\engine"
$dest = Join-Path $Output 'engine'
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Copy-Item -Path (Join-Path $EnginePath '*') -Destination $dest -Recurse -Force

# fsr_framegen.exe now auto-selects the high-performance D3D12 adapter natively.
# The old d3d12.dll proxy (tools/gpusel) is obsolete and must NOT ship: it intercepts
# D3D12CreateDevice and can conflict with the new selection logic.
$oldProxy = Join-Path $dest 'bin\d3d12.dll'
if (Test-Path $oldProxy) { Remove-Item $oldProxy -Force }

# Merge bundled extras: ncnn wheel, extra super-res models, ncnn inference script.
$bundled = Join-Path $PSScriptRoot 'bundled'
if (Test-Path $bundled) {
    Write-Host '>>> Merging bundled models / ncnn runtime / inference script'
    Copy-Item -Path (Join-Path $bundled 'models\*') -Destination (Join-Path $dest 'models') -Recurse -Force
    Copy-Item -Path (Join-Path $bundled 'scripts\*') -Destination (Join-Path $dest 'scripts') -Recurse -Force
    $sp = Join-Path $dest 'python\Lib\site-packages'
    New-Item -ItemType Directory -Force -Path $sp | Out-Null
    Copy-Item -Path (Join-Path $bundled 'python_ncnn\*') -Destination $sp -Recurse -Force
}

foreach ($notice in @('LICENSE', 'THIRD_PARTY_NOTICES.txt')) {
    Copy-Item -Path (Join-Path $PSScriptRoot $notice) -Destination (Join-Path $Output $notice) -Force
}

Write-Host '>>> Done'
Get-ChildItem $Output | Select-Object Name, Length | Format-Table -AutoSize

if ($Zip) {
    $zipPath = $Output + '.zip'
    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    Write-Host ">>> Compressing $zipPath"
    Compress-Archive -Path (Join-Path $Output '*') -DestinationPath $zipPath -CompressionLevel Optimal
    Write-Host ">>> $zipPath"
}
