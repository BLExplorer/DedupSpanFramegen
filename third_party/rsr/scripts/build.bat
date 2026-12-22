@echo off
setlocal
REM RealPLKSR / HIP build for Windows (hipcc direct, no CMake).
REM CMake HIP language is unsupported on Windows; vcvars64.bat needs reg.exe
REM which may be blocked, so INCLUDE/LIB are assembled by hand.
set PROJ=%~dp0..
cd /d "%PROJ%"

REM ---------- locate HIP SDK ----------
set HIP_PATH=%RSR_HIP%
if not "%HIP_PATH%"=="" goto hip_ok
if exist "C:\Program Files\AMD\ROCm\7.2\bin\hipcc.exe" set HIP_PATH=C:\Program Files\AMD\ROCm\7.2
if not "%HIP_PATH%"=="" goto hip_ok
if exist "C:\ROCmSetup\sdk\PFiles64\AMD\ROCm\7.2\bin\hipcc.exe" set HIP_PATH=C:\ROCmSetup\sdk\PFiles64\AMD\ROCm\7.2
if not "%HIP_PATH%"=="" goto hip_ok
echo [X] HIP SDK (hipcc.exe) not found
exit /b 1
:hip_ok
echo HIP SDK : %HIP_PATH%

REM ---------- MSVC + Windows SDK (via junction, no spaces) ----------
if exist C:\rvct\include goto msvc_ok
mklink /J C:\rvct "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207"
:msvc_ok
if exist C:\rsdk\Include goto sdk_ok
mklink /J C:\rsdk "C:\Program Files (x86)\Windows Kits\10"
:sdk_ok
if not exist C:\rvct\include echo [X] MSVC headers missing & exit /b 1

set SDKV=10.0.26100.0
set INCLUDE=C:\rvct\include;C:\rsdk\Include\%SDKV%\ucrt;C:\rsdk\Include\%SDKV%\um;C:\rsdk\Include\%SDKV%\shared
set LIB=C:\rvct\lib\x64;C:\rsdk\Lib\%SDKV%\ucrt\x64;C:\rsdk\Lib\%SDKV%\um\x64
set PATH=%HIP_PATH%\bin;%PATH%
set HIP_PLATFORM=amd
set SYSINC=-isystem C:\rvct\include -isystem C:\rsdk\Include\%SDKV%\ucrt -isystem C:\rsdk\Include\%SDKV%\um -isystem C:\rsdk\Include\%SDKV%\shared
set SYSLIB=-LC:\rvct\lib\x64 -LC:\rsdk\Lib\%SDKV%\ucrt\x64 -LC:\rsdk\Lib\%SDKV%\um\x64
set FLAGS=-std=c++17 --offload-arch=gfx1201 -O3 -fno-math-errno -Wno-unused-value -Wno-deprecated-declarations -Wno-unused-variable -Wno-unused-but-set-variable -Wno-ignored-attributes -Wno-macro-redefined

if not exist out\obj mkdir out\obj
set FAILED=0

call :cc src\gpu.hip
call :cc src\kernels.hip
call :cc src\conv.hip
call :cc src\conv_wmma.hip
call :cc src\model.hip
call :cc src\main.hip
call :cc src\model_spec.cpp
call :cc src\safetensors.cpp
call :cc src\video.cpp

if not "%FAILED%"=="0" echo.& echo [X] compile failed & exit /b 1

echo.
echo ^>^>^> link
hipcc %FLAGS% %SYSINC% out\obj\gpu.o out\obj\kernels.o out\obj\conv.o out\obj\conv_wmma.o out\obj\model.o out\obj\main.o out\obj\model_spec.o out\obj\safetensors.o out\obj\video.o -o out\rsr.exe %SYSLIB% "%HIP_PATH%\lib\rocblas.lib" "%HIP_PATH%\lib\amdhip64.lib"
if errorlevel 1 echo [X] link failed & exit /b 1
echo.
echo BUILD_OK  out\rsr.exe
exit /b 0

:cc
echo.
echo ^>^>^> compile %~nx1
hipcc %FLAGS% %SYSINC% -Isrc -I"%HIP_PATH%\include" -c "%1" -o "out\obj\%~n1.o"
if errorlevel 1 set FAILED=1& echo !! FAILED %~nx1
exit /b 0
