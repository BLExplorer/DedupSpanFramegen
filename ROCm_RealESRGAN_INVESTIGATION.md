# ROCm 10.2 / Real-ESRGAN 调查记录（交接文档）

> 用途：把本机折腾 ROCm 的全过程、实测数据、卡死根因和已排除方向整理清楚，供接手模型继续处理。
> 本文件自包含，接手方无需阅读历史对话。写于 2026-11-25。

---

## ⚠️ 重大更新（2026-11-25 下午）：ROCm 卷积已能安全跑通，旧结论作废

**第 4 节「ROCm 卷积路径必死」的判断已被推翻。** 用户把显示器改接主板核显后，
按 `tests/rocm_guard/README_SAFE_RUN.md` 的四道闸门重测，**四个阶段全部通过，全程未死机**：

| 阶段 | 配置 | 耗时 | 峰值显存 |
|---|---|---|---|
| phase 0 | tile128 fp32, 540p | 42.8 s/帧 | 0.17 GiB |
| phase 2 | tile512 fp32, 540p | 26.97 s/帧 | 0.73 GiB |
| phase 2 | tile512 fp16, 540p | 1.98 s/帧 | 0.65 GiB |
| phase 2 | tile768 fp16, 540p | 1.29 s/帧 | 0.95 GiB |
| phase 3 | tile512 fp16, **1080p 真尺寸** | **6.08 s/帧** | **0.84 GiB** |

- **根因确认（与第 4 节不同）**：真正死机原因不是 CK DLL 本身，而是**计算进程显存溢出 + 4K 桌面同卡占用**叠加越过 15.92 GiB，WDDM 把显存分页到系统内存，DWM 合成器饿死导致整机冻结。核显输出显示（桌面不再占计算卡）+ 关 Winograd/GEMM/FFT solver + torch 显存上限 0.40 + 外部看门狗，四道闸门叠加后 workspace 从 13.27 GiB 降到 <1 GiB，问题消失。CK DLL 预加载仍保留作保险，但已不是主因。
- **现状**：ROCm 此路可安全跑，显存余量很大（0.84 / 6.37 GiB）。但 6 s/帧 对逐帧视频仍不划算（8 帧约 48 s），且这批探针用随机图/未加载真实权重，**画质完全未验证**。
- **真实权重验证已完成（phase 4）**：`tests/rocm_guard/real_weight_probe.py` 加载 x2plus 真实权重 + 真实源帧（1798/1799），1080p tile512 fp16，首遍 8.02s、稳态 **6.72 s/帧**，峰值显存 0.83 GiB。画质：锐度 151/155 vs SPAN 的 71.6/59.6（约 2.3x，明显过锐），与 SPAN 的 PSNR 31.6 dB（风格差异）。对比图 `tests/rocm_guard/real_weight_visual.png`：RealESRGAN 把衬衫织纹和树叶刻得很硬，SPAN 明显更自然——与此前 ROCm/DirectML 的结论一致。
- **提速实测（重要更新）**：6.72 s/帧 是刻意保守设置下的数字，逐项放开后累计提速 **14.3 倍到 0.47 s/帧**（画质 PSNR/锐度全程一致）：
  1. 关 `AMD_SERIALIZE_KERNEL`（串行化是定位卡死用，白扔 2x）：6.72→3.22 s/帧（2.1x）
  2. 开 Winograd solver：3.22→0.594 s/帧（5.4x），峰值显存反从 0.83 降到 0.55 GiB
  3. 开 GEMM + `MIOPEN_FIND_MODE=NORMAL`：0.594→0.471 s/帧（1.26x），首遍搜索 41.6s、缓存命中后 14.4s
  - 最优配置已固化进 `real_weight_probe.py` 默认值，接手方直接跑 phase 4 即是快配置。**安全前提不变**：峰值 0.55 GiB，torch 上限 6.37 + 外部看门狗 + 核显输出三重保护。
- **最终建议**：ROCm 现在可安全稳定跑且已提速到 0.47 s/帧（约 2 帧/秒），"速度不划算"不再是主要障碍；但**画质过锐**（锐度 151 vs SPAN 71，衬衫织纹/树叶被刻硬）仍未解决。若要用它，下一步应调 RealESRGAN 权重/网络（更轻的 RRDB block 或做锐度约束）而非继续提速。产品侧当前 CPU 边缘选择性锐化（edge a0.45，26.6 ms/帧、锐度接近但纹理自然）仍是更稳妥的选择。
- 脚本在 `tests/rocm_guard/`：`guard_run.py`（父进程看门狗，含 phase 0–4）、`conv_probe.py`（合成图探针）、`real_weight_probe.py`（真实权重探针），均已修好若干 bug（阻塞 readline、fp16 输入 dtype、上采样次数、日志刷屏、np.float32 JSON 序列化）。
- 下文第 4 节及之后保留作为历史诊断记录，**结论以本节为准**。

---

## 0. 一句话背景

用户希望体验「能走 ROCm 10.2 的超分/插帧模型」，觉得现有 SPAN 2x 对压缩过的视频偏糊，想试试 Real-ESRGAN 逼近照片级锐度。
我在本机搭了 Windows 原生 ROCm + PyTorch，跑通了 Real-ESRGAN，但**提速实验（fp16 / 大 tile）触发 MIOpen 卷积路径问题，两次把整机跑死机**。
当前产品最终没有采用 Real-ESRGAN，而是用了一个更轻的方案（见第 6 节）。接手要处理的核心问题是：**ROCm/MIOpen 卷积路径为什么在 fp16/大 tile 下 OOM 并死机，能否安全跑通**。

---

## 1. 硬件与软件环境（关键：实验机 ≠ 用户笔记本）

| 项目 | 值 |
|---|---|
| 实验机 GPU | AMD Radeon RX 9070 XT（gfx1201），15.92 GiB 显存 |
| 实验机核显 | ROCm 默认把核显列为 device 0，必须 `HIP_VISIBLE_DEVICES=1` 才用到独显 |
| 用户笔记本 | RX 6800M（RDNA2），本次 ROCm 实验**没有**在它上面跑 |
| 系统 | Windows 原生 ROCm（非 WSL2） |
| Python 环境 | `C:\remv`（必须用短路径，见 2.1） |
| torch | `2.15.0+rocm10.2.0`，HIP `7.17.26434` |
| 验证状态 | `torch.cuda.is_available() = True` |

> ⚠️ 别搞混：之前另一批 SPAN/插帧测速是在用户 6800M 上做的，与本文档的 ROCm 实验不是同一台机器。本文档所有日志都来自实验机 9070 XT。

---

## 2. 环境搭建（已成功，可直接复用）

### 2.1 venv 必须用短路径
项目内长路径 `C:\Users\mxy47\WorkBuddy\...\DedupSpanFramegen\.venv` 安装失败——Windows 260 字符路径上限，hipblaslt 的 TensileLibrary 文件名过长。
改用 `C:\remv` 后成功：

```bat
py -3.12 -m venv C:\remv
C:\remv\Scripts\python.exe -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1201]==2.15.0+rocm10.2.0" "torchvision[device-gfx1201]==0.29.2+rocm10.2.0" opencv-python-headless
```

### 2.2 模型文件（已下载）
- `models_work/realesrgan/RealESRGAN_x2plus.pth`（67 MB）
- `models_work/realesrgan/RealESRGAN_x4plus.pth`（67 MB）
- 来源：GitHub release；用自写 `RRDBNet`（BasicSR 结构）加载，`state_dict` 完全匹配（`strict=True` 通过）。

---

## 3. 已完成的实验与结论

### 3.1 首跑成功：Real-ESRGAN 能跑，但慢且过锐
脚本 `tests/realesrgan_cmp.py`，8 帧源片（`E:/115down/ext.16.10.06.lilly.ford.mp4`，帧 1798–1805），与 SPAN 2x 输出同帧对比。
日志原文 `tests/realesrgan_cmp/run.log`：

```
resrgan_x2: 59.40s for 8 frames (7425 ms/frame)
resrgan_x4: 161.80s for 8 frames (20225 ms/frame)
resrgan_x2 vs SPAN: mean PSNR 31.65 dB, sharpness 148.4 (SPAN 64.7)
resrgan_x4 vs SPAN: mean PSNR 28.06 dB, sharpness 371.7 (SPAN 64.7)
```

结论：
- 速度远慢于 SPAN（SPAN 约 227 ms/帧，x2 慢 30 倍）。
- 明显过锐：x2 锐度是 SPAN 的 2.3 倍，x4→2x 是 5.7 倍，衬衫/树叶纹理被刻成噪点。
- PSNR 是风格差异（非对真值保真度），不代表谁更「准」。
- 对照图：`tests/realesrgan_cmp/visual.png`。

### 3.2 fp16 / 大 tile 提速尝试 → OOM + 整机死机
脚本 `tests/realesrgan_fp16_bench.py`（tile 512/768/1024/1536/2048，fp16/fp32 扫描，显存统计）。
关键日志 `tests/realesrgan_cmp/summary.txt`、`cfg_*.log`：

```
x2 fp32 tile512      FAILED: OutOfMemoryError: Tried to allocate 36.00 MiB.
    GPU total 15.92 GiB, 2.17 GiB free, 13.53 GiB allowed,
    13.27 GiB allocated by PyTorch
x2 fp16 tile512      FAILED: ... 12.73 GiB allocated by PyTorch
x2 fp16 tile768      FAILED: ... 12.98 GiB allocated by PyTorch
START x2 fp16 tile1024        ← 这一项之后进程再没返回，整机死机
```

- 第一次在 `fp16_visual.png` 生成前后整机死机（需重启）。
- 重启后按安全策略逐项跑，三个配置都在 MIOpen 首轮 workspace/kernel 阶段吃掉约 13 GB 显存后 OOM。
- 去掉显存上限（原来设了 `memory_fraction=0.85`）后，单配置测试再次把整机跑卡死，当时用户正在浏览网页。
- 脚本已内置上限 1024、`BENCH_CONFIG` 单配置运行，但仍不安全。

---

## 4. 核心问题：MIOpen 卷积路径诊断

### 4.1 现象
- 矩阵乘（GEMM）正常：256² 矩阵乘 2.18s。
- **任何 Conv2d 都挂**：`Conv2d(3→64或12→64或256→256, 256², fp32)` 在 90–150s 超时内无输出。
- 死机后连 256×256 小卷积都会挂住 → 说明 ROCm/Adrenalin 栈被整体挂死，只能重启。

### 4.2 诊断过程（日志证据）
`MIOPEN_ENABLE_LOGGING=1 MIOPEN_LOG_LEVEL=7 MIOPEN_ENABLE_LOGGING_ELAPSED_TIME=1`：
`tests/realesrgan_cmp/miopen_trace.log`：

```
ITX-ROG-MIKU 0 MIOpen 0.000: Info [get_device_name] Raw device name: gfx1201
ITX-ROG-MIKU 0 MIOpen 0.257: Info [OpenDynamicLibrary] Loading Composable Kernel dynamic library:
    ...\_rocm_sdk_libraries\bin\MIOpenCKGroupedConv_gfx1201.dll
← 打印这行后再无输出，进程卡死
```

**根因定位**：首次 Conv2d 触发加载约 350 MB 的 `MIOpenCKGroupedConv_gfx1201.dll` 时挂死。这是 gfx1201 Windows 上 Composable Kernel DLL 在 GPU context 建立之后才加载的问题。上游 TheRock issue #2591 / #9791 记录 gfx1201/gfx1151 在 Windows 上该 DLL 加载要 8–11s，某些主机会直接挂。

### 4.3 可缓解但没根治的办法：预加载 CK DLL
在 `import torch` **之前**预加载（脚本已内置，见 `tests/realesrgan_fp16_bench.py` 顶部）：

```python
import ctypes, os
_LIB = r"C:\remv\Lib\site-packages\_rocm_sdk_libraries\bin"
_CORE = r"C:\remv\Lib\site-packages\_rocm_sdk_core\bin"
os.add_dll_directory(_CORE)
os.add_dll_directory(_LIB)
ctypes.WinDLL("MIOpen.dll")
ctypes.WinDLL("MIOpenCKGroupedConv_gfx1201.dll")
```

预加载后能跑通卷积，日志 `ck_preload3.log` / `ck_preload4.log`：

```
MIOpen dll 0.041
CK preload 0.079
conv ok 14.47 (1, 64, 64, 64)       ← fp32 首 conv 14.47s
conv1 0.212 / conv2 0.0             ← 之后缓存命中，0s
fp16_1 80.352 / fp16_2 0.0          ← fp16 首 conv 80s，之后 0s
```

但：**预加载只解决「首 conv 挂死」，不解决「整图推理吃满显存 OOM → 整机死机」**。后面逐项跑分仍全部 OOM/死机。

### 4.4 三个 MIOpen 警告不是原因
```
[ParseAndLoadDb] File is unreadable: gfx120140.HIP.fdb.txt
[LgbmMetadata] LGBM metadata load failed: lgbm_model_meta.json; picker will abstain
[LgbmPcfgMetadata] lgbm_pcfg: cannot open lgbm_pcfg.bin; picker will abstain
```
换全新 `MIOPEN_CUSTOM_CACHE_DIR` 后仍挂 → 这三个只是 heuristic 回退警告，非死机主因。

---

## 5. 已排除的替代路线（别重复踩）

| 路线 | 结果 |
|---|---|
| Real-ESRGAN vsncnn（ncnn Vulkan） | RRDBNet 转 ncnn 后 `get_frame` 段错误（RC=139），模型初始化正常，一取帧就崩；固化动态 shape、关 fp16 均无效 |
| ONNX Runtime DirectML | `SceneWorks/real-esrgan-onnx`（BSD-3-Clause，许可证兼容）能跑全 4K，但 **24.0–24.6 s/帧**，比 ROCm 还慢 3 倍；且仍过锐 |
| onnxsim 简化 ONNX | onnx 1.23 + onnxsim 0.8.1 版本不兼容，报 `Unrecognized attribute: onnxsim_transient_constant` |
| 1xDeH264_realplksr | vsncnn 不支持 Shape/Where/ScatterND/Tile 等算子，加载即崩；许可证不明确 |
| 1x_StarSample_V2.0_Lite | 能在 vsncnn 跑（1080p 190 ms/帧），但 CC-BY-NC-SA-4.0，与产品 MIT 冲突 |
| ClearReality4x / 4x_ClearRealityV1 | 降 4x→2x 输出全黑，不可用 |

相关脚本：`tests/realesrgan_onnx_cmp/ort_cmp.py`、`tests/x1_cmp.py`、`tests/x2_models/`。

---

## 6. 产品最终采用的方案（不需要 ROCm）

用户要求在 SPAN 基础上锐化逼近 RealESRGAN。最终没有引入 GAN，而是**边缘选择性 USM**：Canny 边缘 mask 只强化大轮廓，不动织物纹理。

- 参数：960×540 mask（GaussianBlur σ=0.5 → Canny 35/95 → dilate 3×3 → 放大 3840×2160），USM radius=1.0 amount=0.45。
- 锐度：a=0.45 已达 152.3，与 RealESRGAN 的 149.7 相当，但纹理更自然。
- 性能：完整核心约 **26.6 ms/帧**（纯 CPU，不占 GPU），约为 SPAN 227 ms/帧的 12%。
- 已产品化：`SharpenMode`（edge/strong/off，默认 edge）+ `SharpenAmount`（0.45），随 settings/queue 持久化；规范脚本 `bundled/scripts/_deps/sharpen_rgba.py`。
- 对比图：`tests/sharpen_pipeline/sharpen_final.png`、本次新做的 `tests/bex_sharpen/bex_sharpen_compare.png`。

**所以：如果目标只是「让 SPAN 更锐」，产品侧已经解决，不必再碰 ROCm。接手模型要处理的是「能否让 ROCm 上的 Real-ESRGAN 这类 GAN 模型安全、快速跑起来」这个独立问题。**

---

## 7. ⚠️ 安全约束（必须遵守，血的教训）

1. **这台机器用户日常在用**（看网页、办公）。ROCm 卷积任务已两次导致整机死机，用户明确表达过不满（"我在看网页呢，又卡死了，我是不能干别的事吗"）。
2. **禁止**在用户使用机器时启动任何 ROCm 卷积任务。若确需测试，必须先让用户明确确认机器空闲且接受死机风险。
3. 尽量用 WSL2 或另一台机器跑 ROCm，不要在 Windows 交互式桌面跑。
4. 任何跑分都要：单配置独立进程 + 外部看门狗（超时强杀）+ 不设显存上限反而要设更保守的 workspace 上限，且只跑 1–2 帧。
5. 一旦死机，先等用户重启确认，不要自动重试。

---

## 8. 给接手模型的建议（下一步方向）

按优先级排列，都是针对第 4 节根因的：

1. **换 WSL2**：Linux ROCm 栈没有 CK DLL 延迟加载这个 Windows 特有问题，最可能直接绕开挂死。用户如果有 Linux 机器更省事。
2. **禁用 Composable Kernel**：查 MIOpen 环境变量（如 `MIOPEN_DISABLE_COCKB` / `MIOPEN_FIND_MODE=NORMAL` / `MIOPEN_DEBUG_CONV_...`）强制走非 CK 的 kernel 路径，避开 `MIOpenCKGroupedConv_gfx1201.dll`。
3. **限制 workspace**：设 `MIOPEN_WORKSPACE_LIMIT`（或对应环境变量）为远小于显存的值，避免首轮 kernel 选路吃满 13 GB；同时用 `MIOPEN_FIND_ENFORCE=3` 固化一次找到的 kernel，避免反复搜索。
4. **补齐 heuristic 文件**：查 `gfx120140.HIP.fdb.txt` / `lgbm_model_meta.json` / `lgbm_pcfg.bin` 是否应从 ROCm 安装包别的目录拷贝或重新生成，消除 fallback 导致的重复搜索。
5. **更小的计算量**：tile 降到 256、`num_block` 减少、或用更轻的 RRDBNet 变体（如 Real-ESRGAN compact），降低单次 conv 的显存峰值。
6. **先只跑 1 帧**，确认不 OOM 再谈批量；用 `nvidia-smi`  equivalents（`rocm-smi`）监控显存。
7. 若目标是「产品可用」，优先走第 6 节已落地的 CPU 锐化方案，ROI 远高于继续调 ROCm。

---

## 9. 关键文件清单

| 路径 | 说明 |
|---|---|
| `tests/realesrgan_cmp.py` | ROCm 首跑脚本（RRDBNet 定义 + 8 帧对比） |
| `tests/realesrgan_cmp/run.log` | 首跑成功日志（7425 / 20225 ms/帧） |
| `tests/realesrgan_cmp/visual.png` | 首跑对比图 |
| `tests/realesrgan_fp16_bench.py` | fp16/tile 扫描（含 CK DLL 预加载代码） |
| `tests/realesrgan_cmp/summary.txt`、`cfg_*.log` | OOM 与死机日志 |
| `tests/realesrgan_cmp/miopen_trace.log` | MIOpen 跟踪：卡在加载 CK DLL |
| `tests/realesrgan_cmp/ck_preload*.log` | 预加载实验：conv 能跑但首 conv 很慢 |
| `tests/realesrgan_cmp/pip_install*.log` | venv 安装日志（长路径失败 → 短路径成功） |
| `models_work/realesrgan/*.pth` | x2 / x4 权重 |
| `models_work/realesrgan_onnx/*.onnx` | SceneWorks x2 ONNX（vsncnn 不兼容） |
| `tests/realesrgan_onnx_cmp/` | ONNX Runtime DirectML 对比 |
| `tests/x1_cmp.py`、`tests/x2_models/` | 1x / 其他 2x 模型探索 |
| `bundled/scripts/_deps/sharpen_rgba.py` | 最终产品采用的 CPU 锐化核心 |
| `.workbuddy/memory/2026-11-25.md` | 当日完整工作日志（含更多细节） |
