# DedupSpanFramegen 更新日志

> 记录所有面向用户的功能变更与重要修复。
> 格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)。
> 版本号以实际发布包命名为准：`v1.0 → v1.1 → v1.2(.1/.2/.3) → v2 → v3 → v4 → v5 → v6 → v7 → v8 → v9 → v10 → v11`。
> 当前发布包：`publish_new/DedupSpanFramegen_v11.zip`。

---

## [v11] — 2026-12-22（当前版本）

### 修复
- **管道失败报错掩盖真正崩溃阶段**：旧版 `主管道失败` 只用全局 `Tail()` 的最后 12 行，而末级 `enc` 因为音轨 `-c:a copy` 独立跑完、日志量最大，会把上游（如 ncnn SPAN）启动即崩溃的报错整个挤出窗口，且报错里没有各段退出码。
  - 改为按阶段单独保留 stderr 尾部（每阶段 24 行），失败时输出 `各段退出码 [span=…, …]` 与每个非零退出码阶段自己的 stderr 尾部；无 stderr 时明确提示「启动即崩溃 / DLL 缺失」。
- **队列连续任务零间隔启动导致 GPU/Vulkan 上下文冲突**：昨晚 `familystrokes` 任务在前一个任务结束的同一秒启动，ncnn 超分进程一启动就崩溃、视频 0 帧，但音轨照常 copy 完整（成片仅 31MB、42 分钟纯音频，82 秒即失败）。
  - 相邻队列任务之间加 4 秒冷却，让上一个任务的 Vulkan 上下文与文件句柄释放干净。
  - 对「首段（视频生产端）退出码非 0 且整链 60 秒内结束」的启动即断流失败，冷却后自动重试一次；判重/探源等其它失败不重试，避免掩盖真实问题。
  - 重试仅限批量队列；单任务运行页保留原行为，便于用户直接看到完整报错自行决定。

### 说明
- 未改动超分引擎、模型、判重策略、任何用户设置与注册表；应用文件与 v10 保持同批 XBF=0 布局，仅替换新编译的 6 个应用文件，engine 与依赖 DLL 保持一致。

---

## [v10] — 2026-11-29

### 新增
- **超分改为可选项**：「超分引擎」下拉新增第 4 项「关闭超分（源分辨率直通，跳过推理）」。运行页与队列项各自独立保存；关闭时跳过模型/权重检查与 SPAN 进程，成片按源分辨率输出，插帧与锐化照常可用，通常可省掉全链约 95% 的推理时间。
  - 模型与输出倍率的下拉会禁用但**保留原值**，切回任一超分引擎即恢复，不会把用户选择改成 1x。
  - 自动判定的建议码率/分辨率按 1x 计算；关闭超分时依赖自检也不再要求超分模型与 ncnn 模块。
  - 管线链：`SOURCE → [SHARPEN] → ENC`（off）、`SOURCE → SHARPEN → FLOW → FG → ENC`（after）、`SOURCE → FLOW → FG → SHARPEN → ENC`（before）。
  - 小样本验证（320x180，48 帧）：off 输出 48 帧 @24fps；after/before 输出 95 帧 @48fps；全部 PASS，退出码全 0。

---

## [v9] — 2026-11-28

### 修复
- **成片 48fps 的真正根因：帧率变量在时隙率被重新校正后没有更新**。`RunAsync` 开头按初始 `SlotFps=24` 算出 `outFps=48` 并固定下来；判重预扫后的「原生帧对齐」虽然已把 `_cfg.SlotFps` 改成 `29.969405`（`keep_29.969405.txt` 与队列快照均可证），但编码器仍拿到 `-r 48`，110257 帧按 1/48 秒打时间戳 → 视频 2297s / 音轨 1839s。
  - `outFps` 改为动态函数 `OutFps()`，编码 `-r`、`--out-fps`、GOP、日志与验收全部统一读取当前 `_cfg.EffectiveOutFps`。
  - 更正 v8 的说明：v8 让 `GuessSlotFps` 初判就得到 29.97，恰好绕开了这一片的问题路径，但**没有修掉**「后改时隙率、帧率变量不跟随」的通用缺陷。v9 才补上，v8 包不再推荐。
- 已出坏片的补救分两步（v9 之后新增）：先按 `800/999` 缩放容器时间戳，再用 `-bsf:v av1_metadata=tick_rate=60000/1001:num_ticks_per_picture=1` 改写 AV1 序列头内部的 `time_scale`（原码流写死 48，部分播放器/硬解据此出帧，表现为比音频快 1.249×「快进」）；两次都只改元数据/码流头，不重编码。最终文件：`young_and_glamorous_3_scene_5_1080_4K60_tsfix_v2.mkv`。v9 修复 `outFps` 后新出的片不会带此问题。

---

## [v8] — 2026-11-28

### 修复
- **29.97fps 源初判被 pulldown 组合抢先判成 24 时隙**（v9 更正：这是初判缺陷，但不是本次 48fps 成片的完整根因，见 v9）：`GuessSlotFps` 在判重预扫前调用时，原生 29.97 与 pulldown 组合 `23.976→29.97` 得分相同，后者排在前先被选中，初判落到 24 时隙；判重后虽然已算出 29.97，但置信度被旧公式（分母 3）压到下限 0.3，未达到 0.60 的二次校正门槛，错误一直保留到出片。110257 帧全部正确，只是按 1/48 秒打时间戳，视频被拉长到 2297 秒而音轨只有 1839.5 秒，播放器在音轨结束后停住。
  - 同分情况下优先按原生帧率解释（仅在无判重证据时生效）；置信度分母 3 → 20。
  - 验证：该片初判与判重后均得到 29.97；真实 24p-in-29.97 仍判 24，不会误伤 pulldown。
- **验收盲点**：同步验收原来用 `帧数 ÷ 配置帧率` 算视频时长，成片真实帧率写错时仍报 PASS。现在一次 ffprobe 同时读成片真实 `avg_frame_rate`、帧数、视频流时长，新增帧率 PASS/FAIL 检查；同步时长优先用视频流真实时长，不再用配置值推算。
- **源码遗留编译错误**：撤回 v7 并行管线改动时，`OnErr` 内的 `runCts.Cancel()` 被保留但 `runCts` 声明顺序错位，导致源码无法编译（v7 发布包来自撤回前的源码，不受影响）。已恢复 v6 行为：FG 致命错误仍终止整链。

### 说明
- 成片已单独无损修复：`E:\115renew\young_and_glamorous_3_scene_5_1080_4K60_tsfix.mkv`。用 `setts` + `-r 5994/100` 流复制把时间戳 48→59.94，视频码流 MD5 与原片完全一致（`9f25ab3b…`），110257 帧单调递增，59.94fps，视频末帧 1839.439s / 音频 1839.509s。原 `_4K48.mkv` 保留未动。
- 未改 `rsr.exe`、引擎依赖、`THIRD_PARTY_NOTICES.txt` 与任何用户设置。

---

## [v7] — 2026-11-27

### 修复
- **ROCm-fast 缩放分支边缘偏差**：目标尺寸与模型原生尺寸不一致时（如 2× 原生 4K 再缩到 1080p），`rsr.exe` 的 CPU Lanczos4 在图像最外 4 像素内对越界抽头做「截断后重新归一化」，而 `cv2.INTER_LANCZOS4` 是「复制边缘抽头」（`BORDER_REPLICATE`），两者权重和不一致，放大场景边缘最大偏差 **6/255**。改为复制边缘抽头后与 cv2 对齐到 **max|Δ| = 1**（仅剩浮点 vs 定点舍入），三种比例实测一致：360p→720p、720p→540p、4K→1080p。
  - 画面内部（距边 ≥4 px）改动前后输出完全相同，只有最外 4 列/行受影响。

### 优化
- **缩放分支提速 30%**：抽头范围改为固定 8 个（`c0-3 … c0+4`，越界夹取），旧写法上下界随像素位置变化导致 clang 无法展开/向量化。实测 4K→1080p 缩放 **448 → 309 ms**（整帧 942 → 803 ms），360p→720p 缩放 **96 → 36 ms**（整帧 150 → 90 ms）；推理耗时不变（约 494 ms）。
  - 同一台机器、同一输入的两次构建对比，各跑 2 次取值。
- `third_party/rsr/src/main.hip` 与开发仓库重新对齐（除本改动外两份 `src/` 逐字节相同）。

### 说明
- 便携包 `engine/bin/rsr.exe` 更新为 v7 构建（872448 B），`--worker` / `--pipe` / 文件模式三种入口回归通过；缩放输出与开发仓库构建**逐字节相同**。
- `engine/bin/rsr.exe.pre-worker` 保留 v4 时期（无 `--worker`）的回滚点，未改动。

---

## [v6] — 2026-11-26

### 修复
- **ROCm-fast 找不到 rocblas**：v5 只带了 `rsr.exe`，运行时依赖系统 PATH 里的 HIP SDK `rocblas.dll`，在普通便携环境中启动即报 `0xC0000135`（缺 DLL），整条管线在 span 阶段失败。v6 将最小可用依赖随包放入 `engine/bin/`：`rocblas.dll`、`libhipblaslt.dll`、`libtensilelite-host.dll`、`origami.dll` 及 `rocblas/library/`（约 38 MB，gfx1201 内核），**无需安装 HIP SDK 或 Python**；系统只需 AMD 驱动提供 `amdhip64_7.dll`。
  - 启动前预检这些文件，缺失时在日志里明确列出并自动回退 ncnn，不再静默失败。
  - 发布包内 `rsr.exe --worker` 实测单帧输出与 v5 参考帧逐字节一致（max_diff 0），约 1.2 s/帧（含冷启动）。
- 更新运行页/帮助页说明与 `THIRD_PARTY_NOTICES.txt`，补充 AMD rocBLAS / hipBLASLt / TensileLite / origami 的 MIT 声明。

---

## [v5] — 2026-11-26

### 优化
- **ROCm-fast 去掉 Python 桥接**：把 worker 能力直接编译进 `rsr.exe`（新增 `--worker` 模式），自行按 `KEEPLIST` / `stdin` 取帧、推理、缩放到目标分辨率并输出，管线 span 节点从 `python + rsr_rgba.py + rsr.exe` 三段精简为 `rsr.exe --worker` 单进程。便携包删除 `scripts/rsr_rgba.py`，ROCm-fast 路径不再启动任何 Python 进程。
  - 取帧、alpha 逐比特直通、进度格式（`span: n/total`）与画质均与原桥接一致：两种取帧模式输出与旧桥接**逐字节相同**（max_diff 0）。
  - 稳态开销从桥接的 ~5.5 ms/帧降为 0（stdin 模式实测 513 ms/帧，直接 rsr 504 ms/帧）；全片 5 万帧省去一次 Python 启动与每帧中转。
  - 缩放分支（目标尺寸 ≠ 模型原生 2x）内置 CPU Lanczos4，对齐原 `cv2.INTER_LANCZOS4` 行为，alpha 置 255。
  - C++/HIP 源码同步更新于 `third_party/rsr/`（`main.hip` 新增 `--worker`、`--size` 环境变量入口与 Lanczos 缩放）。

---

## [v4] — 2026-11-26

### 新增
- **ROCm-fast 超分引擎（C++/HIP）**：超分引擎新增第三档 `ROCm-fast / RealPLKSR 2x`，采用纯 C++/HIP 手写实现 `rsr.exe`（MIT），权重与 PyTorch 版相同（`2xRealPLKSR`）。便携包自带 exe（0.8MB）+ 权重（29.5MB），**无需外部 ROCm Python/torch/spandrel 环境**；运行时 DLL 复用系统已安装的 AMD 驱动/ROCm 运行时，不随包分发。
  - 实测 **0.5 秒/帧**，比 PyTorch 版（2.55 s/帧）快约 5 倍；同帧画质与 PyTorch 版逐像素一致（PSNR 52.3 dB，桥接输出逐字节相同）。
  - 通过 `scripts/rsr_rgba.py` 桥接 worker 对接现有 stdin/stdout RGBA8 契约，`after`/`before`/`off` 三种插帧位置与锐化链均兼容。
  - 运行页与批量队列均可选择，切引擎自动选中 RealPLKSR 并锁定原生 2x；缺文件（exe/桥接/权重）时自动回退 ncnn。

---

## [v3] — 2026-11-25

### 新增
- **可选锐化**：新增「锐化模式」（关闭 / `edge` 边缘选择性 / `strong`，默认 `edge`）与「锐化强度」（默认 `0.45`），随 `settings.json` 与 `queue.json` 独立持久化。采用 Canny 边缘掩膜的局部 USM，只强化大轮廓、不把皮肤与织物纹理锐成噪点；管线中统一位于 SPAN 之后、光流/插帧之前。
- **可选 ROCm 超分引擎**：新增「超分引擎」开关（`ncnn` / `rocm`，默认 `ncnn`）。ROCm 路径采用 **RealPLKSR 2x**（MIT、非 GAN、锐度来自真实边缘、无幻觉纹理），以独立 Python worker 通过 stdin/stdout 裸帧接入——无中间视频落盘、不占 CPU；依赖缺失时自动回退 ncnn。
- **引擎与模型联动**：切换超分引擎时模型下拉自动刷新——切到 ROCm 自动选中 RealPLKSR 并锁定原生 2x，切回 ncnn 恢复上次所选模型，其他参数（插帧、锐化、码率等）保持不变。运行页与批量队列均已联动。
- **可选 10-bit 输出**：新增「10-bit 输出」开关（默认关，保持 8-bit 行为）。开启后 `av1_amf` / `hevc_amf` 用 `p010le` + `bitdepth 10`，`libx264` 用 `yuv420p10le`，减少超分后平滑渐变的色带。实测 9070 XT 的 `av1_amf` 10-bit 编码可用。运行页与队列页各任务独立持久化，自动判定不覆盖该选择。

### 优化
- **RealPLKSR tile shape 分桶**：边缘 tile 由 9 种尺寸压缩为 4 种（32px 分桶），显著提升 MIOpen kernel 缓存命中率。冷启动首帧 **91.2s → 13.1s**，稳态基本不变（约 820ms/帧），画质与原版一致（PSNR 55.04dB）。长视频可选 `PLKSR_FIXED_PAD=1` 全固定尺寸，`PLKSR_PAD_BUCKET=0` 可退回原版。
- **ROCm 卷积路径提速（验证性）**：通过关闭串行化、开启 Winograd/GEMM、使用 `MIOPEN_FIND_MODE=NORMAL`，Real-ESRGAN 从 6.72s/帧降至 0.47s/帧（14×），峰值显存从 13.3GiB 降至 0.55GiB；相关快配置随后用于 RealPLKSR。

### 修复
- **WinUI 启动崩溃**：修复发布目录混入旧版 XBF 资源导致的 `XamlParseException`（`Cannot create instance of type 'RunPage'`）无法启动问题。改为干净重建，并移除多余的独立 XBF（XBF 实际由 `.pri` 承载）。
- **锐化插入后的阶段索引**：插帧阶段索引随锐化插入动态 +1，`after` / `before` / `off` 三种管线的帧数验收全部通过。

---

## [v2] — 2026-11-25

### 新增
- **插帧可选 + 可前置**：新增「插帧模式」（`after` / `before` / `off`，默认 `after`）。`before` 模式把 FSR 插帧放到 SPAN 之前，让插值帧也经过真实超分，解决「FG 合成帧发糊」的问题；输出帧率、验收帧数、GOP 与同步检查均按模式动态计算。
- **批量队列**：多任务顺序执行，每项独立参数与日志、失败自动跳过、可随时取消整队、重启后自动重置运行状态；配置持久化到 `queue.json`。
- **ONNX / vsncnn 快路径**：9 款模型全部提供 ONNX 版本并优先走 vsncnn（Vulkan），比 ncnn `.param/.bin` 路径快约 20%；2x 模型输出与原 skill 逐字节一致。

### 优化
- **ncnn 后处理**：float→uint8 转换改为原地运算 + `np.copyto`，省去 4K 中间数组，实测约 −10ms/帧（−4%），输出逐字节相同。
- **队列勾选稳定性**：修复点击其他区域会改变任务勾选状态的问题。

### 修复
- **FG 致命错误不再挂死**：光流/插帧阶段报错时立即终止整条管道并给出明确提示，不再让超分在后台跑完整片、导致界面无响应。

---

## [v1.2.3] — 2026-11-24

- 新增「光流设备」选项（`auto` / `dgpu` / `cpu`，默认 `auto`）。混合显卡上自动避开误选核显导致的 DIS kernel 崩溃，探针失败自动回退 CPU。实测 1080p 下 CPU 光流（5.5ms/帧）反而快于 OpenCL（17.9ms/帧）。

## [v1.2.2] — 2026-11-24

- 同步新版 FSR 帧生成引擎：启动时以 `EnumAdapterByGpuPreference(HIGH_PERFORMANCE)` 枚举 D3D12 适配器，解决 RX 6800M 等混合显卡笔记本上插帧落到核显的问题；支持 `FFX_ADAPTER` 按名称强制指定。移除已废弃的 D3D12 拦截代理。

## [v1.2.1] — 2026-11-24

- 修复 AMD 移动显卡型号识别（`6800M` / `7xxxM` / `9xxxM`），避免误判为「未识别到 AMD」而错用核显 2GB 显存与 libx264。
- 修复插帧报错后的管道阻塞（错误日志现可触发整链终止）。

## [v1.2] — 2026-11-24

- Vulkan GPU 自动选择：默认 `-1` 自动、独显优先，显式编号失效时自动尝试其他设备，fp16 失败回退 fp32，并提供 CPU 兜底。解决混合显卡机器只识别到核显的问题。

## [v1.1] — 2026-11-24

- 多超分模型：新增 9 款模型（SPAN 2x、Nomos8k weak/medium/strong 4x、ClearReality 4x ×2、AnimeVideoV3 x2/x3/x4），统一输出 4K。改用 ncnn Python 直接推理 `.param/.bin`，便携包内置 ncnn 运行时。

## [v1.0] — 2026-11-24

- **首个 WinUI 3 便携版**：免安装、自包含 .NET 8；保留原 skill 的「判重 → 超分 → 光流 → FSR 插帧 → 编码」零落地管道与帧号语义。
- **管线参数自动判定**：读取片源与显卡信息，自动填充时隙率、输出帧率、码率、编码器与音轨策略。
- **判重可信度门槛**：证据不足时（如黑场静场）保留全部原始帧，不再误删。
- **段模式音轨修复**：`LIMIT` 语义改为帧数并新增秒数换算，避免整片音轨导致同步失败。
- **许可证**：自研代码采用 MIT，随包提供 `LICENSE` 与 `THIRD_PARTY_NOTICES.txt`。

---

## 附：引擎选型说明（不影响发布包的研究结论）

以下路线经实测后未并入产品，记录原因以便追溯：

| 路线 | 结论 |
|---|---|
| ANR 帧生成 | 核心为闭源 beta `nvngx_dlssg.dll`，游戏注入式，需深度/相机参数，与逐帧视频管线不兼容 → 保留 FSR FG |
| Real-ESRGAN（ROCm / ORT-DML / ONNX） | 可跑通但明显过锐、大面积皮肤出现 GAN 幻觉纹理；ORT-DML 约 24s/帧 → 不采用 |
| GAN 输出混合（两版） | 以 SPAN 为基底则几乎无 GAN 痕迹，以 GAN 为基底则失去 SPAN 的自然感，两档均不理想 → 放弃 |
| x1 超分 / 锐化模型 | 候选模型许可证为 CC-BY-NC-SA 或来源不明，与 MIT 分发冲突 → 不并入 |
| RealPLKSR 走 Vulkan / vsncnn | ONNX 含 `Tile` / `Shape` 等算子，vsncnn 不支持；转 ncnn 后主干 334ms/512 tile，比 SPAN 慢约 17.5× → 仅保留 ROCm 路径 |
| 原生 MIOpen SPAN | Python 侧逐节点调度仅占约 3.5%，自写原生层收益有限 → 不重写 |

最终方案：**默认 ncnn（含 ONNX/vsncnn 快路径）+ 可选 ROCm RealPLKSR + CPU 边缘选择性锐化**。
