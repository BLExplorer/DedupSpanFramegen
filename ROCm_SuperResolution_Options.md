# ROCm 超分模型候选清单（2026-11-25）

> 背景：RealESRGAN 路线在用户素材上走不通——GAN 判别器把高频伪纹理固化进了权重，
> 推理参数（tile/fp16/solver）改不了；输出端边缘 mask 混合只是取舍（v1 基底是 SPAN 看不到 GAN，
> v2 以 GAN 为基底仍要在"皮肤自然"和"GAN 锐度"之间二选一）。本清单换思路：
> **找本身就"锐而不 hallucinate"的非 GAN 模型**，从源头避开幻觉纹理。
>
> 实验机：AMD RX 9070 XT（gfx1201 / RDNA4），ROCm 10.2 + torch 2.15.0，核显输出显示。
> 已验证的四道闸门 + 看门狗可稳定跑卷积（快配置 tile512 fp16 + Winograd/GEMM，RealESRGAN 0.47 s/帧）。

---

## 一、核心判断：为什么值得换模型

用户痛点拆解：
- SPAN（ncnn / ROCm）：皮肤纹理自然，但偏糊，锐度只有 20 左右。
- RealESRGAN：皮肤/手臂轮廓的线条更好（锐度 155），但大面积平坦皮肤被注入奇怪纹理。
- 结论：**需要的不是"更锐"，而是"锐度来自真实边缘、平坦区保持干净"**——这正好是
  非 GAN（PSNR / MSSIM 导向）模型的训练目标，不需要任何后处理混合。

---

## 二、候选清单（按契合度排序）

### 第 1 档：最契合——PLKSR / RealPLKSR（CNN，MIT）

| 项 | 内容 |
|---|---|
| 代表作 | RealPLKSR **MSSIM pretrain** 2x / 4x（"sharpen what's in the picture rather than inventing detail"） |
| 许可证 | **MIT**（架构与权重均 MIT，与产品纯开源目标完全一致） |
| 为什么契合 | 训练时**没有 GAN fine-tuning**，目标是 MSSIM/保真，天然不发明纹理；同时用 large kernel 做锐化，比 SPAN 锐但不产生幻觉 |
| ROCm 可行性 | 纯 Conv + 大核 depthwise，PyTorch 算子简单，可直接复用已验证的 MIOpen 快配置 |
| 速度预估 | 网络比 SPAN 还轻（Tiny 版 <1M 参数），预计 **比 SPAN 2.43 s/帧更快**，tile512 下有望 <1 s/帧 |
| 本地资产 | 已有 `models_work/x1/1xDeH264_realplksr_fp16.onnx`（15MB，1x 版本）；需新下 2x 权重 |
| 权重来源 | HuggingFace `darktable-org/upscale-realplksr-onnx`（ONNX，固定 tile，16px context）或 `gumka/realplksr-onnx`；原始 pth 在 `dslisleedh/PLKSR` issue #4（neosr-project 发布） |
| 接入成本 | **最低**：ONNX 可直接转 torch（已有 `span_torch.py` 转换器可复用），或直接用 ONNX Runtime（但本机 ORT 无 ROCm EP，仍需 torch 路线） |
| 风险 | 大核 depthwise conv 在 MIOpen 上是否快需实测；固定 tile 输入需按 512 切图 |

**建议：这是最该先试的一个。** 它直击"锐而不幻觉"的需求，许可证最干净，速度预期最好。

### 第 2 档：画质上限最高——Transformer 类（HAT / DAT / SwinIR）

| 项 | 内容 |
|---|---|
| 代表作 | HAT（Hybrid Attention Transformer）、DAT（Dual Aggregation）、SwinIR |
| 许可证 | 多为 Apache 2.0 / MIT（spandrel 主包只收宽松许可证架构；带 `+` 的在 extra 包里需自查） |
| 为什么契合 | PSNR 导向、无 GAN，纹理保真度是目前 SOTA；BSD100 x2 HAT 32.63dB 居首。多个实测指出 GAN 的"塑料感"正是注意力机制能改善的 |
| ROCm 可行性 | 需 PyTorch + spandrel 加载；窗口注意力会生成大注意力矩阵，显存比 CNN 高，但 9070XT 16GB + 四道闸门兜得住 |
| 速度预估 | **慢**。Transformer 在 ROCm 上无 tensor core 加速红利，注意力 O(n²)，估计 3–10 s/帧，逐帧视频不划算 |
| 接入成本 | 中：需安装 spandrel（`pip install spandrel`），下载权重，验证 attention 算子在 ROCm 上的兼容性 |
| 风险 | 部分架构含自定义算子（窗口移位、相对位置偏置），MIOpen 未必全支持；显存/速度为代价 |

**建议：只做"画质上限"参考试片，不进视频管线。**

### 第 3 档：视频专用——RealBasicVSR / BasicVSR++（时序超分）

| 项 | 内容 |
|---|---|
| 代表作 | RealBasicVSR（CVPR 2022，NTU），x4；BasicVSR++ |
| 许可证 | **Apache 2.0**（RealBasicVSR 仓库） |
| 为什么契合 | 专为真实压缩视频设计，**双向时序传播**天然保持帧间一致性，不会出现逐帧超分的闪烁/纹理跳变；且明确针对压缩伪影 |
| ROCm 可行性 | PyTorch 实现，依赖 MMEditing 框架（老版本绑定 CUDA 10.1，需改造）；纯 conv + 光流 warp 算子，理论上可跑 |
| 速度预估 | **最慢**：需缓存前后多帧特征，显存随序列长度增长；RealBasicVSR 原版就偏慢 |
| 接入成本 | **高**：现有管线是逐帧无状态流（stdin/stdout 裸帧），时序模型要改成"滑动窗口多帧输入"，等于重构管线 |
| 风险 | MMEditing 依赖链老旧；与"0 落地"契约冲突（需要帧缓冲） |

**建议：方向正确但改造量大，作为中长期备选，不优先。**

---

## 三、已排除 / 不推荐的路线（避免重复踩坑）

| 模型/路线 | 排除原因 |
|---|---|
| RealESRGAN（x2plus / x4plus） | GAN 幻觉纹理是用户明确不接受的；已验证参数与混合都治标不治本 |
| NetInterp 权重插值 | 官方只有 4x 版本，本地 x2 无对应插值权重；4x 本身更过锐 |
| StarSample 1x | CC-BY-NC-SA，与 MIT/商用目标冲突 |
| 1xDeH264 | 算子不兼容（且许可证不明确） |
| ClearReality4x | 4x→2x 输出全黑（实测） |
| ONNX Runtime ROCm EP | Windows 无 wheel（实测 `pip index onnxruntime-rocm` 无分发），本机 ORT 只有 DML/CPU |
| 原生 C++ MIOpen 版 SPAN | CPU 微基准实测 Python 调度只占 3.5%，写原生引擎省不到 5%，不值 |

---

## 四、具体行动建议

1. **先试 RealPLKSR 2x（MSSIM 版）**：下载 `upscale-realplksr-onnx` 的 `model_x2.onnx`，
   用 `span_torch.py` 的通用 ONNX→torch 转换器（Conv/Sigmoid/Add/Clip/Concat/DepthToSpace 已覆盖，
   需确认大核 depthwise 的 group 参数）在 ROCm 上跑 21:00 配对帧，出对比图。
   - 预期：锐度介于 SPAN(20) 和 GAN(155) 之间，但平坦区无幻觉——正好是用户要的。
2. 若 RealPLKSR 效果/速度达标 → 接进产品作为第 3 种 SPAN 替代引擎（MIT 协议无冲突）。
3. 若不够锐 → 再试 HAT/SwinIR 出单帧画质上限参考片（不做视频）。
4. 若逐帧闪烁成为问题 → 评估 RealBasicVSR 的管线改造成本。

---

## 五、关键链接

- PLKSR 官方（MIT）：https://github.com/dslisleedh/PLKSR
- RealPLKSR ONNX（darktable，MIT）：https://huggingface.co/darktable-org/upscale-realplksr-onnx
- RealPLKSR ONNX 备用（gumka，MIT）：https://huggingface.co/gumka/realplksr-onnx
- Spandrel（MIT，自动识别架构加载权重）：https://github.com/chaiNNer-org/spandrel
- RealBasicVSR（Apache 2.0）：https://github.com/ckkelvinchan/RealBasicVSR
- SwinIR：https://github.com/JingyunLiang/SwinIR
- HAT：https://github.com/HazyResearch/HAT

---

## 六、补充实测：RealPLKSR ONNX 走 ncnn/Vulkan 管道（2026-11-25）

来源：`gumka/realplksr-onnx` 的 `model_x2.onnx`（MIT，静态 `1×3×512×512 → 1×3×1024×1024`，
29.6 MB，与当前 ROCm pth 同为 MSSIM pretrain 非 GAN 权重）。代理下载后：
- `onnxsim` 化简 776 → 541 节点；`pnnx-20261020` fp16 转出 ncnn 345 层 / 14.08 MB。
- 最后一层残差分支含 ONNX `Tile`，pnnx 生成自定义层 `torch.tile`，现成 ncnn wheel
  未注册该层，直接 `extract()` 返回 -1；尝试改写成内置卷积/Reshape 也会让后续
  `BinaryOp` 分配失败。测速时去掉这 5 层（全是逐元素/重排，无卷积），Vulkan
  只跑主干 blob 424，残差与 CRD PixelShuffle 在 numpy 中补齐（结果形状等价）。

**RX 9070 XT、ncnn Vulkan、fp16、同机同尺寸实测：**

| 模型 | 512×512 tile GPU 时间 | 含后处理 |
|---|---|---|
| RealPLKSR x2（主干 340 层） | **334.4 ms**（中位 332.8） | 351.0 ms |
| 2xLiveActionV1 SPAN fp16 | **19.1 ms** | — |

RealPLKSR 比 SPAN 慢约 **17.5 倍**。按官方 512 tile + 每边 16px context
（有效 core 480px），1920×1080 需 4×3=12 个 tile，粗估 **≈4.0 s/帧**，
既慢于产品当前 ncnn SPAN 管线（≈0.198 s/帧），也明显慢于 ROCm RealPLKSR
（≈0.79 s/帧，且那台机器无 9070 XT 的 Vulkan 优势）。

**结论：ONNX 版本存在且能转 ncnn，但不值得接进现有 Vulkan 管道；继续用
ROCm RealPLKSR 作为可选引擎，默认 ncnn SPAN 不变。** 相关脚本在
`tests/vulkan_bench/`，转换产物在 `models_work/realplksr_onnx/`。

---

## 七、ROCm RealPLKSR tile shape 优化（2026-11-25）

冷启动瓶颈定位：1080p + tile512 + pad16 时，边缘 tile 的上下文尺寸不一致，
一共出现 **9 种 shape**（72/528/544 × 400/528/544）；`MIOPEN_FIND_MODE=NORMAL`
会按 shape 各搜一次 kernel。三档 A/B 均使用同一帧（37762/37763）、全新
`MIOPEN_CUSTOM_CACHE_DIR`、四道安全闸门，输出只存文件不预览。

| 模式 | shape 数 | 首帧（冷缓存） | 稳态 ms/帧 | peak GiB | 输出 PSNR vs 原版 |
|---|---:|---:|---:|---:|---:|
| 原版（按上下文裁剪） | 9 | **91.2 s** | **795.8** | 0.30 | — |
| 全固定 pad 到 544×544 | 1 | **11.4 s** | 1177.9 | 0.32 | 51.3 dB |
| **32px shape 分桶（默认）** | **4** | **13.1 s** | **820.2** | 0.30 | **55.04 dB** |

- 全固定 pad 冷启动最快，但边缘小 tile 也被按 544×544 计算，稳态慢约 48%，不划算。
- **32px 分桶是最佳折中**：把 9 种 shape 压到 4 种（96/544 × 416/544），
  首帧 91.2→13.1 秒，稳态基本不变（796→820 ms/帧），输出与原版几乎一致。
- 产品 worker 已改为默认 `PLKSR_PAD_BUCKET=32`；`PLKSR_FIXED_PAD=1` 保留为长片可选
  （首帧最快但稳态更慢），`PLKSR_PAD_BUCKET=0` 可退回原版。
- 端到端验证：合成 1920×1080 灰帧走 `realplksr_rgba.py`，输出 3840×2160 RGBA
  33,177,600 字节，rc=0；两次复跑差异仅 1 级量化噪声（PSNR 65.8 dB）。

## 八、channels_last 内存布局 A/B（2026-11-25）

第三方建议称 fp16 模型加 `channels_last`（NHWC）可能提速卷积。按四道闸门做 A/B：
同帧 37762/37763、tile512 fp16、`BUCKET_PAD=32`、`MIOPEN_FIND_MODE=NORMAL`、
win+gemm、`AMD_SERIALIZE_KERNEL=0`，唯一变量是模型与输入是否转 NHWC。
只输出文件不预览。脚本为 `tests/rocm_guard/realplksr_probe.py`（新增 `CHANNELS_LAST` 开关）。

| 组 | 首帧（s） | 稳态 ms/帧 | peak GiB | PSNR vs SPAN | 锐度(PLKSR) |
|---|---:|---:|---:|---:|---:|
| 基准 CL=0 | 30.68 | **841.5** | 0.30 | 39.83 | 27.6 |
| channels_last CL=1 | 4.85 | **849.9** | 0.30 | 39.82 | 27.6 |

- **稳态无收益**：849.9 vs 841.5 ms/帧，慢约 1%，落在帧间噪声范围内；画质一致
  （PSNR 39.83/39.82，锐度均 27.6），显存相同。结论：**不设为默认**，产品 worker 不改。
- 首帧 30.68→4.85 s 的差异来自第二组命中了第一组预热的 MIOpen kernel 缓存，
  **不是 channels_last 的功劳**。两组都冷缓存时首帧应接近。
- 印证第三方建议里的保留意见：大核深度卷积在 MIOpen 上走 NHWC 不一定更快，甚至略慢。

## 九、另两条第三方建议的核查（2026-11-25）

- **MIOpen 更彻底调优（`MIOPEN_FIND_ENFORCE`）**：本机 `MIOpen.dll` 确实含该变量
  （提示串 `MIOPEN_FIND_MODE is set to NORMAL due to MIOPEN_FIND_ENFORCE`），
  但当前已是 `MIOPEN_FIND_MODE=NORMAL`（快配置首遍搜索 41.6s、缓存命中 14.4s），
  ENFORCE 只会强制回到 NORMAL，无更激进档位，收益为零、首帧白付成本 → 不试。
- **tile 重叠量**：当前 `PAD=16` + 边缘 `max/min` 裁剪已是最小够用；
  32px 分桶把 shape 压到 4 种已消除重复搜索。再压 padding 只省约 3% 且引入接缝风险 → 不试。

## 十、RelayVSR 接入可行性评估（2026-11-26，仅调研未实测）

用户问「能否接入 RelayVSR」。结论：**当前不可接入，且不是调参问题，是四个硬门槛同时不满足**。未下载权重、未跑任何卷积（本机 ROCm 环境也不具备运行条件）。

### RelayVSR 是什么（与本项目现有模型本质不同）

- 官方项目 `kopperx/RelayVSR`（中科大，arXiv 2609.37850，2026-11），**4× 生成式视频超分**，不是单帧 2× 非 GAN 模型。
- 架构：**Wan 大模型只在稀疏关键帧生成参考 latent + FlashVSR 改造的轻量 Dual-Memory Video Transformer 逐帧重建**，用强化学习（VARO）联合优化。带 bounded lookahead 的 dual-endpoint conditioning，15 帧 keyframe interval。
- 官方实测：**单卡 NVIDIA A100 80GB、1080p、4× → 29.29 FPS、13.82 GiB 峰值显存、首帧 0.327s**。对比 FlashVSR-Tiny 7.8 FPS / 24.4 GiB。
- 有第三方 **2× 变体** `lightx2v/RelayVSR_X2`（5.06B 参数、11.2GB safetensors、Apache-2.0），H100 80GB 上 243 帧 5.35s（45 FPS），但同样是 CUDA/H100 环境。

### 四个硬门槛

| 门槛 | RelayVSR 要求 | 本项目现状 | 判定 |
|---|---|---|---|
| **平台 / 后端** | 官方明确 `Linux, Python 3.11–3.13, NVIDIA GPU`，安装 `--extra cu128`（CUDA 12.8） | Windows + ROCm 10.2 / torch 2.15+rocm10.2；无 CUDA 设备 | ❌ 官方不支持 Windows/ROCm |
| **显存** | 13.82 GiB（A100 1080p 4×）；x2 变体权重就 11.2GB | G3 硬上限 `set_per_process_memory_fraction(0.40)` ≈ 6.4 GiB；桌面常驻 3.9–5.6 GiB | ❌ 超闸门约 2 倍，强行跑必走 WDDM 溢出/看门狗 kill |
| **算子依赖** | 依赖 Wan / FlashVSR / Diffusers，Video Transformer + 稀疏注意力，社区实现普遍吃 FlashAttention/Triton 类 CUDA 算子 | Windows+ROCm 无 Triton（见第五节 `torch.compile` 结论） | ❌ 即便有 ROCm 版 torch 也大概率缺关键 kernel |
| **管线契约** | 时序模型：需要多帧上下文 + 关键帧 latent + 有界前看，按**序列**处理，输出不带音频 | 本项目 `SOURCE→dedup→SPAN/ROCM→SHARPEN→FG→ENC`，worker 是**逐帧 stdin/stdout RGBA 裸帧**，无跨帧状态 | ❌ 契约根本不匹配 |

### 附带问题

- **倍率**：官方是 4×（1080→4320），本项目统一目标 2×（1080→2160）。要用 2× 只能用第三方重训的 x2 变体，多一层非官方依赖。
- **许可证**：官方代码 Apache-2.0（Wan 上游版权保留），ModelScope/HF 模型卡标 Apache-2.0；但 Tensor.Art 转载页写「不可商用」——那是转载站的二次声明，不是原始许可证。真要商用应以 HF `kopper/RelayVSR` 原始 LICENSE 为准，仍需核对 Wan 权重的许可边界。
- **时序耦合**：本项目有去重（跳帧）与插帧（FG 合成新帧），RelayVSR 的时序记忆会被这两种操作打断；即便能跑，`before`/`after` 模式下插值帧与关键帧间隔的对应关系也要重 design。

### 什么条件下才值得重估

1. 官方或社区出 **Windows + ROCm 可用版本**，或转成 **ONNX/DirectML / ncnn-Vulkan** 且算子能被 vsncnn 覆盖（RealPLKSR 的 `Tile`/`Shape` 都过不了，Transformer 更没戏）。
2. 显存需求降到 6 GiB 以内（如 int8/小模型 + 分块时序），否则过不了 G3 闸门。
3. 愿意把「逐帧裸帧 worker」改造成「按窗口缓冲的时序 worker」，并接受与去重/插帧的深度重构。

三条同时满足前，**维持现状**：ncnn/SPAN（默认，快）或 ROCm/RealPLKSR（非 GAN、0.79s/帧）已经是本机条件下的实际可选上限。
