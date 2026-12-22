#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SPAN/Compact 超分 (VapourSynth + vsncnn / ONNX) -> stdout RGBA8 裸帧。

与 span_ncnn_rgba.py（ncnn Python API + .param/.bin）相比，vsncnn 在 VS 内部
直接出 RGB24，省掉 Python 侧 4K float32->uint8 转换，实测快约 40-50 ms/帧。

环境变量:
  SRC        源视频
  MODEL      模型 Id（见 ONNX_BY_MODEL 映射）
  MODELS_DIR 模型目录（含 *.onnx）
  ONNX       可选：直接指定 onnx 路径（覆盖 MODEL 映射）
  KEEPLIST   一行一个帧号（保留的源帧号，递增；可空格分隔）
  SKIP       跳过列表前 N 个（默认 0）
  LIMIT      只输出 N 帧（0=全部）
  IN_W IN_H  源分辨率
  OUT_W OUT_H 目标输出分辨率（模型原生倍率与此不符时 Lanczos 缩放）
  GPU NS     Vulkan 设备号 / num_streams
  PLUGIN_DIR 插件目录（递归找 ffms2*.dll、vsncnn*.dll）
  STAT_EVERY 进度打印间隔（默认 50）

INPUT_STDIN=1 时切到「流模式」：跳过 ffms2/KEEPLIST，改从 stdin 逐帧读
IN_W×IN_H 的 RGBA 裸帧（供「插帧放在超分前」管线用）。vsncnn 需要 VS clip，
这里用 std.BlankClip + FrameEval 把 stdin 帧喂进 VS，再走同一条 ONNX 超分链。
LIMIT 可限制帧数，输出到 stdout 不变。

失败时脚本会以非 0 退出并打印 ONNX_ERR，调用方应回退到 ncnn 路径。
"""
import ctypes
import os
import sys
import time

# 模型 Id -> ONNX 文件名。OutputScale 仅供日志/诊断，实际缩放由 OUT_W/H 决定。
ONNX_BY_MODEL = {
    "2xLiveActionV1_SPAN_fp16": "2xLiveActionV1_SPAN_490000.onnx",
    "4xNomos8k_span_otf_weak": "4xNomos8k_span_otf_weak.onnx",
    "4xNomos8k_span_otf_medium": "4xNomos8k_span_otf_medium.onnx",
    "4xNomos8k_span_otf_strong": "4xNomos8k_span_otf_strong.onnx",
    "ClearReality4x": "ClearReality4x.onnx",
    "4x_ClearRealityV1": "4x_ClearRealityV1.onnx",
    "realesr-animevideov3-x2": "realesr-animevideov3-x2.onnx",
    "realesr-animevideov3-x3": "realesr-animevideov3-x3.onnx",
    "realesr-animevideov3-x4": "realesr-animevideov3-x4.onnx",
}

SRC = os.environ["SRC"]
MODEL = os.environ.get("MODEL", "")
MODELS_DIR = os.environ.get("MODELS_DIR", "")
KEEPLIST = os.environ["KEEPLIST"]
IN_W = int(os.environ.get("IN_W", "1920"))
IN_H = int(os.environ.get("IN_H", "1080"))
OUT_W = int(os.environ.get("OUT_W", str(IN_W * 2)))
OUT_H = int(os.environ.get("OUT_H", str(IN_H * 2)))
GPU = int(os.environ.get("GPU", "0"))
NS = int(os.environ.get("NS", "1"))
SKIP = int(os.environ.get("SKIP", "0"))
LIMIT = int(os.environ.get("LIMIT", "0"))
EVERY = int(os.environ.get("STAT_EVERY", "50"))
STREAM_IN = os.environ.get("INPUT_STDIN", "0") != "0"   # 流模式：stdin 读 RGBA 帧（插帧前置）


def find_dll(root, prefix):
    if not root:
        return None
    for base, dirs, files in os.walk(root):
        if os.path.basename(base).lower() in ("win32", "x86", "__pycache__"):
            continue
        for f in files:
            if f.lower().startswith(prefix) and f.lower().endswith(".dll"):
                return os.path.join(base, f)
    return None


def err(msg):
    print("ONNX_ERR: " + msg, file=sys.stderr, flush=True)
    raise SystemExit(2)


# 核显/软件渲染设备名特征；ncnn GpuInfo.type: 1=integrated, 2=discrete。
INTEGRATED_HINTS = (
    "radeon graphics", "vega", "uhd graphics", "hd graphics", "iris",
    "swiftshader", "llvmpipe", "microsoft basic render",
)
DISCRETE_HINTS = (
    "radeon rx", "rx 6", "rx 7", "rx 9", "geforce", "quadro", "rtx ", "gtx ",
    "arc a", "arc b", "nvidia",
)


def pick_vulkan_gpu():
    """GPU<0 时枚举 Vulkan 设备并选独显（与 span_ncnn_rgba.py 同策略）。
    vsncnn 的 device_id 不接受 -1，必须给具体编号。"""
    try:
        import ncnn
        def probe(v):
            return v() if callable(v) else v
        ncnn.create_gpu_instance()
        best = (None, None)  # (rank, index)
        for idx in range(ncnn.get_gpu_count()):
            try:
                info = ncnn.get_gpu_info(idx)
                name = str(probe(info.device_name)).strip()
                typ = int(probe(info.type))
            except Exception:
                name, typ = "unknown", -1
            try:
                heap = int(ncnn.get_gpu_device(idx).get_heap_budget())
            except Exception:
                heap = 0
            low = name.lower()
            cls = 0
            if typ == 1 or any(h in low for h in INTEGRATED_HINTS):
                cls -= 1
            if typ == 2 or any(h in low for h in DISCRETE_HINTS):
                cls += 1
            rank = (cls, heap)
            print("onnx: Vulkan[%d] %s type=%d heap=%dMB rank=%s"
                  % (idx, name, typ, heap, rank), file=sys.stderr, flush=True)
            if best[0] is None or rank > best[0]:
                best = (rank, idx)
        ncnn.destroy_gpu_instance()
        if best[1] is not None:
            print("onnx: 自动选择 GPU=%d" % best[1], file=sys.stderr, flush=True)
            return best[1]
    except Exception as exc:
        print("onnx: GPU 自动探测失败: %s（回退 device_id=0）" % exc,
              file=sys.stderr, flush=True)
    return 0


def resolve_onnx():
    explicit = os.environ.get("ONNX")
    if explicit and os.path.isfile(explicit):
        return explicit
    name = ONNX_BY_MODEL.get(MODEL)
    if not name:
        err("没有模型 %s 的 ONNX 映射" % MODEL)
    p = os.path.join(MODELS_DIR, name)
    if not os.path.isfile(p):
        err("ONNX 不存在: " + p)
    return p


def main():
    import numpy as np
    import vapoursynth as vs

    onnx = resolve_onnx()

    core = vs.core
    # 流模式下 FrameEval 的回调按帧号顺序从 stdin 读，必须单线程，否则帧序错乱。
    core.num_threads = 1 if STREAM_IN else (os.cpu_count() or 8)

    plug = os.environ.get("PLUGIN_DIR")
    prefixes = (("VSNCNN_DLL", "vsncnn"),) if STREAM_IN else (
        ("FFMS2_DLL", "ffms2"), ("VSNCNN_DLL", "vsncnn"))
    for key, prefix in prefixes:
        p = os.environ.get(key) or find_dll(plug, prefix)
        if not p:
            err("缺少 %s（用 %s= 或 PLUGIN_DIR= 指定）" % (prefix, key))
        try:
            core.std.LoadPlugin(path=p)
        except Exception as e:
            if "already loaded" not in str(e):
                err("加载 %s 失败: %s" % (p, e))

    if not hasattr(core, "ncnn"):
        err("core.ncnn 不存在：vsncnn 与 VapourSynth API 版本不匹配")

    if STREAM_IN:
        if LIMIT <= 0:
            err("INPUT_STDIN 流模式必须给 LIMIT（上游插帧后的帧数），否则无法建 BlankClip")
        keep = list(range(LIMIT))
        stdin = sys.stdin.buffer
        frame_bytes = IN_W * IN_H * 4

        def feed(n=None, f=None, **kwargs):
            # 该 VapourSynth 用关键字调用：f 是单个 VideoFrame，n 是帧号。
            if n is None: n = kwargs.get("n", 0)
            raw = stdin.read(frame_bytes)
            if len(raw) < frame_bytes:
                raise RuntimeError("stdin 半帧中断：帧 %d 只读到 %d/%d 字节"
                                   % (n, len(raw), frame_bytes))
            a = np.frombuffer(raw, dtype=np.uint8).reshape(IN_H, IN_W, 4)
            dst = f.copy()
            for p in range(3):                      # RGB24 planar
                stride = dst.get_stride(p)
                addr = dst.get_write_ptr(p)
                addr = addr.value if hasattr(addr, "value") else int(addr)
                view = np.frombuffer((ctypes.c_uint8 * (stride * IN_H)).from_address(addr),
                                     dtype=np.uint8).reshape(IN_H, stride)
                view[:, :IN_W] = a[:, :, p]
            return dst

        blank = core.std.BlankClip(width=IN_W, height=IN_H, format=vs.RGB24, length=LIMIT)
        clip = core.std.ModifyFrame(blank, blank, feed)
    else:
        with open(KEEPLIST, encoding="utf-8") as f:
            keep = [int(x) for x in f.read().split()]
        keep = keep[SKIP:]
        if LIMIT:
            keep = keep[:LIMIT]
        if not keep:
            err("keep 列表为空（SKIP=%d 超出范围？）" % SKIP)
        clip = core.ffms2.Source(source=SRC, cache=False)

    # 流模式 BlankClip 已是 RGB24（无 YUV 矩阵），不能再指定 matrix_in_s/range_in_s，
    # 否则 VS 报 "RGB color family cannot have YUV matrix coefficients"。
    if STREAM_IN:
        inp = core.resize.Bicubic(clip, format=vs.RGBS)
    else:
        inp = core.resize.Bicubic(clip, format=vs.RGBS, matrix_in_s="709", range_in_s="limited")
    inp = core.std.Levels(inp, min_in=0.0, max_in=1.0, min_out=0.0, max_out=1.0)
    # vsncnn 的 device_id 不接受 -1（会 get_gpu_device failed）。GPU<0 时自动选独显。
    dev = pick_vulkan_gpu() if GPU < 0 else GPU
    # vsncnn 与 ncnn Python 的 Vulkan 枚举顺序一般一致；个别驱动若首选设备失败，
    # 依次尝试其余设备号，最后返回具体 id 供日志。
    c = None
    last_exc = None
    tried = [dev] + [i for i in range(4) if i != dev]
    for d in tried:
        try:
            c = core.ncnn.Model([inp], onnx, device_id=d, num_streams=NS, fp16=True)
            if d != dev:
                print("onnx: device_id=%d 初始化失败，回退到 %d" % (dev, d),
                      file=sys.stderr, flush=True)
            dev = d
            break
        except Exception as e:
            last_exc = e
    if c is None:
        err("vsncnn Model 初始化失败: %s" % last_exc)

    # vsncnn 输出是 RGBS（float32 planar）。必须经 resize 转成 RGB24 才能当 uint8 读。
    # 原生尺寸与目标不一致时直接 Lanczos 到目标；一致时用 Point（仅做 S->RGB24 转换）。
    ow, oh = c.width, c.height
    if (ow, oh) != (OUT_W, OUT_H):
        c = core.resize.Lanczos(c, format=vs.RGB24, width=OUT_W, height=OUT_H)
    else:
        c = core.resize.Point(c, format=vs.RGB24)

    W, H = OUT_W, OUT_H
    print("span: %dx%d -> %dx%d (native %dx%d) frames=%d gpu=%d ns=%d  model=%s"
          % (IN_W, IN_H, W, H, ow, oh, len(keep), GPU, NS, MODEL),
          file=sys.stderr, flush=True)

    out = sys.stdout.buffer
    buf = np.empty((H, W, 4), dtype=np.uint8)
    buf[:, :, 3] = 255
    t0 = time.perf_counter()
    n = 0
    for k in keep:
        f = c.get_frame(k)
        for p in range(3):
            stride = f.get_stride(p)
            addr = f.get_read_ptr(p)
            addr = addr.value if hasattr(addr, "value") else int(addr)
            view = np.frombuffer((ctypes.c_uint8 * (stride * H)).from_address(addr),
                                 dtype=np.uint8).reshape(H, stride)
            buf[:, :, p] = view[:, :W]
        out.write(memoryview(buf).cast("B"))
        n += 1
        if EVERY and n % EVERY == 0:
            el = time.perf_counter() - t0
            print("span: %d/%d  %.1f ms/frame  %.2f fps  eta %.1f min"
                  % (n, len(keep), 1000 * el / n, n / el,
                     (len(keep) - n) * el / n / 60), file=sys.stderr, flush=True)
    out.flush()
    el = time.perf_counter() - t0
    print("span: done %d frames in %.1fs (%.1f ms/frame, %.2f fps)"
          % (n, el, 1000 * el / max(n, 1), n / max(el, 1e-9)), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
