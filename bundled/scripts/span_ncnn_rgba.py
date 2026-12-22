#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任意 ncnn (.param/.bin) 超分模型 -> 按帧号取帧 -> stdout RGBA8 裸帧。

与 span_vs_rgba.py 的区别：那个走 VapourSynth 的 core.ncnn.Model()，只吃 ONNX；
本脚本直接调用 ncnn Python wheel，吃现成的 .param/.bin（Nomos8k / ClearReality /
animevideov3 等 OpenModelDB 模型都有现成 ncnn 权重，无需 torch 转换）。

输入预处理统一为 ÷255 到 0..1（各模型 param 内已含各自的归一化/反归一化），
模型输出按 OUT_W×OUT_H 做 Lanczos 缩放：这样 4x 模型也能输出 4K（8K→4K 高质量
超采样），而 2x 模型直通，不必为不同倍率复制多套管道。

环境变量:
  SRC         源视频
  MODEL       .param/.bin 的 basename（不含扩展名）
  MODELS_DIR  模型目录
  KEEPLIST    一行一个保留的源帧号（递增；可空格分隔）
  SKIP / LIMIT 跳过前 N 个 / 只输出 N 帧（0=全部）
  IN_W / IN_H 源分辨率
  OUT_W / OUT_H 目标输出分辨率（默认 2×源）
  GPU         Vulkan 设备号（-1=自动，优先独显；0=第 1 个设备）
  FP16        0 关闭 fp16（默认 1）
  CPU_FALLBACK 1=Vulkan 全部失败时回退 CPU（极慢），默认 0
  STAT_EVERY  进度间隔（默认 50）

INPUT_STDIN=1 时切到「流模式」：跳过 ffms2/KEEPLIST，改从 stdin 逐帧读
IN_W×IN_H 的 RGBA 裸帧（供「插帧放在超分前」管线用：前面 FG 已把 n 帧
插成 2n-1 帧，这里逐帧超分），LIMIT 仍可限制帧数，输出到 stdout 不变。
"""
import ctypes
import os
import sys
import time

import numpy as np
import ncnn

SRC = os.environ["SRC"]
MODEL = os.environ["MODEL"]
MODELS_DIR = os.environ.get("MODELS_DIR") or os.path.join(os.path.dirname(SRC), "models")
KEEPLIST = os.environ["KEEPLIST"]
IN_W = int(os.environ.get("IN_W", "1920"))
IN_H = int(os.environ.get("IN_H", "1080"))
OUT_W = int(os.environ.get("OUT_W", str(IN_W * 2)))
OUT_H = int(os.environ.get("OUT_H", str(IN_H * 2)))
GPU = int(os.environ.get("GPU", "-1"))
SKIP = int(os.environ.get("SKIP", "0"))
LIMIT = int(os.environ.get("LIMIT", "0"))
EVERY = int(os.environ.get("STAT_EVERY", "50"))
USE_FP16 = os.environ.get("FP16", "1") != "0"
CPU_FALLBACK = os.environ.get("CPU_FALLBACK", "0") != "0"
# 流模式：从 stdin 读原始 RGBA 帧（插帧前置管线用），不再用 ffms2 按帧号取帧。
STREAM_IN = os.environ.get("INPUT_STDIN", "0") != "0"

ZERO3 = [0.0, 0.0, 0.0]
INV255 = [1.0 / 255.0] * 3

# 核显/软件渲染设备名特征；ncnn 的 GpuInfo.type 中 1=integrated，0/2=独显/其他。
INTEGRATED_HINTS = (
    "radeon graphics", "vega", "uhd graphics", "hd graphics", "iris",
    "swiftshader", "llvmpipe", "microsoft basic render",
)
DISCRETE_HINTS = (
    "radeon rx", "rx 6", "rx 7", "rx 9", "geforce", "quadro", "rtx ", "gtx ",
    "arc a", "arc b", "nvidia",
)


def _probe_attr(value):
    """ncnn 版本的 GpuInfo 字段有时是属性，有时是方法。"""
    return value() if callable(value) else value


def list_vulkan_devices():
    try:
        rc = ncnn.create_gpu_instance()
        if rc != 0:
            print("ncnn: create_gpu_instance 返回 %s" % rc, file=sys.stderr)
    except Exception as exc:
        print("ncnn: 创建 Vulkan 实例失败: %s" % exc, file=sys.stderr)
        return []
    devices = []
    for idx in range(ncnn.get_gpu_count()):
        try:
            info = ncnn.get_gpu_info(idx)
            name = str(_probe_attr(info.device_name)).strip()
            typ = int(_probe_attr(info.type))
        except Exception as exc:
            name, typ = "unknown", -1
            print("ncnn: 读取 Vulkan[%d] 信息失败: %s" % (idx, exc), file=sys.stderr)
        try:
            heap_mb = int(ncnn.get_gpu_device(idx).get_heap_budget())
        except Exception:
            heap_mb = 0
        devices.append({"index": idx, "name": name, "type": typ, "heap_mb": heap_mb})
        print("ncnn: Vulkan[%d] %s  type=%d  heap=%dMB"
              % (idx, name, typ, heap_mb), file=sys.stderr, flush=True)
    if not devices:
        print("ncnn: ncnn 没有枚举到任何 Vulkan 设备", file=sys.stderr, flush=True)
    return devices


def device_rank(dev):
    """先按独显/核显分类，再才用 heap 做同类内 tiebreak。

    核显的 heap 是共享内存，往往比独显显存数字更大，不能让它压过独显分类。
    """
    name = dev["name"].lower()
    typ = dev["type"]
    cls = 0
    if typ == 1 or any(hint in name for hint in INTEGRATED_HINTS):
        cls -= 1
    if typ == 2 or any(hint in name for hint in DISCRETE_HINTS):
        cls += 1
    return (cls, dev["heap_mb"])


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


def lanczos(rgb, w, h):
    """RGB uint8 (H,W,3) 缩放到 (h,w)。优先 cv2，缺失时用 numpy 最近邻兜底。"""
    if rgb.shape[1] == w and rgb.shape[0] == h:
        return rgb
    try:
        import cv2
        return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)
    except ImportError:
        ys = (np.arange(h) * rgb.shape[0] / h).astype(int).clip(0, rgb.shape[0] - 1)
        xs = (np.arange(w) * rgb.shape[1] / w).astype(int).clip(0, rgb.shape[1] - 1)
        return rgb[ys[:, None], xs]


def main():
    c = None
    keep_count = 0
    if not STREAM_IN:
        import vapoursynth as vs

        core = vs.core
        core.num_threads = os.cpu_count() or 8
        plug = os.environ.get("PLUGIN_DIR")
        ffms = os.environ.get("FFMS2_DLL") or find_dll(plug, "ffms2")
        if not ffms:
            raise SystemExit("缺少 ffms2.dll（用 FFMS2_DLL= 或 PLUGIN_DIR= 指定）")
        try:
            core.std.LoadPlugin(path=ffms)
        except Exception as e:
            if "already loaded" not in str(e):
                raise SystemExit("加载 ffms2 失败: " + str(e))

        with open(KEEPLIST, encoding="utf-8") as f:
            keep = [int(x) for x in f.read().split()]
        keep = keep[SKIP:]
        if LIMIT:
            keep = keep[:LIMIT]
        if not keep:
            raise SystemExit("keep 列表为空（SKIP 超出范围？）")
        keep_count = len(keep)

        clip = core.ffms2.Source(source=SRC, cache=False)
        if (clip.width, clip.height) != (IN_W, IN_H):
            print("warn: 源是 %dx%d, 与 IN_W/IN_H=%dx%d 不符"
                  % (clip.width, clip.height, IN_W, IN_H), file=sys.stderr)
        # VS 的 RGB24 是 planar；后面按平面读出拼成 packed RGB。
        c = core.resize.Bicubic(clip, format=vs.RGB24, matrix_in_s="709", range_in_s="limited")

    param = os.path.join(MODELS_DIR, MODEL + ".param")
    binf = os.path.join(MODELS_DIR, MODEL + ".bin")
    if not (os.path.isfile(param) and os.path.isfile(binf)):
        raise SystemExit("找不到模型 %s / %s" % (param, binf))

    devices = list_vulkan_devices()
    if GPU >= 0:
        chosen = [d for d in devices if d["index"] == GPU]
        if not chosen:
            print("ncnn: 指定的 Vulkan GPU=%d 不在枚举列表中，改用自动选择" % GPU,
                  file=sys.stderr, flush=True)
        candidates = chosen + [d for d in devices if d["index"] != GPU]
    else:
        candidates = sorted(devices, key=device_rank, reverse=True)
    if candidates:
        print("ncnn: 候选设备顺序 " + ", ".join(
            "[%d]%s" % (d["index"], d["name"]) for d in candidates),
            file=sys.stderr, flush=True)

    def build_net(vulkan_index, fp16):
        net = ncnn.Net()
        net.opt.use_vulkan_compute = vulkan_index is not None
        net.opt.use_fp16_packed = bool(fp16)
        net.opt.use_fp16_storage = bool(fp16)
        net.opt.use_fp16_arithmetic = False
        if vulkan_index is not None:
            net.set_vulkan_device(vulkan_index)
        net.load_param(param)
        net.load_model(binf)
        # 用真实输入尺寸做探针：小尺寸探针会让核显通过、到 1080p 才 vkQueueSubmit 失败。
        # CPU 兜底时缩小探针，否则单帧探测就要等很久。
        pw = IN_W if vulkan_index is not None else min(IN_W, 256)
        ph = IN_H if vulkan_index is not None else min(IN_H, 144)
        probe = ncnn.Mat.from_pixels(np.zeros((ph, pw, 3), dtype=np.uint8),
                                     ncnn.Mat.PixelType.PIXEL_RGB, pw, ph)
        probe.substract_mean_normalize(ZERO3, INV255)
        ex = net.create_extractor()
        ex.input("data", probe)
        res = ex.extract("output")
        ret = res[0] if isinstance(res, tuple) else 0
        pmat = res[-1] if isinstance(res, tuple) else res
        arr = pmat.numpy() if pmat is not None else None
        if ret != 0 or arr is None or arr.size == 0:
            raise RuntimeError("探针推理失败 ret=%s" % ret)
        return net

    net = None
    used_index = None
    used_fp16 = USE_FP16
    last_error = None
    for dev in candidates:
        for fp16 in ([True, False] if USE_FP16 else [False]):
            try:
                net = build_net(dev["index"], fp16)
                used_index, used_fp16 = dev["index"], fp16
                print("ncnn: 选中 Vulkan[%d] %s fp16=%d"
                      % (dev["index"], dev["name"], int(fp16)),
                      file=sys.stderr, flush=True)
                break
            except Exception as exc:
                last_error = exc
                print("ncnn: Vulkan[%d] fp16=%d 不可用: %s"
                      % (dev["index"], int(fp16), exc), file=sys.stderr, flush=True)
        if net is not None:
            break

    if net is None and CPU_FALLBACK:
        try:
            net = build_net(None, False)
            print("ncnn: Vulkan 全部失败，回退 CPU（速度极慢）", file=sys.stderr, flush=True)
        except Exception as exc:
            last_error = exc

    if net is None:
        raise SystemExit(
            "ncnn 无可用推理设备（可试 GPU=-1 自动 / 换其他 GPU 编号 / 打开 CPU 兜底）；"
            "最后错误: %s" % last_error)

    print("span: model=%s gpu=%s fp16=%d in=%dx%d out=%dx%d frames=%s mode=%s"
          % (MODEL, "cpu" if used_index is None else used_index, int(used_fp16),
             IN_W, IN_H, OUT_W, OUT_H,
             str(keep_count) if not STREAM_IN else ("<=%d" % LIMIT if LIMIT else "stream"),
             "stdin" if STREAM_IN else "source"),
          file=sys.stderr, flush=True)

    img = np.empty((IN_H, IN_W, 3), dtype=np.uint8)
    buf = np.empty((OUT_H, OUT_W, 4), dtype=np.uint8)
    buf[:, :, 3] = 255
    out = sys.stdout.buffer
    stdin = sys.stdin.buffer
    frame_bytes = IN_W * IN_H * 4
    n = 0
    t0 = time.perf_counter()
    # 两路输入：STREAM_IN 从 stdin 读满一帧 RGBA（上游 FG 已插帧）；否则按 keep 从视频取帧。
    if STREAM_IN:
        frame_iter = range(LIMIT) if LIMIT else range(1 << 30)  # 无 LIMIT 时读到 EOF 为止
    else:
        frame_iter = keep
    for k in frame_iter:
        if STREAM_IN:
            raw = stdin.read(frame_bytes)
            if len(raw) < frame_bytes:
                if len(raw) == 0:
                    break
                raise SystemExit("stdin 半帧中断：%d/%d 字节" % (len(raw), frame_bytes))
            a = np.frombuffer(raw, dtype=np.uint8).reshape(IN_H, IN_W, 4)
            img[:] = a[:, :, :3]
        else:
            f = c.get_frame(k)
            for p in range(3):
                stride = f.get_stride(p)
                addr = f.get_read_ptr(p)
                addr = addr.value if hasattr(addr, "value") else int(addr)
                view = np.frombuffer(
                    (ctypes.c_uint8 * (stride * IN_H)).from_address(addr),
                    dtype=np.uint8).reshape(IN_H, stride)
                img[:, :, p] = view[:, :IN_W]

        # from_pixels 会原地写；img 是可写数组，无需 copy。
        mat = ncnn.Mat.from_pixels(img, ncnn.Mat.PixelType.PIXEL_RGB, IN_W, IN_H)
        mat.substract_mean_normalize(ZERO3, INV255)
        # 不要复用 extractor 并 clear()：会释放 blob allocator 导致空 Mat。
        ex = net.create_extractor()
        ex.input("data", mat)
        res = ex.extract("output")
        ret, om = (res[0], res[-1]) if isinstance(res, tuple) else (0, res)
        if ret != 0 or om is None:
            raise SystemExit("推理失败 ret=%s（帧 %d）" % (ret, n))
        a = om.numpy()
        if a is None or a.size == 0:
            raise SystemExit("空输出（帧 %d）：显存不足或该 GPU 无法整帧推理" % n)
        # float32 NCHW -> uint8 是整链最大的 CPU 开销之一。原地 multiply/clip
        # 避免两次全帧临时分配；尺寸正好时再省掉 lanczos 与中间 rgb（bit-exact）。
        np.multiply(a, 255.0, out=a)
        np.clip(a, 0, 255, out=a)
        if a.shape[1] == OUT_W and a.shape[2] == OUT_H:
            np.copyto(buf[:, :, :3], a.transpose(1, 2, 0), casting="unsafe")
        else:
            rgb = a.transpose(1, 2, 0).astype(np.uint8)
            buf[:, :, :3] = lanczos(rgb, OUT_W, OUT_H)
        out.write(memoryview(buf).cast("B"))
        n += 1
        if EVERY and n % EVERY == 0:
            el = time.perf_counter() - t0
            total = keep_count if not STREAM_IN else (LIMIT if LIMIT else n)
            print("span: %d/%d  %.1f ms/frame  eta %.1f min"
                  % (n, total, 1000 * el / n, (total - n) * el / n / 60),
                  file=sys.stderr, flush=True)
    out.flush()
    el = time.perf_counter() - t0
    print("span: done %d frames in %.1fs (%.1f ms/frame)"
          % (n, el, 1000 * el / max(n, 1)), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
