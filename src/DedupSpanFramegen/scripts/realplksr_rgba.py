#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RealPLKSR 2x (ROCm/PyTorch, spandrel) -> stdout RGBA8 裸帧。

与 span_ncnn_rgba.py 完全同一契约：stdin/stdout 传 RGBA8 裸帧，环境变量控制
取帧与尺寸，供 PipelineService 作为可选「超分引擎」直接替换 SPAN 那一段。

依赖（不在便携包里，需用户单独配 ROCm 环境，用 ROCM_PYTHON 指向该 python.exe）：
    torch (ROCm wheel) + spandrel + opencv-python + numpy

环境变量:
    SRC          源视频（非流模式时按 KEEPLIST 取帧）
    KEEPLIST     一行一个保留的源帧号（递增）
    SKIP / LIMIT 跳过前 N 帧 / 只输出 N 帧（0=全部）
    IN_W / IN_H  源分辨率
    OUT_W / OUT_H 目标输出分辨率（模型先超到 native×，再 Lanczos 缩放到这里）
    INPUT_STDIN=1 从 stdin 读 RGBA 裸帧（插帧前置管线用），不再按 KEEPLIST 取帧
    STAT_EVERY   进度间隔（默认 50）
    PLKSR_WEIGHT pth 权重路径（默认 engine/models/realplksr/2x_realplksr_mssim_pretrain.pth）
    PLKSR_TILE   tile 尺寸（默认 512）
    PLKSR_PAD    tile 上下文像素（默认 16）
    PLKSR_PAD_BUCKET 上下文尺寸补齐到该像素倍数（默认 32；0=不补齐）
                 1080p 实测把 9 种 tile shape 压到 4 种，冷启动 91s→13s，稳态不变
    PLKSR_FIXED_PAD 1=所有 tile 强制同一 shape（默认 0；冷启动最快但稳态约慢 48%，长片可选）
    PLKSR_FP16   0=fp32（默认 fp16）
    ROCM_FRAC    torch 显存比例上限（默认 0.40，安全闸门）
"""
import os
import sys
import time
import subprocess
from pathlib import Path

# ---- ROCm 快配置（已验证安全）：在 import torch 前设好 ----
_ENV_DEFAULTS = {
    "MIOPEN_DEBUG_CONV_WINOGRAD": "1",
    "MIOPEN_DEBUG_CONV_FFT": "0",
    "MIOPEN_DEBUG_CONV_GEMM": "1",
    "MIOPEN_FIND_MODE": "NORMAL",
    "MIOPEN_ENABLE_LGBM_SELECTOR": "0",
    "MIOPEN_CUSTOM_CACHE_DIR": os.environ.get("MIOPEN_CACHE_DIR") or r"C:\remv\miopen_cache",
    "MIOPEN_ENABLE_LOGGING": "0",
    "MIOPEN_LOG_LEVEL": "1",
    "MIOPEN_ENABLE_LOGGING_ELAPSED_TIME": "0",
    "MIOPEN_DEBUG_CK_DEFAULT_KERNELS": "0",
    "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True",
    "AMD_SERIALIZE_KERNEL": "0",
    # HIP_VISIBLE_DEVICES 不在此强制：让用户环境自带（多卡机器由外部指定）
}
for _k, _v in _ENV_DEFAULTS.items():
    # 强制覆盖：确保与已验证的快配置一致（外部环境可能残留旧值拖慢 90 倍）
    os.environ[_k] = _v
# 显式指定计算卡（多卡机器；单卡机器用户可外部覆盖为 0）
os.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
os.makedirs(os.environ["MIOPEN_CUSTOM_CACHE_DIR"], exist_ok=True)

import ctypes  # noqa: E402
for _p in (r"C:\remv\Lib\site-packages\_rocm_sdk_core\bin",
           r"C:\remv\Lib\site-packages\_rocm_sdk_libraries\bin"):
    if os.path.isdir(_p):
        os.add_dll_directory(_p)
for _dll in ("MIOpen.dll", "MIOpenCKGroupedConv_gfx1201.dll"):
    try:
        ctypes.WinDLL(_dll)
    except OSError as exc:
        print("plksr: preload %s: %s" % (_dll, exc), file=sys.stderr, flush=True)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from spandrel import ModelLoader  # noqa: E402

SRC = os.environ["SRC"]
IN_W = int(os.environ.get("IN_W", "1920"))
IN_H = int(os.environ.get("IN_H", "1080"))
OUT_W = int(os.environ.get("OUT_W", str(IN_W * 2)))
OUT_H = int(os.environ.get("OUT_H", str(IN_H * 2)))
SKIP = int(os.environ.get("SKIP", "0"))
LIMIT = int(os.environ.get("LIMIT", "0"))
EVERY = int(os.environ.get("STAT_EVERY", "50"))
STREAM_IN = os.environ.get("INPUT_STDIN", "0") != "0"
TILE = int(os.environ.get("PLKSR_TILE", "512"))
PAD = int(os.environ.get("PLKSR_PAD", "16"))
BUCKET = int(os.environ.get("PLKSR_PAD_BUCKET", "32") or 0)
FIXED_PAD = os.environ.get("PLKSR_FIXED_PAD", "0") != "0"
FP16 = os.environ.get("PLKSR_FP16", "1") != "0"
FRAC = float(os.environ.get("ROCM_FRAC", "0.40"))
HERE = Path(__file__).resolve().parent
DEFAULT_W = HERE.parent / "models" / "realplksr" / "2x_realplksr_mssim_pretrain.pth"
WEIGHT = os.environ.get("PLKSR_WEIGHT") or str(DEFAULT_W)

if not torch.cuda.is_available():
    raise SystemExit("plksr: CUDA/HIP 不可用（检查 ROCm 环境与 HIP_VISIBLE_DEVICES）")
torch.cuda.init()
torch.cuda.set_per_process_memory_fraction(FRAC, 0)
dev = torch.device("cuda:0")

desc = ModelLoader().load_from_file(WEIGHT)
model = desc.model.eval()
if FP16:
    model = model.half()
model = model.to(dev)
scale = desc.scale
dt = next(model.parameters()).dtype
print("plksr: %s scale=%d dtype=%s tile=%d pad=%d bucket=%d fixed=%d "
      "in=%dx%d out=%dx%d mode=%s"
      % (type(model).__name__, scale, dt, TILE, PAD, BUCKET, int(FIXED_PAD),
         IN_W, IN_H, OUT_W, OUT_H,
         "stdin" if STREAM_IN else "source"), file=sys.stderr, flush=True)


def read_exact(f, n):
    parts = []
    left = n
    while left > 0:
        b = f.read(left)
        if not b:
            return b"".join(parts)
        parts.append(b)
        left -= len(b)
    return b"".join(parts)


def superres(rgb, tile=TILE, pad=PAD):
    x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
    x = x.to(dev).to(dt).div_(255.0).unsqueeze(0)
    h, w = x.shape[2:]
    if h <= tile and w <= tile:
        return model(x)
    out = torch.empty((1, 3, h * scale, w * scale), dtype=torch.float32, device=dev)
    if BUCKET:
        # 分桶模式（默认）：上下文按原逻辑裁，再补到 BUCKET 的倍数。
        # 1080p 下 9 种 tile shape 压成 4 种，冷启动大幅缩短且稳态不变。
        for yy in range(0, h, tile):
            for xx in range(0, w, tile):
                th, tw = min(tile, h - yy), min(tile, w - xx)
                y0, y1 = max(0, yy - pad), min(h, yy + th + pad)
                x0, x1 = max(0, xx - pad), min(w, xx + tw + pad)
                c = x[:, :, y0:y1, x0:x1]
                bh = ((c.shape[2] + BUCKET - 1) // BUCKET) * BUCKET
                bw = ((c.shape[3] + BUCKET - 1) // BUCKET) * BUCKET
                if bh != c.shape[2] or bw != c.shape[3]:
                    c = F.pad(c, (0, bw - c.shape[3], 0, bh - c.shape[2]))
                ot = model(c)
                out[:, :, yy * scale:(yy + th) * scale, xx * scale:(xx + tw) * scale] = ot[
                    :, :, (yy - y0) * scale:(yy - y0 + th) * scale,
                    (xx - x0) * scale:(xx - x0 + tw) * scale]
    elif FIXED_PAD:
        # 全固定模式（长片可选）：每个 tile 都是 tile+2*pad，冷启动最快，
        # 但边缘小 tile 也被按整块算，稳态约慢 48%。
        fixed = tile + 2 * pad
        gh = ((h + tile - 1) // tile) * tile + 2 * pad
        gw = ((w + tile - 1) // tile) * tile + 2 * pad
        xp = torch.zeros((1, 3, gh, gw), dtype=x.dtype, device=x.device)
        xp[:, :, pad:pad + h, pad:pad + w] = x
        for yy in range(0, h, tile):
            for xx in range(0, w, tile):
                th, tw = min(tile, h - yy), min(tile, w - xx)
                ot = model(xp[:, :, yy:yy + fixed, xx:xx + fixed])
                out[:, :, yy * scale:(yy + th) * scale, xx * scale:(xx + tw) * scale] = ot[
                    :, :, pad * scale:(pad + th) * scale,
                    pad * scale:(pad + tw) * scale]
    else:
        for yy in range(0, h, tile):
            for xx in range(0, w, tile):
                th, tw = min(tile, h - yy), min(tile, w - xx)
                y0, y1 = max(0, yy - pad), min(h, yy + th + pad)
                x0, x1 = max(0, xx - pad), min(w, xx + tw + pad)
                ot = model(x[:, :, y0:y1, x0:x1])
                out[:, :, yy * scale:(yy + th) * scale, xx * scale:(xx + tw) * scale] = ot[
                    :, :, (yy - y0) * scale:(yy - y0 + th) * scale,
                    (xx - x0) * scale:(xx - x0 + tw) * scale]
    return out


def lanczos(rgb, w, h):
    return cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)


# ---- 取帧迭代器 ----
if STREAM_IN:
    frame_bytes = IN_W * IN_H * 4
    stdin = sys.stdin.buffer
    last_keep = 1 << 30
else:
    keep_path = os.environ["KEEPLIST"]
    with open(keep_path, encoding="utf-8") as f:
        keep = [int(x) for x in f.read().split()]
    keep = keep[SKIP:]
    if LIMIT > 0:
        keep = keep[:LIMIT]
    if not keep:
        print("plksr: keep 为空", file=sys.stderr, flush=True)
        sys.exit(0)
    last_keep = keep[-1]
    ff = os.environ.get("FFMPEG") or str(HERE.parent / "bin" / "ffmpeg.exe")
    if not os.path.isfile(ff):
        raise SystemExit("plksr: 找不到 ffmpeg: " + ff)
    dec = subprocess.Popen(
        [ff, "-v", "error", "-nostdin", "-i", SRC, "-an",
         "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    keep_set = set(keep)
    keep_index = 0
    keep_sorted = keep

# ---- 输出缓冲 ----
out = sys.stdout.buffer
rgba = np.empty((OUT_H, OUT_W, 4), dtype=np.uint8)
rgba[:, :, 3] = 255
img = np.empty((IN_H, IN_W, 3), dtype=np.uint8)
n = 0
t0 = time.perf_counter()
try:
    if STREAM_IN:
        iterator = range(LIMIT) if LIMIT else range(1 << 30)
    else:
        iterator = range(last_keep + 1)

    for k in iterator:
        if STREAM_IN:
            raw = read_exact(stdin, frame_bytes)
            if len(raw) == 0:
                break
            if len(raw) < frame_bytes:
                raise SystemExit("plksr: stdin 半帧中断 %d/%d" % (len(raw), frame_bytes))
            a = np.frombuffer(raw, np.uint8).reshape(IN_H, IN_W, 4)
            img[:] = a[:, :, :3]
            do_frame = True
        else:
            raw = read_exact(dec.stdout, IN_W * IN_H * 3)
            if len(raw) < IN_W * IN_H * 3:
                break
            if k == keep_sorted[keep_index]:
                img[:] = np.frombuffer(raw, np.uint8).reshape(IN_H, IN_W, 3)
                do_frame = True
                keep_index += 1
            else:
                do_frame = False

        if not do_frame:
            continue

        with torch.no_grad():
            y = superres(img)
        arr = (y.squeeze(0).float().clamp_(0, 1).mul_(255).round_()
               .permute(1, 2, 0).cpu().numpy().astype(np.uint8))
        if arr.shape[1] == OUT_W and arr.shape[2] == OUT_H:
            rgba[:, :, :3] = arr
        else:
            rgba[:, :, :3] = lanczos(arr, OUT_W, OUT_H)
        out.write(memoryview(rgba).cast("B"))
        n += 1
        if EVERY and n % EVERY == 0:
            el = time.perf_counter() - t0
            total = len(keep_sorted) if not STREAM_IN else (LIMIT if LIMIT else n)
            print("span: %d/%d  %.1f ms/frame  eta %.1f min"
                  % (n, total, 1000 * el / n, (total - n) * el / n / 60),
                  file=sys.stderr, flush=True)
finally:
    if not STREAM_IN:
        try:
            dec.stdout.close()
        except Exception:
            pass
        dec.terminate()
out.flush()
el = time.perf_counter() - t0
print("span: done %d frames in %.1fs (%.1f ms/frame)"
      % (n, el, 1000 * el / max(n, 1)), file=sys.stderr, flush=True)
