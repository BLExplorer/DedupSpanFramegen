#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按 KEEPLIST 从源片解码原始分辨率 RGBA8 裸帧 -> stdout。

供「插帧放在超分前」管线做链首：source_rgba -> FLOW -> FG -> SPAN(stdin) -> ENC。
这样 FLOW/FG 在源分辨率（如 1920x1080）跑，开销远低于在 4K 跑；插出来的帧
再逐帧送进超分，插帧位也有真实超分细节（而不是 FG 合成帧直接放大）。

环境变量:
  SRC         源视频
  KEEPLIST    一行一个保留的源帧号（递增；可空格分隔）
  SKIP / LIMIT 跳过前 N 个 / 只输出 N 帧（0=全部）
  IN_W IN_H   源分辨率（仅用于告警核对）
  PLUGIN_DIR  插件目录（递归找 ffms2*.dll）
  STAT_EVERY  进度打印间隔（默认 100）
"""
import ctypes
import os
import sys
import time

import numpy as np

SRC = os.environ["SRC"]
KEEPLIST = os.environ["KEEPLIST"]
IN_W = int(os.environ.get("IN_W", "1920"))
IN_H = int(os.environ.get("IN_H", "1080"))
SKIP = int(os.environ.get("SKIP", "0"))
LIMIT = int(os.environ.get("LIMIT", "0"))
EVERY = int(os.environ.get("STAT_EVERY", "100"))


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


def main():
    import vapoursynth as vs

    core = vs.core
    core.num_threads = min(4, os.cpu_count() or 4)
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

    clip = core.ffms2.Source(source=SRC, cache=False)
    if (clip.width, clip.height) != (IN_W, IN_H):
        print("warn: 源是 %dx%d, 与 IN_W/IN_H=%dx%d 不符"
              % (clip.width, clip.height, IN_W, IN_H), file=sys.stderr)
    # RGBA packed：R,G,B,A 四通道，A=255。转 RGB24 planar 后逐平面读出拼成 packed RGBA。
    c = core.resize.Bicubic(clip, format=vs.RGB24, matrix_in_s="709", range_in_s="limited")

    W, H = clip.width, clip.height
    buf = np.empty((H, W, 4), dtype=np.uint8)
    buf[:, :, 3] = 255
    out = sys.stdout.buffer
    n = 0
    t0 = time.perf_counter()
    for k in keep:
        f = c.get_frame(k)
        for p in range(3):
            stride = f.get_stride(p)
            addr = f.get_read_ptr(p)
            addr = addr.value if hasattr(addr, "value") else int(addr)
            view = np.frombuffer(
                (ctypes.c_uint8 * (stride * H)).from_address(addr),
                dtype=np.uint8).reshape(H, stride)
            buf[:, :, p] = view[:, :W]
        out.write(memoryview(buf).cast("B"))
        n += 1
        if EVERY and n % EVERY == 0:
            el = time.perf_counter() - t0
            print("source: %d/%d  %.1f fps" % (n, len(keep), n / el),
                  file=sys.stderr, flush=True)
    out.flush()
    print("source: done %d frames, %dx%d in %.1fs"
          % (n, W, H, time.perf_counter() - t0), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
