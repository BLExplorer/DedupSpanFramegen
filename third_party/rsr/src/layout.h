// 激活张量的显存布局（唯一权威定义，conv / GN / rgb3 / pixelshuffle 都按这里编址）
//
// ========================= 行内零填充（pitch）=========================
// 每个激活缓冲的每一行左右各带 kPadCols 个零列，行距 pitch 与「计算宽度」解耦：
//
//     idx(c, h, w) = ((c >> 4) * (TH * PITCH) + h * PITCH + w) * 16 + (c & 15)
//
//     w ∈ [0, kPadCols)                : 零列（左边界，分配时一次性清零，之后没人写）
//     w ∈ [kPadCols, kPadCols + Wr)    : 真实像素
//     w ∈ [kPadCols + Wr, PITCH)       : 零列（右边界 + 计算宽度向上取 128 的余量）
//
// 为什么需要它：卷积的像素索引是线性的，列方向不做夹取，(s - pad) 偏移在左右边缘会
// 落到「相邻行」。旧实现靠 tile 两侧各留 pad 列边距、算完把这几列丢掉的土办法绕开，
// 代价是 tile 宽度必须 >= 画面宽 + 2*pad，向上取 128 的倍数后 1080p 要从 1920 抬到
// 2048（白算 6.7%），640 宽要从 640 抬到 768（白算 20%）。
//
// 有了行内零列，越界读落在真实的零上（与训练时的 zero padding 逐比特一致），
// 于是计算宽度可以只等于画面宽本身，1080p 少算 6.7%，640 少算 20%。
//
// kPadCols = 8 = 最大卷积半径（17x17 层的 pad=8），3x3 只用得上 1 列、1x1 用不上，
// 多出来的列是 16 列/行的固定存储开销（1080p 下 0.83%）。
#pragma once

constexpr int kPadCols = 8;

// 计算宽度：WMMA 的像素片段是 128 的倍数（NP = 16*NPW*WN），向上取整。
inline int convComputeWidth(int wr) { return ((wr + 127) / 128) * 128; }

// 存储行距：计算宽度 + 左右各 kPadCols 列零
inline int convPitch(int wr) { return convComputeWidth(wr) + 2 * kPadCols; }
