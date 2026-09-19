# GIF 解码与时序特征构建
#
# 视觉暂留验证码的核心信息只存在于帧与帧之间(文字区/背景区反向滚动噪声),
# 单帧是无判别信息的随机噪点。因此本模块负责:
#   1. 把一张 GIF 解码为若干 RGB 彩色帧
#   2. 按需采样 NUM_FRAMES 帧,并构建"帧堆叠 + 运动差分 + 帧均值/方差"的时序特征张量
#       该张量直接作为 FrameStack CRNN 的输入 (C, H, W),C 按 RGB 三通道计数
#
# 输入特征模式 mode (在 train.py 顶部配置),C 均按 RGB 每帧 3 通道计:
#   'stack'      仅原始帧堆叠                          C = 3N
#   'diff'       帧堆叠 + 相邻帧绝对差分(运动能量)      C = 3N + 3(N-1)
#   'stack_diff' 帧堆叠 + 差分 + 帧均值/帧方差(推荐)     C = 3N + 3(N-1) + 6
#   'stack_flow' 帧堆叠 + 方向编码(最优位移)             C = 3N + 1
#   'stack_diff_flow' 帧堆叠 + 差分 + 方向编码            C = 3N + 3(N-1) + 1
# 方向编码(flow):多候选垂直位移对齐残差取最优,显式给出"运动方向"。
#   视觉暂留验证码判别信号是运动方向(文字区/背景区反向),|差分| 无符号,
#   原始帧/差分都不携带方向,必须显式编码方向通道模型才学得到。

import io
import random

import numpy as np
import torch
from PIL import Image

FLOW_KMAX = 4  # 方向编码:垂直位移候选范围(±FLOW_KMAX 行)


def decode_frames(gif_bytes: bytes):
    """把 GIF 字节解码为 RGB 帧列表(PIL 'RGB' 模式)。兼容帧数/时长不同的 GIF"""
    im = Image.open(io.BytesIO(gif_bytes))
    frames = []
    try:
        while True:
            im.seek(len(frames))
            frames.append(im.convert('RGB'))  # 保留彩色信息,与模型输入一致
    except EOFError:
        pass
    im.close()
    return frames


def sample_frame_indices(total: int, n: int):
    """从 total 帧中均匀抽取 n 帧下标;帧数不足则取全部"""
    if total <= n:
        return list(range(total))
    step = total / n
    return [int(i * step) for i in range(n)]


def _frame_to_tensor(img, imgH: int):
    """单帧 RGB PIL 图 -> (3, imgH, W) 张量,高度固定 imgH、宽度等比缩放,归一化到 [-1,1]"""
    w, h = img.size
    new_w = int(imgH * w / h) if h > 0 else w
    img = img.resize((new_w, imgH), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)      # (H, W, 3), 0..255
    t = torch.from_numpy(arr.transpose(2, 0, 1))  # (3, H, W)
    t = t / 255.0 * 2.0 - 1.0                     # -> [-1, 1]
    return t


def build_features(frames, imgH: int, num_frames=None, mode='stack_diff', augment=False):
    """
    从帧列表构建时序特征张量 (C, H, W)。

    :param frames: decode_frames 返回的 PIL RGB 帧列表
    :param imgH:   目标图像高度(必须被模型下采样倍数整除,默认 64)
    :param num_frames: 采样帧数;None=取全部帧
    :param mode:   特征模式 'stack'/'diff'/'stack_diff'/'*_flow'
    :param augment: 训练期增强:随机帧偏移 + 时间反演 + 亮度抖动
                    时间反演对标签无影响(只改变滚动方向),可提升对不同运动方向的泛化
    """
    total = len(frames)
    nf = num_frames or total
    idx = sample_frame_indices(total, nf)
    if len(idx) < nf:          # 帧数不足 num_frames 时,重复末帧补齐,保证通道数 C 恒定
        idx = idx + [idx[-1]] * (nf - len(idx))

    if augment and total > nf:
        d = random.randint(0, total - 1)  # 随机起始偏移
        idx = [(i + d) % total for i in idx]

    fr = torch.stack([_frame_to_tensor(frames[i], imgH) for i in idx], dim=0)  # (N, 3, H, W)

    if augment and random.random() < 0.5:
        fr = torch.flip(fr, dims=[0])  # 时间反演,训练模型对两种滚动方向都鲁棒
    if augment:
        b = random.uniform(0.9, 1.1)  # 亮度抖动
        fr = fr * b

    N, C, H, W = fr.shape
    stack = fr.reshape(N * C, H, W)              # 帧堆叠通道:先帧后 RGB 通道

    chs = [stack]
    if mode in ('diff', 'stack_diff', 'stack_diff_flow'):
        diffs = (fr[1:] - fr[:-1]).reshape((N - 1) * C, H, W)   # 相邻帧差分 → 运动边界能量
        chs.append(diffs.abs())
    if mode in ('mean', 'stack_diff'):
        chs.append(fr.mean(dim=0))               # (3, H, W)
        chs.append(fr.var(dim=0))                # (3, H, W)
    if mode in ('flow', 'stack_flow', 'stack_diff_flow'):
        # 方向编码:多候选垂直位移对齐残差,取"残差最小的位移"作为该像素运动方向。
        # 视觉暂留验证码的判别信号是"运动方向"(文字区/背景区反向),|差分| 只给幅度、
        # 不携带方向符号,模型因此学不到。这里把方向显式编码成通道。
        # 各 RGB 通道方向图基本一致,平均成单通道即可。
        chs.append(build_flow_direction(fr, kmax=FLOW_KMAX).mean(dim=0, keepdim=True))
    return torch.cat(chs, dim=0).clamp(-1.0, 1.0)


def build_flow_direction(stack, kmax=FLOW_KMAX):
    """对帧堆叠 stack:(N,C,H,W) 或 (N,H,W) [-1,1],求逐像素最优垂直位移(方向图)。

    对每个候选位移 k∈[-kmax,kmax],计算相邻帧位移对齐后的平均绝对残差,
    每个像素取残差最小的 k,归一化到 [-1,1] 作为该像素的运动方向通道。
    返回 (C,H,W),每个 RGB 通道一张方向图;调用方按需平均成单通道。
    """
    if stack.dim() == 3:
        stack = stack.unsqueeze(1)
    N, C, H, W = stack.shape
    if N < 2:
        return torch.zeros((C, H, W), dtype=stack.dtype)
    err = stack.new_zeros((2 * kmax + 1, C, H, W))
    for i in range(N - 1):
        cur = stack[i]
        nxt = stack[i + 1]
        for j, k in enumerate(range(-kmax, kmax + 1)):
            # 垂直方向按行循环位移(与生成器滚动一致);k>0 向下。帧结构 (N,C,H,W) 中 H 在第 2 维
            shifted = torch.roll(nxt, k, dims=1)
            err[j] += (shifted - cur).abs()
    err /= max(1, N - 1)
    best = err.argmin(dim=0).float()          # (C, H, W), 0..2kmax
    flow = (best - kmax) / kmax               # -> [-1, 1],方向图
    return flow


def build_frames(frames, imgH: int, num_frames=None, augment=False, flow=False):
    """
    构建"RGB 帧序列"(3, T, H, W)供 3D 时间聚合层(TemporalAlign3D)使用;
    flow=True 时额外并入一运动方向通道,输出 (4, T, H, W):
      通道0-2 = 原始 RGB 帧序列(T 帧 × 3 通道)
      通道3   = build_flow_direction 的方向编码(各 RGB 通道平均),沿时间维平铺 T 次

    方向通道的意义:视觉暂留验证码的判别信号是"运动方向"(文字区/背景区反向滚动),
    而原始帧/绝对差分都不携带方向符号。直接喂入显式方向通道,让 3D 卷积不必
    从无符号幅度里强行学方向——这对"通用"模型的收敛与泛化都更稳妥。
    时间反演增强会让该通道同步变号,恰好强化模型对两种滚动方向的鲁棒性。

    :param frames: decode_frames 返回的 PIL RGB 帧列表
    :param imgH:   目标图像高度
    :param num_frames: 采样帧数(不足时重复末帧补齐,保证 T 恒定);None=取全部
    :param augment: 训练增强:随机帧偏移 + 时间反演 + 亮度抖动
    :param flow:    True 时在通道维并入运动方向通道(需 frame≥2)
    """
    total = len(frames)
    nf = num_frames or total
    idx = sample_frame_indices(total, nf)
    if len(idx) < nf:
        idx = idx + [idx[-1]] * (nf - len(idx))
    if augment and total > nf:
        d = random.randint(0, total - 1)
        idx = [(i + d) % total for i in idx]

    fr = torch.stack([_frame_to_tensor(frames[i], imgH) for i in idx], dim=0)  # (T, 3, H, W)

    if augment and random.random() < 0.5:
        fr = torch.flip(fr, dims=[0])  # 时间反演,对两种滚动/移动方向都鲁棒
    if augment:
        b = random.uniform(0.9, 1.1)
        fr = fr * b

    chans = [fr.transpose(0, 1)]  # (3, T, H, W)
    if flow and fr.shape[0] >= 2:
        # 方向编码 (C,H,W) 平均成 (1,H,W),沿时间维平铺成 (1,T,H,W)
        dir0 = build_flow_direction(fr, kmax=FLOW_KMAX).mean(dim=0, keepdim=True)
        chans.append(dir0.expand(1, fr.shape[0], -1, -1))
    return torch.cat(chans, dim=0).clamp(-1.0, 1.0)  # (3,T,H,W) 或 (4,T,H,W)


if __name__ == '__main__':
    # 自检:绘制一段合成 RGB 噪声序列看特征构建是否正常
    from PIL import ImageDraw
    fake = []
    for t in range(16):
        im = Image.new('RGB', (64, 32), (20, 20, 20))
        ImageDraw.Draw(im).text((10, 8), 'TEST', fill=(200, 200, 200))
        fake.append(im)
    feat = build_features(fake, imgH=32, num_frames=16, mode='stack_diff')
    print('features shape:', tuple(feat.shape))
    f2 = build_frames(fake, imgH=32, num_frames=16, flow=True)
    print('build_frames shape:', tuple(f2.shape))