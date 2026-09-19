# FrameStack CRNN:面向"视觉暂留/运动伪装"验证码的时序识别模型
#
# 与普通 CRNN 的区别只在输入:本模型把 NUM_FRAMES 帧(以及可选的运动差分/统计通道)
# 沿通道维叠成 (C, H, W) 输入。CNN 的 3x3 卷积会自动混合相邻通道,从而学到
# "帧间差分→反向滚动边界"这一视觉暂留的核心判别特征;双向 LSTM 负责沿宽度方向
# 并行做序列建模,最后由 CTC 输出变长字符序列。
#
# 结构复用 Digital-Letters-OCR 的 CRNN(7 段卷积 + 双 BiLSTM + CTC),此处做了
# 精简:去掉噪声正则模块(noise_modules),保留 BN/Dropout,保持子项目自包含。

import math

import torch
import torch.nn as nn


class TemporalAlign3D(nn.Module):
    """前置 3D 时间聚合层:让网络自己在时间轴上自适应地对齐/聚合多帧。

    输入 (B, 1, T, H, W) 的原始灰度帧序列,用两层 3D 卷积沿时间维融合,
    把"怎么对齐"变成可学的能力——静止靶学会恒等聚,移动靶学会跨帧对齐,
    从而一个模型同时覆盖固定靶与移动靶(不同运动方向由训练期时间反演增强保证)。
    """
    def __init__(self, in_ch=1, chan=8, t_down=2, leaky=False):
        super().__init__()
        act = nn.LeakyReLU(0.2, inplace=True) if leaky else nn.ReLU(inplace=True)
        self.block1 = nn.Sequential(
            nn.Conv3d(in_ch, chan, (3, 3, 3), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(chan), act,
        )
        self.block2 = nn.Sequential(
            nn.Conv3d(chan, chan, (3, 3, 3), stride=(t_down, 1, 1), padding=(1, 1, 1), bias=False),
            nn.BatchNorm3d(chan), act,
        )
        self.t_down = t_down

    def forward(self, x):
        # x: (B, 1, T, H, W) -> (B, chan, ceil(T/t_down), H, W)
        return self.block2(self.block1(x))

    @staticmethod
    def out_channels(chan, in_t, t_down):
        """3D 层输出合并到通道后,2D CNN 的输入通道数 = chan * ceil(T/t_down)"""
        return chan * math.ceil(in_t / t_down)


class BidirectionalLSTM(nn.Module):
    def __init__(self, nIn, nHidden, nOut):
        super(BidirectionalLSTM, self).__init__()
        self.rnn = nn.LSTM(nIn, nHidden, bidirectional=True)
        self.embedding = nn.Linear(nHidden * 2, nOut)

    def forward(self, x):
        recurrent, _ = self.rnn(x)                 # T, B, H*2
        T, B, H = recurrent.size()
        t_rec = recurrent.view(T * B, H)           # 展平后线性映射
        output = self.embedding(t_rec).view(T, B, -1)
        return output


class FrameStackCRNN(nn.Module):
    def __init__(self, imgH, nc, nclass, nh=256, leakyReLU=False, align=None):
        """
        :param imgH:   输入图像高度(必须被下采样倍数 64 整除,默认 64)
        :param nc:     2D CNN 输入通道数
                         - align=None: = 时序特征通道数(build_features 输出的 C)
                         - align!=None: = TemporalAlign3D 聚合后并入通道的通道数
        :param nclass: 输出类别数 = 字符集长度 + 1(CTC blank = 0)
        :param nh:     LSTM 隐藏层节点数
        :param align:  前置 3D 时间聚合层(TemporalAlign3D)或 None
        """
        super(FrameStackCRNN, self).__init__()
        assert imgH % 64 == 0, f'imgH={imgH} 必须能被 64 整除(CNN 总下采样 64 倍,输出高度需为 1)'
        self.align = align
        self.aligned_channels = None

        # ---- CNN:7 段卷积(+BN+ReLU)交错下采样,高度 64 倍、宽度 2 倍 ----
        conv_ks = [(3, 3), (3, 3), (3, 3), (3, 3), (3, 3), (3, 3), (2, 2)]
        conv_ps = [(1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (0, 0)]
        conv_ss = [(1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (2, 2)]
        conv_nm = [64, 128, 256, 256, 512, 512, 512]
        pool_ks = [(2, 1), (2, 1), (2, 1), (2, 1), (1, 1), (1, 1), (2, 1)]
        pool_ss = [(2, 1), (2, 1), (2, 1), (2, 1), (1, 1), (1, 1), (2, 1)]

        cnn = nn.Sequential()
        for i in range(7):
            nIn = nc if i == 0 else conv_nm[i - 1]
            cnn.add_module(f'conv{i}', nn.Conv2d(nIn, conv_nm[i], conv_ks[i], conv_ss[i],
                                                 conv_ps[i], bias=False))
            cnn.add_module(f'bn{i}', nn.BatchNorm2d(conv_nm[i]))
            act = nn.LeakyReLU(0.2, inplace=True) if leakyReLU else nn.ReLU(inplace=True)
            cnn.add_module(f'act{i}', act)
            cnn.add_module(f'pool{i}', nn.MaxPool2d(pool_ks[i], pool_ss[i]))
        self.cnn = cnn
        self.dropout = nn.Dropout(0.4)

        # ---- RNN:双向 LSTM + CTC ----
        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, nh, nh),
            nn.Dropout(0.4),
            BidirectionalLSTM(nh, nh, nclass),
        )

    def forward(self, x):
        if self.align is not None:
            # x: (B, C, T, H, W) 帧序列(RGB 3 通道 + 可选方向通道) -> 3D 聚合 -> 时间维并入通道成 2D
            B, C, T, H, W = x.shape
            x = self.align(x)                                    # (B, chan, T2, H, W)
            _, ch, t2, h, w = x.shape
            self.aligned_channels = ch * t2
            x = x.transpose(1, 2).reshape(B, ch * t2, h, w)      # (B, chan*T2, H, W)
        conv = self.cnn(x)                      # B, 512, 1, W
        assert conv.size(2) == 1, f'CNN 输出高度应为 1,得到 {conv.size(2)}'
        conv = conv.squeeze(2)                  # B, 512, W
        conv = self.dropout(conv)
        conv = conv.permute(2, 0, 1)            # W, B, 512 = T, B, C
        return self.rnn(conv)                   # T, B, nclass