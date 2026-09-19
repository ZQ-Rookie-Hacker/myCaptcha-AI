# 视觉暂留验证码识别 API(Flask)
#
# 提供 POST /recognize,收 GIF 文件,返回识别文字。用于接入 test_ 或外部调用。
#
# 用法:
#   python app.py
#   curl -F "image=@验证码.gif" http://localhost:10881/recognize

import os

import torch
import torch.nn as nn
from flask import Flask, request

import frames
import utils
from model import FrameStackCRNN, TemporalAlign3D
from utils import CHAR_SET

script_dir = os.path.dirname(os.path.abspath(__file__))

# ---- 顶部配置区(与 train.py 保持一致) ----
IMG_H = 64
NUM_FRAMES = 12
FRAME_MODE = 'stack_diff'
USE_ALIGN = True
ALIGN_FLOW = True     # 与 train.py 一致:USE_ALIGN=True 时并入运动方向通道(3D 层输入 4 通道)
ALIGN_CHAN = 8
ALIGN_T_DOWN = 2
# 权重路径:默认与脚本同目录;Docker 部署时用环境变量 MODEL_PATH 指向挂载的权重卷
MODEL_PATH = os.environ.get('MODEL_PATH', os.path.join(script_dir, 'VPCR.pth'))
HOST = '0.0.0.0'
PORT = 10801

app = Flask(__name__)

_model = None
_converter = None


def infer_nc():
    extra = 2 if FRAME_MODE == 'stack_diff' else 0
    diff = NUM_FRAMES - 1 if FRAME_MODE in ('diff', 'stack_diff') else 0
    return NUM_FRAMES + diff + extra


def build_model():
    if USE_ALIGN:
        # 与 train.py 的 _init_model 一致:RGB 三通道 + 可选 1 通道方向图
        align = TemporalAlign3D(in_ch=4 if ALIGN_FLOW else 3, chan=ALIGN_CHAN, t_down=ALIGN_T_DOWN)
        nc = TemporalAlign3D.out_channels(ALIGN_CHAN, NUM_FRAMES, ALIGN_T_DOWN)
        return FrameStackCRNN(imgH=IMG_H, nc=nc, nclass=len(CHAR_SET) + 1, nh=256, align=align)
    return FrameStackCRNN(imgH=IMG_H, nc=infer_nc(), nclass=len(CHAR_SET) + 1, nh=256)


def load_model():
    global _model, _converter
    if _model is not None:
        return
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f'权重不存在: {MODEL_PATH}, 请先运行 train.py')
    _model = build_model()
    _model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'), strict=True)
    _model.eval()
    if torch.cuda.is_available():
        _model = _model.cuda()
    _converter = utils.strLabelConverter(CHAR_SET)


@app.route('/recognize', methods=['POST'])
def recognize():
    f = request.files.get('image')
    if f is None:
        return 'missing image', 400
    raw = f.read()
    load_model()
    imgs = frames.decode_frames(raw)
    if USE_ALIGN:
        feat = frames.build_frames(imgs, IMG_H, NUM_FRAMES, flow=ALIGN_FLOW).unsqueeze(0)  # (C,T,H,W)
    else:
        feat = frames.build_features(imgs, IMG_H, NUM_FRAMES, FRAME_MODE).unsqueeze(0)
    with torch.no_grad():
        log_probs = nn.functional.log_softmax(
            _model(feat.to(next(_model.parameters()).device)), dim=2)
        preds = log_probs.max(2)[1].permute(1, 0)  # [1, T]
    width_step = feat.size(-1) // 2
    return _converter.decode(preds[0, :width_step], torch.IntTensor([width_step]))


if __name__ == '__main__':
    print(f'识别服务已启动: http://localhost:{PORT}/recognize (输入 GIF)')
    app.run(host=HOST, port=PORT, threaded=True)