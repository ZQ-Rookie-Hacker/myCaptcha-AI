# VPCR 视觉暂留验证码识别服务
# 构建:在 src/VPCR/ 目录下执行  docker build -t vpcr-recognize .
FROM python:3.11-slim

# 推理用 CPU 版 PyTorch(与训练版本 2.6.0 对齐,权重兼容)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.6.0,<2.7"

WORKDIR /app

# 先装依赖再复制代码,利用 Docker 层缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 仅复制运行必需文件(train/predict/dataset/权重均不进镜像)
COPY app.py model.py frames.py utils.py ./

# 非 root 运行,降低容器权限
RUN useradd -m appuser
USER appuser

EXPOSE 10801

# 权重通过 docker-compose 卷挂载,镜像内不打包
CMD ["python", "app.py"]
