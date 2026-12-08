FROM ghcr.io/astral-sh/uv:0.9.18 AS uv
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUTF8=1 PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python UV_PROJECT_ENVIRONMENT=/opt/clipflow-venv \
    PATH=/opt/clipflow-venv/bin:$PATH

COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates ffmpeg fonts-noto-cjk libgomp1 \
    && rm -rf /var/lib/apt/lists/*

FROM ubuntu:24.04 AS python-deps
ENV DEBIAN_FRONTEND=noninteractive UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/clipflow-venv
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN uv venv --python 3.14 /opt/clipflow-venv
RUN uv pip install --python /opt/clipflow-venv/bin/python --no-cache \
      --index-url https://download.pytorch.org/whl/cpu torch
RUN sed -E '/^(nvidia-|pytest==|ruff==)/d' /tmp/requirements.txt > /tmp/requirements-linux.txt \
    && uv pip install --python /opt/clipflow-venv/bin/python --no-cache -r /tmp/requirements-linux.txt

FROM runtime
COPY --from=python-deps /opt/ /opt/
WORKDIR /app
COPY foundation foundation
COPY workflows workflows
COPY clipflow clipflow
COPY pilot/scripts pilot/scripts
COPY products products
COPY config.yaml config.yaml
RUN python -c "from pathlib import Path; p = Path('config.yaml'); s = p.read_text(); p.write_text(s.replace('D:/work/1/', '/app/').replace('device: cuda', 'device: cpu').replace('compute_type: float16', 'compute_type: int8').replace('caption_font: Microsoft YaHei', 'caption_font: Noto Sans CJK SC'))"
