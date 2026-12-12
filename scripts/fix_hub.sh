#!/usr/bin/env bash
set -uo pipefail
export PATH=/root/.local/bin:$PATH
uv pip install --python <portfolio-venv>/bin/python \
  --index-url https://mirrors.aliyun.com/pypi/simple "huggingface-hub==0.36.2" 2>&1 | tail -3
echo "EXIT=$?"
