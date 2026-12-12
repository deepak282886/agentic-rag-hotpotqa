#!/usr/bin/env bash
set -uo pipefail
export PATH=/root/.local/bin:$PATH
uv pip install --python "${PY:-python3}" \
  --index-url https://mirrors.aliyun.com/pypi/simple gradio==6.33.0
echo "EXIT=$?"
