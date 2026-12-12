#!/usr/bin/env bash
# Fetch the generator weights once (network needed; the eval phase runs offline afterwards).
set -uo pipefail
export HF_HOME=/root/.cache/huggingface
unset HF_HUB_OFFLINE
PY=${PY:-python3}
"$PY" - <<'EOF'
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-3B-Instruct"]:
    p = snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    print("downloaded", m, "->", p)
EOF
echo "DOWNLOAD_DONE"
