#!/usr/bin/env bash
# Download the pre-quantized 3B AWQ checkpoint (2.1 GB) — no local quantization needed.
set -uo pipefail
export HF_HOME=/root/.cache/huggingface
unset HF_HUB_OFFLINE
PY=${PY:-python3}
"$PY" - <<'PYEOF'
from huggingface_hub import snapshot_download
p = snapshot_download("Qwen/Qwen2.5-3B-Instruct-AWQ",
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
print("DOWNLOADED", p)
PYEOF
echo "EXIT=$?"
