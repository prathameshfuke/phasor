#!/usr/bin/env bash
# Install into .venv and build the UI. The trained model and demo captures are in the repository.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || pip install -q uv
[ -d .venv ] || uv venv -q --python 3.12 .venv
# Without an NVIDIA GPU, take the CPU build of PyTorch: about 200 MB instead of several GB.
command -v nvidia-smi >/dev/null || uv pip install -q torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -q -r requirements.txt
(cd frontend && npm ci --no-audit --no-fund --loglevel=error && npm run build)
echo "Ready. Start with: .venv/bin/python -m backend.main"
