#!/usr/bin/env bash
# Install dependencies and build the UI. The trained model and demo captures are in the repository.
set -euo pipefail
cd "$(dirname "$0")"
# The CPU build of PyTorch is ~200 MB instead of several GB. On a GPU machine, install torch yourself first.
python3 -c "import torch" 2>/dev/null || pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q -r requirements.txt
(cd frontend && npm ci --no-audit --no-fund --loglevel=error && npm run build)
echo "Ready. Start with: python -m backend.main"
