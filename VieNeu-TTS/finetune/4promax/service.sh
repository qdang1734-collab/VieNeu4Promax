#!/bin/bash
set -eo pipefail
. /opt/supervisor-scripts/utils/logging.sh
. /opt/supervisor-scripts/utils/environment.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export HF_HOME=/workspace/voice-project/hf_cache
cd /workspace/voice-project/VieNeu-TTS
exec /venv/main/bin/python -u finetune/4promax/ui.py
