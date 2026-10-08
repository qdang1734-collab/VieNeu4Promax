#!/bin/bash
set -eo pipefail
. /opt/supervisor-scripts/utils/logging.sh
. /opt/supervisor-scripts/utils/environment.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
export HF_HOME=/workspace/voice-project/hf_cache HF_HUB_OFFLINE=1
cd /workspace/voice-project/VieNeu-TTS
/venv/main/bin/python -u finetune/4promax/screen_pending.py 2>&1 | tee -a /workspace/voice-project/4promax/parallel-screening.log
