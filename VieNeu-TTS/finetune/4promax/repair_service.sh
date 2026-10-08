#!/bin/bash
set -eo pipefail
. /opt/supervisor-scripts/utils/logging.sh
. /opt/supervisor-scripts/utils/environment.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
export HF_HOME=/workspace/voice-project/hf_cache HF_HUB_OFFLINE=1
export VIENEU_4PROMAX_DATA_VERSION=repair-v3-train
cd /workspace/voice-project/VieNeu-TTS
{
  /venv/main/bin/python -u finetune/4promax/repair_remaining.py
  /venv/main/bin/python -u finetune/4promax/build_continuation.py
  /venv/main/bin/python -u finetune/4promax/workflow.py --run repair-v3-r32-acoustic --full-corpus --continuation --init-adapter /workspace/voice-project/4promax/runs/continue-v1-r32-acoustic/best_adapter
} 2>&1 | tee -a /workspace/voice-project/4promax/repair-v3-workflow.log
