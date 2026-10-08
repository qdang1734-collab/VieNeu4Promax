#!/bin/bash
set -eo pipefail
. /opt/supervisor-scripts/utils/logging.sh
. /opt/supervisor-scripts/utils/environment.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export HF_HOME=/workspace/voice-project/hf_cache
export HF_HUB_OFFLINE=1
export VIENEU_4PROMAX_DATA_VERSION=full-v4
cd /workspace/voice-project/VieNeu-TTS
/venv/main/bin/python -u finetune/4promax/workflow.py --run full-v4-r32-acoustic --full-corpus 2>&1 | tee -a /workspace/voice-project/4promax/full-v4-workflow.log
