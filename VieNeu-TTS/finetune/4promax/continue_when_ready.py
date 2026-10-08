"""Wait for screening, then gated warm-start training in a separate immutable run."""
import json
import subprocess
import sys
import time

from common import DATA, DATA_VERSION, HOME, REPO, write_json


def state(stage,**values):
    write_json(HOME/"continuation_status.json",{"stage":stage,"data_version":DATA_VERSION,
        "run":"continue-v1-r32-acoustic","updated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**values})


def main():
    if DATA_VERSION!="continue-v1": raise ValueError("Select continue-v1")
    try:
        while True:
            path=HOME/"screening_status.json"
            progress=json.loads(path.read_text()) if path.exists() else {}
            if progress.get("stage")=="ready_for_listener_review": break
            state("waiting_for_screening",screening=progress)
            time.sleep(20)
        if not (DATA/"queue.json").exists():
            state("checking_new_train_clips")
            subprocess.run([sys.executable,"-u",str(REPO/"finetune/4promax/build_continuation.py")],check=True)
        state("encoding_and_warm_starting",parent_run="interim-v6-r32-acoustic")
        parent=HOME/"runs/interim-v6-r32-acoustic/best_adapter"
        subprocess.run([sys.executable,"-u",str(REPO/"finetune/4promax/workflow.py"),
            "--run","continue-v1-r32-acoustic","--full-corpus","--continuation",
            "--init-adapter",str(parent)],check=True)
        state("workflow_completed_check_ab",human_listening_pending=True)
    except Exception as error:
        state("stopped_for_review_or_error",error=str(error))
        raise


if __name__=="__main__":
    main()
