"""Continue the isolated supervised workflow once approximate transcripts are screened."""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback

from common import DATA, DATA_VERSION, HOME, REPO, write_json


def stage(name,**values):
    write_json(HOME/"pipeline_status.json",{"stage":name,"data_version":DATA_VERSION,
               "updated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**values})


def run(script,*args):
    command=[sys.executable,"-u",str(REPO/"finetune/4promax"/script),*map(str,args)]
    print("RUN",command,flush=True)
    subprocess.run(command,check=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",default="auto-v1-r32-acoustic")
    ap.add_argument("--steps",type=int,default=120)
    ap.add_argument("--prepare-transcripts",action="store_true")
    ap.add_argument("--full-corpus",action="store_true")
    ap.add_argument("--recover-corpus",action="store_true")
    ap.add_argument("--init-adapter")
    ap.add_argument("--continuation",action="store_true")
    args=ap.parse_args()
    if args.recover_corpus and not args.full_corpus:
        raise ValueError("Recovery must use full-corpus training policy")
    if args.continuation and not args.init_adapter: raise ValueError("Continuation requires a trained parent adapter")
    if not DATA_VERSION:
        raise ValueError("Select an isolated approximate data version")
    run_dir=HOME/"runs"/args.run
    try:
        if args.full_corpus and not (DATA/"queue.json").exists():
            stage("full_transcript_repair",run=args.run,review_mode="automatic_approximate")
            run("recover_data.py" if args.recover_corpus else "full_data.py")
            if args.recover_corpus and not (DATA/"queue.json").exists():
                print("Recovery completed; data gate still closed. No training started.",flush=True)
                return
        if args.prepare_transcripts:
            stage("checking_transcripts",run=args.run)
            run("machine_data.py")
        if not (DATA/"release.json").exists():
            stage("encoding",run=args.run)
            run("prepare.py","--automatic-approximate","--build")
        if not (run_dir/"complete.json").exists():
            stage("training",run=args.run,review_mode="automatic_approximate")
            steps = args.steps
            if args.full_corpus:
                release=json.loads((DATA/"release.json").read_text())
                effective_rows=release["counts"]["train"]+2*release.get("emotion_train_clips",0)
                steps=math.ceil(effective_rows/8)*(2 if args.continuation else 4)
            arguments=["--run",args.run,"--target","all","--rank","32",
                       "--lr","0.00001" if args.continuation else ("0.00003" if args.full_corpus else "0.00005"),
                       "--steps",str(steps),"--batch-size","1","--grad-accum","8",
                       "--eval-every","100" if args.full_corpus else "10",
                       "--patience","5" if args.full_corpus else "4"]
            if args.full_corpus:
                arguments += ["--min-epochs","1" if args.continuation else "2","--emotion-repeat","3"]
            if args.init_adapter: arguments += ["--init-adapter",args.init_adapter]
            if run_dir.exists():
                checkpoints=sorted(run_dir.glob("checkpoint-*"),key=lambda p:int(p.name.split("-")[-1]))
                checkpoints=[p for p in checkpoints if (p/"training_state.pt").exists()]
                if not checkpoints:
                    raise ValueError("Interrupted run has no resumable checkpoint; choose a new run name")
                arguments += ["--resume",str(checkpoints[-1])]
            run("train.py",*arguments)
        package_path = run_dir/"package.json"
        if not package_path.exists() or not json.loads(package_path.read_text()).get("inference_verified"):
            stage("merging",run=args.run)
            run("package.py","--run",args.run)
        if not (run_dir/"heldout_metrics.json").exists():
            stage("heldout_evaluation",run=args.run)
            run("evaluate_heldout.py","--run",args.run)
        if not (run_dir/"ab_complete.json").exists():
            stage("ab_generation",run=args.run)
            arguments=["--seeds","42","--asr"]
            if args.full_corpus:
                arguments += ["--suite","evaluation_full.json"]
            run("evaluate_ab.py",*arguments)
            write_json(run_dir/"ab_complete.json",{"generated":True,"human_listening_pending":True})
        stage("ready_for_listening",run=args.run,supervised_training_completed=True,
              human_listening_pending=True,transcript_accuracy="approximate")
        if (HOME/"github/VieNeu4Promax/.git").is_dir():
            try:
                run("sync_github.py","--publish-model","--message",f"Publish completed supervised model {args.run}")
                write_json(HOME/"github_sync_status.json",{"synced":True,"run":args.run})
            except Exception as error:
                # A network/auth failure must not mislabel a completed training run.
                write_json(HOME/"github_sync_status.json",{"synced":False,"run":args.run,"error":str(error)})
                print("Model ready locally; GitHub synchronization needs retry:",error,flush=True)
    except Exception as error:
        report_path=DATA/"correction_report.json"
        if (isinstance(error,subprocess.CalledProcessError)
                and any(str(part).endswith("/full_data.py") for part in error.cmd)
                and report_path.exists()):
            report=json.loads(report_path.read_text())
            if report.get("blocks_done")==report.get("blocks_total") and not report.get("ready_for_encoding"):
                stage("needs_data_review",run=args.run,usable_hours=report["usable_hours"],
                      accepted_clips=report["accepted_clips"],pending_segments=report["pending_segments"],
                      reason="Full-corpus data coverage gate closed; no training started")
                print("Data processing completed; review required before training.",flush=True)
                return
        stage("failed",run=args.run,error=str(error)); traceback.print_exc(); raise


if __name__ == "__main__":
    main()
