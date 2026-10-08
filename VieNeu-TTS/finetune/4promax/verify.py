"""Verify preserved legacy hashes, services and read-only Gradio review callbacks."""
import argparse
import json
import subprocess
import time
import urllib.request

from common import HOME, PROJECT, REPO, digest, write_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ui",action="store_true")
    args = ap.parse_args()
    baseline = json.loads((HOME/"legacy_checksums.json").read_text())
    changed = [path for path,expected in baseline.items() if digest(path) != expected]
    if changed:
        raise ValueError("Protected legacy files changed: " + str(changed))
    result = {"checked_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
              "legacy_hashes_unchanged":len(baseline),"protected_changes":changed,
              "services":subprocess.check_output(["supervisorctl","status","voice-ui","voice-4promax-ui"],text=True),
              "branch":subprocess.check_output(["git","-C",str(REPO),"branch","--show-current"],text=True).strip()}
    tests = subprocess.run(["/venv/main/bin/python",str(REPO/"finetune/4promax/test_contracts.py")],capture_output=True,text=True)
    if tests.returncode:
        raise ValueError("Contract tests failed: "+tests.stdout+tests.stderr)
    result["contract_tests"] = tests.stderr.strip()
    suites = sorted(p for p in (HOME/"evaluation").glob("suite-*.json") if not p.stem.endswith("-warnings"))
    result["baseline_suites"] = [{"file":str(p),"cases":len(json.loads(p.read_text())["comparisons"])} for p in suites]
    result["supervised_model_ready"] = (HOME/"active_model.json").exists()
    for port in (18080,18081):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/config",timeout=10) as response:
            config = json.load(response)
        result[str(port)] = {"gradio_version":config["version"],"components":len(config["components"])}
    if args.ui:
        from gradio_client import Client
        client = Client("http://127.0.0.1:18081",verbose=False)
        result["ui_status"] = client.predict(api_name="/status")
        filtered = client.predict("speaker_outlier_investigate",True,api_name="/choices")
        result["speaker_review_choices"] = len(filtered["choices"])
        values = client.predict(filtered["value"],api_name="/load_clip")
        result["clip_playback"] = bool(values[0])
        result["context_playback"] = bool(values[1])
        if not all((result["clip_playback"],result["context_playback"])):
            raise ValueError("Review playback callback returned no audio")
    write_json(HOME/"verification.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
