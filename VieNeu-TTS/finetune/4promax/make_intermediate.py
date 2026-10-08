"""Freeze screened full-v6 clips for the explicitly authorized intermediate run."""
import json
import shutil
from pathlib import Path

from common import DATA, DATA_VERSION, HOME, digest, write_json
from recover_data import accept


def main():
    if DATA_VERSION!="interim-v6": raise ValueError("Use isolated interim-v6")
    if (DATA/"queue.json").exists(): raise ValueError("Snapshot already exists; never replace it")
    source=HOME/"data_versions/full-v6"
    report=json.loads((source/"recovery_report.json").read_text())
    if report["diagnostic_only"]: raise ValueError("Cannot train a partial diagnostic")
    original=json.loads((source/"screened_candidates.json").read_text())
    if len(original)!=report["accepted_clips"]: raise ValueError("Candidate count changed")
    policy=json.loads((source/"screening_policy.json").read_text())
    policy.update(mode="automatic_approximate",release_scope="intermediate_screened_subset_not_full_8h",
        user_authorization="User approved training 4.20h screened subset while reviewing remainder; freeze this run then continue in a separate stage",
        parent_screened_candidates_sha256=digest(source/"screened_candidates.json"),
        parent_recovery_report_sha256=digest(source/"recovery_report.json"))
    policy["filters"]={**policy["filters"],"full_corpus_min_hours":6.0,
        "min_usable_corpus_hours":None,"intermediate_subset_explicitly_authorized":True}
    folder=DATA/"raw_audio"; folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for old in original:
        path=Path(old["audio_path"])
        if path.parent.resolve()!=(source/"raw_audio").resolve() or digest(path)!=old["audio_sha256"]:
            raise ValueError("Screened source audio changed")
        target=folder/old["file_name"]
        if not target.exists(): shutil.copyfile(path,target)
        if digest(target)!=old["audio_sha256"]: raise ValueError("Snapshot audio changed")
        rows.append({**old,"audio_path":str(target)})
    write_json(DATA/"screening_policy.json",policy)
    write_json(DATA/"decisions.json",{r["file_name"]:accept(r) for r in rows})
    write_json(DATA/"queue.json",rows)
    print(json.dumps({"clips":len(rows),"screened_hours":sum(r["duration"] for r in rows)/3600,
        "scope":"intermediate, not full eight-hour training","human_clip_review":False},indent=2))


if __name__=="__main__":
    main()
