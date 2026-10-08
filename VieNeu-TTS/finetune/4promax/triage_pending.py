"""Export actionable review evidence without approving or altering any clip."""
import collections
import csv
import json
from difflib import SequenceMatcher

from common import DATA, digest, write_json
from machine_data import tokens


def classify(row):
    check=row.get("recut_asr_check")
    if not check:
        return row.get("reason") or ";".join(row.get("reasons",[])) or "unknown"
    if tokens(row["text"]) == tokens(check["canonical_text"]):
        if check["min_word_probability"] < .20:
            return "exact_consensus_but_low_confidence_word_listen"
        if check["mean_word_probability"] < .90:
            return "exact_consensus_but_low_mean_confidence_listen"
        return "exact_consensus_legacy_disagreement_listen"
    return "source_recut_content_or_edges_disagree_listen"


def main():
    path=DATA/"pending_review.json"
    rows=json.loads(path.read_text())
    counts=collections.Counter(); hours=collections.Counter()
    exported=[]
    for row in rows:
        category=classify(row); counts[category]+=1
        hours[category]+=(row["end"]-row["start"])/3600
        check=row.get("recut_asr_check",{})
        left,right=tokens(row.get("text","")),tokens(check.get("canonical_text",""))
        differences=[{"source_words":left[a:b],"recut_words":right[c:d]}
            for kind,a,b,c,d in SequenceMatcher(None,left,right,autojunk=False).get_opcodes()
            if kind!="equal"] if check else []
        exported.append({"category":category,"source":row["source"],"start":row["start"],
            "end":row["end"],"audio_path":row.get("audio_path"),"source_text":row.get("text",""),
            "recut_text":check.get("canonical_text",""),"word_differences":differences,
            "recut_mean_probability":check.get("mean_word_probability"),
            "recut_min_probability":check.get("min_word_probability"),
            "recut_failure_details":row.get("recut_failure_details",[]),
            "human_clip_review":False,"decision":"pending"})
    result={"input_sha256":digest(path),"categories":dict(counts),"hours":dict(hours),
        "review_mode":"pending_listening_not_approval","rows":exported}
    write_json(DATA/"review_triage.json",result)
    with (DATA/"review_triage.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(["category","source","start","end","audio_path","source_text","recut_text","corrected_text","listener_note"])
        for row in exported:
            writer.writerow([row[k] for k in ["category","source","start","end","audio_path","source_text","recut_text"]]+["",""])
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
