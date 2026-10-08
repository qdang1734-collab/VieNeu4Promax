"""Recompute warning checks from saved ASR text; never changes generated audio."""
import argparse
import json
from pathlib import Path

from common import HOME, write_json
from inference import asr_signals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite",required=True)
    args = ap.parse_args()
    path = Path(args.suite).resolve()
    if path.parent != (HOME/"evaluation").resolve():
        raise ValueError("Suite must be in the isolated evaluation folder")
    suite = json.loads(path.read_text())
    results = []
    for comparison in suite["comparisons"]:
        for output in comparison["outputs"]:
            generation = Path(output["generation"]).resolve()
            if not generation.is_relative_to((HOME/"evaluation").resolve()):
                raise ValueError("Generation record outside isolated evaluation folder")
            record = json.loads(generation.read_text())
            for row in record["chunks"]:
                if "asr_text" not in row:
                    continue
                signals = asr_signals(row["text"],row["asr_text"])
                row["asr_token_similarity_warning_only"] = signals["similarity"]
                row["asr_alignment_warning_only"] = signals["alignment"]
                row["warnings"] = [w for w in row["warnings"] if not w.startswith("asr_")] + signals["warnings"]
            record["asr_check_revision"] = 2
            write_json(generation,record)
            results.append({"case":comparison["case"],"variant":output["variant"],"generation":str(generation),
                            "chunks":len(record["chunks"]),
                            "flagged_chunks":sum(bool(r["warnings"]) for r in record["chunks"]),
                            "warnings":[{"index":r["index"],"flags":r["warnings"]} for r in record["chunks"] if r["warnings"]]})
    report = path.with_name(path.stem+"-warnings.json")
    write_json(report,{"asr_is_warning_only":True,"audio_unchanged":True,"results":results})
    print(json.dumps({"report":str(report),"results":results},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
