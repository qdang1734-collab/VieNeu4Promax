"""Estimate serial job time from measured stage rates; never invent review ETA."""
import argparse
import json
import math


def number(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid nonnegative number: " + name)
    return value


def interval(value, name):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("Expected [low, high]: " + name)
    low, high = [number(v, name) for v in value]
    if low > high:
        raise ValueError("Reversed interval: " + name)
    return low, high


def estimate(job, profile):
    if profile.get("calibrated") is not True or not profile.get("benchmark_id"):
        raise ValueError("A measured, identified calibration profile is required")
    raw = number(job["unique_audio_seconds"], "unique_audio_seconds")
    usable = number(job["approved_audio_seconds"], "approved_audio_seconds")
    steps = number(job["planned_optimizer_steps"], "planned_optimizer_steps")
    if raw < 1800 or usable <= 0 or usable > raw or steps < 1 or int(steps) != steps:
        raise ValueError("Need >=30 minutes unique input, valid approved duration and integer steps")
    fractions = number(job.get("denoise_fraction", 1), "denoise_fraction")
    if fractions > 1:
        raise ValueError("denoise_fraction must be <=1")
    seconds = {"decode": raw, "clean": raw*fractions, "context_asr": raw,
               "clip_asr": usable, "qa": usable, "encode": usable}
    stages = {}
    for name, amount in seconds.items():
        rates = interval(profile["rtf"][name], name)
        stages[name] = [amount*r for r in rates]
    stages["train"] = [steps*r for r in interval(profile["seconds_per_optimizer_step"], "train")]
    for name in ("validation", "merge_eval_pack", "startup"):
        stages[name] = list(interval(profile["fixed_seconds"][name], name))
    stages["queue"] = list(interval(job.get("queue_seconds", [0, 0]), "queue"))
    machine = [sum(v[i] for v in stages.values()) for i in range(2)]
    human = job.get("human_review_seconds")
    customer = job.get("customer_response_seconds")
    rework = job.get("rework_seconds")
    order = None
    if all(v is not None for v in (human, customer, rework)):
        extra = [interval(v, name) for v, name in ((human,"human"),(customer,"customer"),(rework,"rework"))]
        order = [machine[i]+sum(v[i] for v in extra) for i in range(2)]
    return {"benchmark_id": profile["benchmark_id"], "hardware": profile.get("hardware"),
            "stage_seconds": stages, "machine_seconds": machine, "full_order_seconds": order,
            "full_order_eta_known": order is not None,
            "assumptions": ["serial stages on measured worker", "not a statistical percentile or quality guarantee",
                            "full order unknown unless review, customer response and rework ranges supplied"],
            "usable_minutes": usable/60, "needs_low_data_review": usable < 1800}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True)
    ap.add_argument("--profile", required=True)
    args = ap.parse_args()
    with open(args.job, encoding="utf-8") as stream:
        job = json.load(stream)
    with open(args.profile, encoding="utf-8") as stream:
        profile = json.load(stream)
    print(json.dumps(estimate(job, profile), ensure_ascii=False, indent=2))
