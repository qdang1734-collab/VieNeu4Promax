"""Advisory pYIN measurements; never shift pitch or flatten generated prosody."""
import numpy as np


def pitch_summary(wav,sr):
    import librosa
    import soxr
    x=np.asarray(wav,np.float32).reshape(-1)
    empty={"median_hz":None,"p10_hz":None,"p90_hz":None,"voiced_fraction":0.,"estimated_only":True}
    if len(x)/sr < .15 or not np.isfinite(x).all() or np.sqrt(np.mean(x*x)) < .002:
        return empty
    if sr != 16000: x=soxr.resample(x,sr,16000)
    f0,voiced,probability=librosa.pyin(x,sr=16000,fmin=50,fmax=500,frame_length=1024,
                                    hop_length=320,resolution=.2,n_thresholds=50)
    keep=voiced & np.isfinite(f0) & (probability>=.5)
    if np.count_nonzero(keep) < 8:
        return empty
    values=f0[keep]
    return {**contour(f0, voiced & np.isfinite(f0) & (probability>=.1)), "median_hz":float(np.median(values)),"p10_hz":float(np.quantile(values,.1)),
            "p90_hz":float(np.quantile(values,.9)),"voiced_fraction":float(np.mean(keep)),
            "estimated_only":True}


def mark_pitch_drift(chunks,threshold_semitones=3):
    medians=[r["pitch"]["median_hz"] for r in chunks if r.get("pitch",{}).get("median_hz")]
    reference=float(np.median(medians)) if medians else None
    for row in chunks:
        value=row.get("pitch",{}).get("median_hz")
        if reference and value:
            shift=float(12*np.log2(value/reference))
            row["pitch_shift_from_document_median_semitones"]=shift
            if len(medians)>1 and abs(shift)>threshold_semitones:
                row["warnings"].append("pitch_median_shift_listen_not_identity_proof")
    return {"document_median_hz":reference,"warning_threshold_semitones":threshold_semitones,
            "advisory_only":True,"audio_pitch_modified":False}


def contour(f0, keep):
    """Compare consecutive voiced windows, without bridging long pauses."""
    windows = []
    for i in range(0, len(f0), 12):
        values = f0[i:i+12][keep[i:i+12]]
        if len(values) >= 5:
            windows.append((i, float(np.median(values))))
    steps = [float(12*np.log2(b/a)) for (i,a),(j,b) in zip(windows, windows[1:])
             if j-i == 12]
    return dict(adjacent_windows=len(steps), window_hz=windows, rise_st=max([0.]+steps), fall_st=min([0.]+steps))


def describe_recordings(rows):
    from collections import Counter
    report = {}
    for source in sorted({r["source"] for r in rows}):
        group = [r for r in rows if r["source"] == source]
        medians = [r["quality"]["median_hz"] for r in group if r["quality"].get("median_hz")]
        ref = float(np.median(medians)) if medians else None
        counts = Counter()
        for row in group:
            q = row["quality"]
            hz = q.get("median_hz")
            tags = []
            if hz:
                shift = float(12*np.log2(hz/ref))
                q["offset_st"] = shift
                if not q.get("adjacent_windows"): tags.append("contour_uncertain")
                tags.append("low" if shift < -2 else "high" if shift > 2 else "middle")
                if q.get("rise_st",0) >= 3:
                    tags.append("rise")
                if q.get("fall_st",0) <= -3:
                    tags.append("fall")
                if max(abs(shift),q.get("rise_st",0),-q.get("fall_st",0)) >= 7:
                    tags.append("listen_pitch_jump")
            else:
                tags.append("pitch_uncertain")
            q["prosody"] = tags
            row["flags"].extend(t for t in tags if t not in row["flags"])
            counts.update(tags)
        report[source] = dict(reference_hz=ref, counts=dict(counts))
    return report
