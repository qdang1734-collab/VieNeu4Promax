"""Build a versioned listening queue from local recordings. Never starts training."""
import argparse
import collections
import json
import math
import subprocess
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from pitch import pitch_summary, describe_recordings
from common import DATA, DATA_VERSION, digest, fingerprint, write_json

NAMES = ('3tieng13p.mp3', '5tieng27p.mp3', '5tieng34p.mp3')


def assess(x, sr):
    if not np.isfinite(x).all() or len(x) < sr:
        raise ValueError("Invalid audio")
    hop = sr // 50
    frames = x[:len(x)//hop*hop].reshape(-1, hop)
    levels = 10*np.log10(np.mean(frames**2, axis=1)+1e-12)
    floor, speech = np.percentile(levels, [10, 90])
    peak = float(np.max(np.abs(x)))
    flags = []
    if speech-floor < 12:
        flags.append("check_music_noise_or_continuous_speech")
    if max(levels[0], levels[-1]) > speech-8:
        flags.append("check_cut_boundary")
    errors = []
    if speech < -45 or np.mean(abs(x) >= .999) > .005:
        errors.append("silence_or_clipping")
    # A single conservative gain for each utterance, no compression or time warp.
    gain = min(6., -20.-speech, -2.-20*math.log10(max(peak, 1e-8)))
    return dict(floor_db=float(floor), speech_db=float(speech),
                contrast_db=float(speech-floor), gain_db=float(gain)), flags, errors


def speech_range(x,sr):
    # Ignore silent frames when checking changes in volume within an utterance.
    hop = sr//10
    db = 10*np.log10(np.mean(x[:len(x)//hop*hop].reshape(-1,hop)**2,axis=1)+1e-12)
    active = db[db > max(-55,np.percentile(db,90)-25)]
    return np.ptp(np.percentile(active,[10,90])) if len(active) else 0.


def segments(path, args, model):
    if args.transcripts:
        for line in (args.transcripts / (path.stem+'.jsonl')).read_text('utf-8-sig').splitlines():
            if line.strip():
                yield json.loads(line)
    else:
        # Decode bounded windows. Only accept segments centered in the core.
        with sf.SoundFile(path) as f:
            from math import gcd
            from scipy.signal import resample_poly
            sr = f.samplerate
            g = gcd(sr, 16000)
            for pos in range(0, len(f), 90*sr):
                start = max(0, pos-3*sr)
                f.seek(start)
                x = f.read(pos-start+93*sr, dtype='float32', always_2d=True).mean(1)
                for s in model.transcribe(resample_poly(x,16000//g,sr//g),
                                          language='vi', condition_on_previous_text=False)[0]:
                    mid = start+(s.start+s.end)*sr/2
                    if pos <= mid < pos+90*sr:
                        yield dict(start=start/sr+s.start, end=start/sr+s.end, text=s.text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--sources', nargs='+', choices=NAMES, default=NAMES)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--transcripts', type=Path)
    group.add_argument('--local-asr', type=Path)
    args = ap.parse_args()
    if not DATA_VERSION or DATA.exists():
        ap.error('Choose an unused VIENEU_4PROMAX_DATA_VERSION')
    files = [(args.folder/n).resolve(strict=True) for n in dict.fromkeys(args.sources)]
    model = None
    if args.local_asr:
        from faster_whisper import WhisperModel
        model = WhisperModel(str(args.local_asr.resolve(strict=True)), local_files_only=True,
                             device='cpu', compute_type='int8')
    dest = DATA/'raw_audio'
    dest.mkdir(parents=True)
    decoded = {}
    for original in files:
        path = DATA/(original.stem + ".flac")
        subprocess.run(["ffmpeg","-nostdin","-v","error","-n","-i",str(original),
                        "-map","0:a:0","-vn","-ac","1","-ar","24000","-c:a","flac",str(path)],
                       check=True)
        decoded[original.name] = str(path)
    write_json(DATA/'recordings.json', decoded)
    queue, report = [], {}
    for p in files:
        stats = collections.Counter()
        levels = []
        with sf.SoundFile(decoded[p.name]) as f:
            sr = f.samplerate
            last = 0
            for i, seg in enumerate(segments(Path(decoded[p.name]),args,model)):
                a,b = float(seg['start']),float(seg['end'])
                text = seg['text'].strip()
                if not (last <= a < b <= len(f)/sr and 1 <= b-a <= 20 and text):
                    stats['invalid_or_overlap'] += 1
                    continue
                last = b
                f.seek(round(a*sr))
                x = f.read(round(b*sr)-round(a*sr),dtype='float32',always_2d=True).mean(1)
                q, flags, errors = assess(x,sr)
                if errors:
                    stats['rejected'] += 1
                    continue
                q.update(pitch_summary(x,sr))
                q["level_range_db"] = float(speech_range(x,sr))
                if q["level_range_db"] > 15:
                    flags.append("check_level_change")
                if re.search(r'[A-Z][a-z]+',text):
                    flags.append('check_names_and_english')
                path = dest/f'{p.stem}_{i:06}.wav'
                sf.write(path,x*10**(q['gain_db']/20),sr,subtype='PCM_24')
                row = dict(file_name=path.name,audio_path=str(path),source=p.name,
                           start=a,end=b,duration=b-a,text=text,quality=q,
                           sample_rate=sr,channels=1,audio_sha256=digest(path),
                           flags=flags,hard_errors=[],review_status='pending')
                row['fingerprint'] = fingerprint(row)
                queue.append(row)
                stats.update(flags)
                stats['pending'] += 1
                levels.append(q['contrast_db'])
        report[p.name] = dict(stats, median_contrast_db=float(np.median(levels)) if levels else None)
    write_json(DATA/'pitch_report.json',describe_recordings(queue))
    write_json(DATA/'source_report.json',report)
    write_json(DATA/'queue.json',queue)
    print(report)


if __name__ == '__main__':
    main()
