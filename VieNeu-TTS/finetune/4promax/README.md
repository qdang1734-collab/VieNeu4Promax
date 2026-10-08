# VieNeu 4Promax

Supervised single-speaker fine-tuning. Training requires a hash-bound release
from human review or the explicitly authorized approximate screening mode.
All generated artifacts live in `/workspace/voice-project/4promax`.
The legacy model, adapter, UI and service must remain unchanged.

## Approximate transcript training authorized by the user

The user subsequently requested approximate transcript repair using the
Mushoku Tensei / Thất Nghiệp Chuyển Sinh context and actual training after
repair. `VIENEU_4PROMAX_DATA_VERSION=auto-v1` selects a NEW dataset directory,
`4promax/data_versions/auto-v1`; the original human review queue is preserved.
This mode is explicitly `automatic_approximate`, never reported as human
listening approval or transcript ground truth. `screening_policy.json` records
the authorization, aliases, filtering rules and limits.

`machine_data.py` saves proposed corrections for all original transcripts,
then checks conservative 3-12s candidates with fresh large-v3 GPU ASR,
word confidence, first/final word agreement and audio/source-boundary checks.
Low speaker-similarity candidates get a wider source-context embedding
investigation. Unresolved candidates remain outside this training release,
with reasons retained. Source interval overlap is resolved before encoding.
All source-block split guards and the requirement for both recordings remain.
The initial release contains 232 clips (20.92 minutes): 79 from the first
recording and 153 from the second. It proposes repairs for all 6,007 texts,
with 144 edited, but trains only the screened subset. Train/validation/held-out
counts are 152/36/44. The automatic policy fixes validation blocks 7/8 and
held-out blocks 6/9 modulo 10 before any optimization, with 20-second guards.
The original human-review policy remains unchanged. This is a pilot, not a
claim that all eight hours are accurately transcribed or ready for training.

```bash
export VIENEU_4PROMAX_DATA_VERSION=auto-v1
python machine_data.py
python prepare.py --automatic-approximate --build
python workflow.py --run auto-v1-r32-acoustic --steps 120
```

The initial acoustic experiment uses rank 32 on backbone + acoustic linear
modules, LR 5e-5, batch 1, accumulation 8, validation every 10 steps and
early stopping after four non-improving evaluations. It measures actual peak
VRAM and saves optimizer/scheduler/RNG checkpoints. `voice-4promax-train`
supervises encoding, training, merge, held-out evaluation and fixed A/B
generation. Its current stage is in `4promax/pipeline_status.json` and logs
are in `4promax/workflow.log`. Old `voice-ui` is not restarted.
Run `auto-v1-r32-acoustic` completed 120 optimization steps; best validation
loss fell from 5.19474 to 4.75385. Peak PyTorch CUDA allocation was 1.105 GiB.
The merged model passed real inference, frozen held-out evaluation (44 clips,
loss 4.73549) and generation of six fixed A/B pairs at seed 42. It is available
in the separate UI for listening; human A/B acceptance remains pending.
Only 152 clips / 13.51 minutes are optimization data; the remainder of the
20.92-minute screened release belongs to validation and held-out.

## Current data findings

### Intermediate training and parallel review

Full-v4 completed all 53 source blocks but the full-corpus coverage gate
closed at 3.27 screened hours. Targeted full-v6 recovery added 720 clips,
bringing the total to 1,947 clips / 4.20 hours. The user explicitly authorized
an intermediate run on this subset while continuing screening, not a false
claim of full eight-hour training. `interim-v6` freezes the screened subset;
its split counts are 1,612 train, 186 validation, 149 held-out.

`voice-4promax-intermediate` encodes then trains the isolated run, with its
own checkpoints, best adapter, merge and A/B. `voice-4promax-screening`
concurrently proposes corrections for pending clips using clip/context ASR
and audio checks. These proposals do not modify the frozen training data or
constitute listening approval. New data belongs to a later snapshot and run;
optimizer resume remains valid only for an unchanged release fingerprint.

The intermediate run completed 848 steps / four passes. Its best validation
loss is 4.57716 (base 5.36606), and the merged model passed inference before
activation. The Vietnamese UI opens on `Đọc thử`, with a direct new-model
generation button, playback and WAV download. The button checks the active
run identity to avoid presenting the old pilot as the newly trained model.
Held-out/A/B evaluation and concurrent screening remain separate jobs.

```bash
tail -n 30 -f /workspace/voice-project/4promax/interim-v6-workflow.log
tail -n 30 -f /workspace/voice-project/4promax/parallel-screening.log
watch -n 5 cat /workspace/voice-project/4promax/pipeline_status.json
watch -n 5 cat /workspace/voice-project/4promax/screening_status.json
```

Use the separate UI's `Full transcript review` tab to listen and save exact
transcripts and natural intervals. Listener decisions are stored separately
at `data_versions/full-v6/listener_reviews.json`, with interval/audio-bound
fingerprints, four confirmations, reviewer and rationale. They are not
silently inserted into an active training run. Stop only the new workers
to suspend computation; never stop or restart legacy `voice-ui`.

Both recordings are already represented: 2,277 clips / 3.078 hours from
`3tieng13p_vocals.flac`, 3,730 clips / 5.159 hours from
`5tieng27p_vocals.flac`. Original recordings contain 3.229 and 5.464 hours.
All 6,007 manifest clips are readable and 2.00-14.08 seconds long.
The legacy parquet contains 5,519 rows, with 488 existing held-out clips.
Parquet contributions: 2,119 rows from the first recording and 3,400 from
the second. No parquet transcript mismatch, held-out inclusion, or 16-codebook
frame-shape error was found. The most common final codebook-0 value is 993
in 1,020/5,519 rows (~18.5%), below the shared-tail artifact gate; this alone
does not establish that generated endings are clean.
All 6,007 have diagnostic speaker embeddings after the audit.

Initial review flags: 70 speaker outliers (robust median cosine threshold
0.7513), 400 lower-confidence ASR clips, 62 unfinished transcripts,
2,755 clips overlapping another source interval, 4,347 potentially active
end edges and 2,040 potentially active start edges. Flags are deliberately
conservative: active edge energy does not prove clipping, and source overlap
can be caused by 100/120ms padding. Speaker outliers are NOT auto-rejected.
Listen to clip and wider source context, then record the investigation.
Noise, music, reverberation and identity still need listening confirmation.
`rejected.json` contains zero records, but the old preparation code silently
skips several classes of clips; zero records does not mean zero exclusions.

The legacy metadata parser discards content after the second `|`. The new
two-column reader preserves all text after the first delimiter; encoding
uses reviewed JSON directly. Existing metadata has no mismatch with manifest.
No ASR transcript has been promoted to ground truth. `review_100.csv` is
preserved and its empty decisions are not imported as approvals.

## Layout and review gate

Code: `VieNeu-TTS/finetune/4promax/` on branch `vieneu-4promax`.
Artifacts: `4promax/data`, `4promax/runs/<run>`, `4promax/evaluation`,
`4promax/review_context`, `4promax/requests`.

Run with `/venv/main/bin/python` from this directory:

```bash
python audit.py --complete-embeddings
python prepare.py
python test_contracts.py
```

The independent UI provides clip playback, source context, transcript edits,
four explicit review checks, reviewer and rationale. Approve only after
confirming exact words/punctuation, same speaker, clean audio and natural
sentence/idea boundaries. Reject or keep pending when uncertain. Every
decision is bound to source interval, original transcript and audio SHA256.
Low speaker similarity requires investigation and a written decision; it
never causes automatic identity rejection. A recut proposal writes new audio
under 4promax and must be listened to and reviewed anew. The original remains
intact and is marked superseded in the NEW decision file only.

Ten-minute source blocks are fixed before filtering: block 8 modulo 10 is
validation, block 9 is held-out, other blocks are training. A 20-second guard
at each block edge excludes adjacent/crossing sentences. All duplicate texts
are excluded, and overlapping approved intervals block dataset preparation.
Each split requires approved examples from BOTH recordings. Minimum gate:
100 train, 20 validation, 20 held-out clips. These minimums are engineering
checks, not a claim that the resulting corpus is sufficient for best quality.

```bash
python prepare.py --build
python train.py --run pilot-r32 --rank 32 --target backbone --steps 100
python train.py --run acoustic-r32 --rank 32 --target all --lr 0.00003 --steps 100
```

These commands must not run until review passes. Encoding rebuilds phonemes,
16 MOSS codec labels and 192-dimensional x-vectors from APPROVED audio/text;
MOSS is the audio tokenizer, never the TTS model. No old parquet is silently
reused for supervised training. A shared final codebook-0 frame triggers a
hard stop for the encoder-pad artifact (issue #198). Releases are hash-bound
and frozen; use a new dataset version for subsequent corrections.

## Architecture and training

The pinned checkpoint has a 12-layer semantic backbone, hidden size 768,
and a ONE-layer local acoustic decoder with 16 codebooks. The legacy root
config says two local layers, but the checkpoint's `update/config.json`
and stored tensor names prove one. Do not use the root config to estimate
training scope. The pinned official base revision is
`61b85e3d937fbbacb387714180e8182823512523`, read locally rather than resolving
the latest Hub version. `architecture_probe.json` records its SHA256 and
all matched tensor shapes without allocating a GPU model or training.
Rank 32 adapts 84 backbone linear modules / 6,389,760 parameters; `all`
adds five acoustic modules for 6,807,552 parameters. Rank 64 doubles those
adapter counts (12,779,520 / 13,615,104). The RTX
4060 Ti has 16,380 MiB, with approximately 1,040 MiB occupied initially.
Start with rank-32 attention/MLP LoRA, alpha 64, dropout .05, batch 1,
accumulation 16, BF16 compute, FP32 trainable/master weights and non-reentrant
gradient checkpointing. Compare against rank-32 `target=all` at lower LR
on the same reviewed split, steps, seed and fixed A/B suite. `all` also adapts
the acoustic attention and feed-forward projections, so it can improve
fine acoustic detail but has more capacity, activation cost and overfit risk.
Rank 64 is an explicit later experiment, not the default. Keep xvec projection,
embeddings and full heads frozen initially; unfreezing them adds optimizer
memory and risks identity/content drift without evidence of a bottleneck.

Pilot reports peak CUDA allocation, actual trainable
parameter count and matched module names. Reduce batch/sequence budget or
scope on OOM; never truncate supervised EOS/audio targets. Loader-dropped
approved rows cause an error before optimization. Fit configuration based
on this measurement, not on GPU capacity alone. Do not stop the legacy UI.

The new trainer logs train/validation total, text/audio loss and codebook-0
accuracy; it selects best adapter by explicit validation loss, saves periodic
adapters plus optimizer/scheduler/RNG/epoch/data offset and stops after
repeated non-improvement. Resume with the identical configuration plus
`--resume /workspace/voice-project/4promax/runs/<run>/checkpoint-<step>`.
Compare train and validation curves for overfit; use held-out ONLY after
selection. Checkpoints are trusted local files, not untrusted downloads.

```bash
python package.py --run <chosen-run>
python evaluate_heldout.py --run <chosen-run>
python evaluate_ab.py --seeds 42 43 44 --asr
```

Packaging refuses an incomplete run, changed review release, an unrelated
or incomplete merged folder, or a step-zero best adapter. A completed merge
can resume enrollment/smoke testing only when its identity and weight hash match.
It merges BEST validation adapter, enrolls an accepted training clip through
the existing VieNeu speaker encoder without reference codes, and runs a real
inference smoke test before updating `4promax/active_model.json`. Enrollment
is packaging AFTER supervised training; it is not a substitute for training.

## Inference and A/B

The new inference wrapper uses the existing VieNeu sentence/clause splitter,
phonemizer and generation engine. The source chunk plan preserves every
punctuation mark and word, with an invariant that fails if the splitter
changes the source. Shared train/inference phonemization calls the existing
SDK with `punc_norm=False` for ordinary text, preserving short question and
exclamation endings instead of forcing periods. Tests verify `Thật sao?`
and `Tuyệt quá!`. SDK phonemization still maps unsupported punctuation
(for example colon to comma); saved phones expose this limitation. Explicit
nonverbal cues keep the SDK's specialized mapping, including its final
punctuation policy. The wrapper feeds prepared phones into VieNeu's existing
generation engine, preserving frame/babble guards and using the fused engine
where available. Better audible question/emotion prosody still needs A/B.
It records original text, original chunks, phones, order, gap
types, sampling, seed and model hash. Each chunk and the joined output are
saved. Joins preserve all speech samples and soften only quiet 3ms margins;
there is no voiced crossfade or artificial stretch of final syllables.
Frame-cap, active-tail, silence and unusual duration flags require listening.
ASR checks also flag mismatched final words, inserted/deleted words and
extra repeated three-token sequences, even when overall similarity looks
high. `score_saved_asr.py --suite <suite.json>` rechecks saved ASR transcripts
and writes a warning summary without regenerating audio or changing seeds.
Optional CPU ASR records token-alignment similarity as a warning (not WER).
It reads WAV with SoundFile and resamples to 16kHz directly, avoiding a
PyAV/faster-whisper decoder API mismatch in the existing environment.
ASR is not the final judge
of omissions, repeats or extra sounds, especially names and numerals.
The SDK has its own normalization/frame-cap/babble handling; inspect saved
chunks and effective caps for any suspected truncation.

`evaluation.json` fixes six cases: endings, short EOS, proper names,
emotion/exclamation, numbers, and multi-paragraph long clauses. Add exact
user-reported failing text as additional fixed cases when available.
Generate at multiple fixed seeds (42, 43, 44), compare identical settings,
then tune inference separately only after measuring model changes.
The independent UI randomizes A/B labels, saves the mapping and scores for
voice similarity/naturalness, plus omission/repetition/extra-sound/join notes.
The legacy control here is the OLD model through the new shared inference
wrapper, so both models get identical processing. The old Gradio service
remains available for its original behavior. UI starts without loading TTS;
each generation uses a child process that releases GPU state on exit.

## Service and rollback

New supervisor name: `voice-4promax-ui`, internal bind `127.0.0.1:18081`.
The old `voice-ui` remains on `127.0.0.1:18080`. No legacy restart is needed.
Access privately through SSH port forwarding, without changing Caddy:

```bash
ssh -p 44121 -L 18081:127.0.0.1:18081 root@87.205.21.33
```

Then open `http://localhost:18081`. Ports 10100 and 10200 were free in the
capabilities manifest, but no new public endpoint is exposed by this change.
Stop only `voice-4promax-ui` to retire the new UI. Remove/change only
`4promax/active_model.json` to select a previous 4Promax run. Keep using the
old UI/model directly; no model swap is performed. `legacy_checksums.json`
and `legacy_uncommitted.patch` preserve baseline evidence for old model,
adapter, UI and the three pre-existing repo changes. Do not reset or delete
them. Workspace is NOT backed by a persistent Vast volume on this instance;
the local baseline is rollback evidence, not an off-instance disaster backup.
To stop new computation, use `supervisorctl stop voice-4promax-train` only.
The fixed A/B compares the actual legacy model, which may already have seen
some new held-out source material during its own previous training. Therefore
it is a practical model comparison, not an unbiased held-out comparison of
both training histories. The new run's own splits remain isolated.
