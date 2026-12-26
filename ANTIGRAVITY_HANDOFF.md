# Antigravity -> Codex Handoff Report (`VieNeu4Promax`)

This document hands off the local working-tree upgrade of `F:\YT_ReZero\VieNeu4Promax` for Google Colab T4 training compatibility, multi-MP3 Vietnamese voice cloning data preparation, prosody/pronunciation/pause improvements, notebook-native review UI, and Colab T4 notebook workflow.

**All hard constraints were strictly observed:** no real training/fine-tuning was executed, no `git commit` or `git push` was performed, no packages/software/models were installed or downloaded, Google Drive was never mounted/connected, no Gradio `share=True` or public tunnel was opened, no clips were auto-approved, existing V4 merged models in `4promax/runs/` were left untouched, and all temp directories stayed on drive `F:` and were cleaned up.

---

## 1. Base Commit & Git State

- **Branch:** `codex/voice-review-v4`
- **Base Commit:** `8622c00` (`Prepare multi-recording V4 review queues and track natural pitch and level changes`)
- **Commits added:** `0` (all changes remain local in the working tree for Codex review)
- **Git hygiene:** Verified `0` violations (zero audio/WAV/MP3/FLAC/parquet/pt/safetensors/onnx/zip/cache/checkpoint/decisions/queue/personal-data files in `git status --porcelain`).

---

## 2. Modified & New File List (43 Files Total)

### Modified Tracked Files (26 files: `+8,131 / -1,074` lines)

| File | Diff | Area |
|---|---:|---|
| `VieNeu-TTS/finetune/4promax/train.py` | `902 +-` | Colab T4 precision (`auto/fp16/bf16/fp32`), FP16 GradScaler & overflow guard, atomic checkpoint/resume, Drive backup, train-only sampler, strict release/dict/base locks |
| `VieNeu-TTS/finetune/train_lora.py` | `424 +-` | Consistent T4 precision, GradScaler/overflow safety, atomic checkpoint/resume, `--base-revision` forwarding, Drive backup, train-only sampler |
| `VieNeu-TTS/finetune/merge_lora.py` | `67 +-` | FP32 merge + `--precision` export dtype + `--base-revision` forwarding |
| `VieNeu-TTS/finetune/4promax/package.py` | `161 +-` | `--precision`, `--device`, `--pronunciation-dict`; forwards precision to `merge_lora.py` & records metadata |
| `VieNeu-TTS/finetune/4promax/evaluate_heldout.py` | `62 +-` | Replaced hardcoded `bfloat16` with `--precision auto|fp16|bf16|fp32`, `--device`, `--pronunciation-dict` |
| `VieNeu-TTS/finetune/vieneu_lora/utils.py` | `1118 +-` | Native BF16 check, `resolve_precision`, `FP16StepGuard`, atomic verified checkpointing, `--resume latest`, compatibility validation, `backup_checkpoint_to_drive`, RNG capture/restore |
| `VieNeu-TTS/finetune/vieneu_lora/data.py` | `397 +-` | Train-only `BoundedWeightedSampler` (repeat-capped, deterministic, resumable; val/heldout untouched) |
| `VieNeu-TTS/finetune/vieneu_lora/lora.py` | `30 +-` | FP32 master/trainable LoRA weight enforcement + atomic `export_merged` dtype handling |
| `VieNeu-TTS/finetune/vieneu_lora/model.py` | `15 +-` | Explicit FP32 `autocast(enabled=False)` for cross-entropy loss & weighting |
| `VieNeu-TTS/finetune/vieneu_lora/__init__.py` | `58 +-` | Exports new precision, FP16 guard, checkpoint, and sampler APIs |
| `VieNeu-TTS/src/vieneu/_v3_turbo_engine/hub_load_v3_turbo.py` | `59 +-` | Fixed `_apply_dtype` ignoring `torch.float16` & non-Ampere `bfloat16` default; added `_cuda_native_bf16_supported` & `revision` forwarding |
| `VieNeu-TTS/src/vieneu/_v3_turbo_engine/inference_v3_turbo.py` | `26 +-` | Fixed PyTorch 2.x emulated-BF16 trap (`including_emulation=False`) & explicit unsupported `bfloat16` error |
| `VieNeu-TTS/src/vieneu/_v3_turbo_engine/modeling_v3_turbo.py` | `10 +-` | `q_norm`/`k_norm` `.to(v.dtype)` & `cached_step` bias dtype alignment for FP16 mixed precision |
| `VieNeu-TTS/src/vieneu/v3turbo.py` | `2 +-` | Dtype documentation comment sync |
| `VieNeu-TTS/finetune/4promax/common.py` | `158 +-` | `digest_bytes`, `digest_json`, `normalize_text_key`, `compute_dataset_fingerprint`, `pronunciation_dict_info`, optional `data_dir` on `audio_path` & `recording_paths` |
| `VieNeu-TTS/finetune/4promax/import_recordings.py` | `1149 +-` | Multi-source (1/2/3+ mixed-SR) bounded streaming ingest, resumable `ingest_state.json`, overlapping-ASR reconciliation, cross-source duplicate detection, GPU ASR / external JSONL |
| `VieNeu-TTS/finetune/4promax/prepare.py` | `535 +-` | Cross-split anti-leakage (text/SHA/duplicate/scene/block/acoustic), `dataset_fingerprint` + `pronunciation_dict_fingerprint`, TRAIN-only multi-anchor (`build_train_anchor_for_selected`) |
| `VieNeu-TTS/finetune/4promax/recut.py` | `173 +-` | Soundfile-optional recut via `audio_diagnostics`, full measured/estimated diagnostics + acoustic fingerprint, never self-approves |
| `VieNeu-TTS/finetune/4promax/audit.py` | `169 +-` | Lazy `soundfile`/`pyarrow` imports in `main()`, full audio diagnostics & `speaker_uncertain` flag |
| `VieNeu-TTS/finetune/4promax/conditioning.py` | `28 +-` | Enforces `source_split == "train"`, `anchor_splits`, optional `speaker_anchor_fingerprint` & `data_dir` |
| `VieNeu-TTS/finetune/4promax/pitch.py` | `1314 +-` | Full Section 9 F0/contour/slope/jump/rate/pause/energy metrics, 8-factor taxonomy, 16 review-required suggested tags, NumPy YIN fallback, distribution report, train-only sampler weights |
| `VieNeu-TTS/finetune/4promax/text_pipeline.py` | `842 +-` | 4-stage text pipeline (`display -> spoken -> normalized -> phonemes`), content-SHA-256 cached dict loading, multi-candidate comparison, forbidden `Al`/blind-`r` validation |
| `VieNeu-TTS/finetune/4promax/inference.py` | `846 +-` | `v5_natural` vs `v4_legacy` profiles, `PauseConfig`, silence-aware `join_chunks` preserving endings, pre-infer `phones_pre_infer.jsonl`, T4/CPU-safe device/dtype |
| `VieNeu-TTS/src/vieneu_utils/core_utils.py` | `387 +-` | Meaning-based & name/English-phrase-preserving splitting (`_protected_cut_indices`, `classify_gap_detailed`), `measure_join_silence` |
| `VieNeu-TTS/src/vieneu_utils/phonemize_text.py` | `128 +-` | Lazy `sea_g2p` guard (`SEA_G2P_AVAILABLE`), `normalize_text_stage`, `phonemize_normalized_stage`, protected-phrase forwarding |
| `VieNeu-TTS/finetune/4promax/ui.py` | `145 +-` | Hardened `DEFAULT_SHARE=False`, `launch_kwargs()` blocks `share=True`, AAC-in-MP3 context fallback, aligned filters/metadata/preview, optional `gradio`/`soundfile` |

### New Files (17 files)

- **Audio Ingest / Diagnostics / Speaker / ASR (`VieNeu-TTS/finetune/4promax/`):**
  - `audio_diagnostics.py`
  - `source_cleaning.py`
  - `speaker_verify.py`
  - `asr_engine.py`
- **Pronunciation & Colab Review UI (`VieNeu-TTS/finetune/4promax/`):**
  - `pronunciation_dict.json`
  - `colab_review.py`
- **Tests (`VieNeu-TTS/finetune/4promax/`):**
  - `test_t4_training.py`
  - `test_audio_ingest.py`
  - `test_prosody_text.py`
  - `test_colab_notebook.py`
- **Colab Notebook, Dependency List & Deliverables (repo root):**
  - `VieNeu4Promax_Colab_T4.ipynb`
  - `requirements_colab_t4.txt`
  - `COLAB_T4_GUIDE_VI.md`
  - `DATA_QUALITY_GUIDE_VI.md`
  - `TRAINING_LIMITATIONS.md`
  - `TEST_REPORT.md`
  - `ANTIGRAVITY_HANDOFF.md`

---

## 3. Rationale for Each Major Change

1. **Colab T4 FP16 Safety & Atomic Checkpoints/Resume (Sections 4 & 5):** Existing `train.py`, `train_lora.py`, `evaluate_heldout.py`, and `_v3_turbo_engine` assumed Ampere+ BF16 GPUs (RTX 4060 Ti). On Colab T4 (CC 7.5), BF16 is not natively supported; silent emulation or hardcoded `bfloat16` causes crashes or severe slowdowns. Adding `--precision auto` -> FP16 + `GradScaler` with FP32 master weights/loss, overflow step skipping, atomic checksum-verified checkpoints, `--resume latest` with strict fingerprint locks, and verified Drive backup makes T4 training resilient to disconnects and numerical instability.
2. **Real-World Multi-MP3 Ingest, Per-Source Diagnostics, Speaker Verification & GPU ASR (Sections 6, 7, 8, 12):** Addressing `Gop_y_V4.txt` findings (3 long AAC-in-MP3 files totaling ~14.27h, repeated intros across files, distinct microphone noise floors/music, potential other speakers), we replaced full-file assumptions with bounded streaming decode, overlap reconciliation, `measured` vs `estimated` diagnostics, per-source cleaning policies without blanket EQ/denoise, cross-source duplicate & scene anti-leakage, TRAIN-only multi-anchor speaker verification, and GPU-aware Faster Whisper / external JSONL ingest.
3. **Pitch/Prosody, Pronunciation Dictionary & Natural Chunking/Joining (Sections 9, 10, 11):** Preserves natural narrator highs/lows/emphasis without pitch flattening, labels all inferred tags as review suggestions (`tags_require_review: True`), introduces an external SHA-256 fingerprinted 4-stage pronunciation pipeline (preventing `Al -> An/AI` and blind `r -> gi` while keeping `display_text` untouched), prevents splitting multi-word names/English phrases, measures existing edge silence before padding in `join_chunks`, and keeps `v4_legacy` alongside `v5_natural` for clean A/B comparison.
4. **Notebook-Native Review UI, 23-Section Colab T4 Notebook & Honest Docs (Sections 13, 14, 15, 17):** Eliminates any need for public Gradio tunnels (`share=True` blocked), provides full `ipywidgets` + headless `ColabReviewController` review with disconnect recovery and zero auto-batch-approve, wires every step into an opt-in-guarded 23-section Vietnamese Colab T4 notebook, and audits actual repo imports into `requirements_colab_t4.txt`.

---

## 4. Bugs Found & Fixed

### Pre-Existing Bugs in Base Commit `8622c00`
1. **PyTorch 2.x Emulated-BF16 Trap on Non-Ampere GPUs:** `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True` (verified locally on CC 6.1 P104-100: returns `True`, whereas `including_emulation=False` returns `False`), causing `inference_v3_turbo.py` to pick BF16 on T4. Fixed via `CC >= (8, 0)` + `is_bf16_supported(including_emulation=False)`.
2. **`hub_load_v3_turbo.py::_apply_dtype` Silently Ignored `torch.float16`:** Loaded safetensors weights remained in `bfloat16` even when `dtype=torch.float16` was requested, and `dtype=None` defaulted to `bfloat16` on all CUDA GPUs. Fixed.
3. **Hardcoded `bfloat16` in Trainers & Held-out Eval:** `4promax/train.py`, `finetune/train_lora.py`, and `evaluate_heldout.py` hardcoded `torch.bfloat16` autocast with no `GradScaler`, no overflow skip, no atomic checkpoint verification, and no resume compatibility checks. Fixed.
4. **`modeling_v3_turbo.py` Mixed-Precision Norm/Attention Dtype Mismatch:** `q_norm`/`k_norm` upcast to FP32 were passed directly into SDPA without `.to(v.dtype)` alignment, and `cached_step` bias dtype was unaligned. Fixed.
5. **Top-Level `sea_g2p` Import in `phonemize_text.py`:** Blocked even `inference.split_text(..., skip_normalize=True)` when `sea_g2p` wasn't installed. Fixed with lazy guarded import (`SEA_G2P_AVAILABLE`).
6. **Overlapping ASR Segment Drop in `import_recordings.py`:** Strict `last <= a` dropped overlapping utterances near boundaries instead of reconciling overlaps. Fixed via `reconcile_asr_segments`.
7. **Missing `peft` in Root `requirements.txt`:** Root `requirements.txt` targeted inference only and omitted `peft`/`accelerate` needed for LoRA fine-tuning. Documented and fixed in `requirements_colab_t4.txt` + `COLAB_T4_GUIDE_VI.md`.

### Cross-File Bugs Caught & Fixed During Phase 2 Verification
- **A1 (`prepare.py:464` & `speaker_verify.py`):** `select_rows` overwrote `row["text"]` with `corrected_text`, causing `reviewed()` fingerprint validation to fail on edited approved TRAIN anchor clips. Fixed by preserving `original_text` & validating anchors against unmutated queue rows (`build_train_anchor_for_selected`) + regression test.
- **A2 (`speaker_verify.py`):** Passing both `--probe` and `--queue` returned early and skipped verification; raw `queue.json` rows lacked `split`. Fixed CLI flow + added 600s-block split derivation (`assign_source_block_split`) preserving TRAIN-only rejection + regression test.
- **T1 (`4promax/train.py`, `finetune/train_lora.py`):** Overwrote `config.json`/`train_args.json` before resume validation completed. Moved config writes strictly after resume validation & added bit-for-bit preservation regression test.
- **T2 (`train_lora.py`, `merge_lora.py`, `hub_load_v3_turbo.py`):** `--base-revision` was not forwarded into `load_v3_turbo_checkpoint` / `AutoTokenizer.from_pretrained`. Added `revision` forwarding + regression test.
- **P1 (`text_pipeline.py`):** Dictionary cache keyed on `(mtime_ns, size_bytes)` returned stale `pronunciation_dict_fingerprint` on rapid same-size edits under Windows NTFS (15.6ms tick) or Colab Drive FUSE (~1s granularity). Replaced with content SHA-256 keying + regression test using forced identical `mtime_ns`.
- **C1 (`colab_review.py`, `ui.py`):** When `soundfile` was installed, `sf.info()` threw `LibsndfileError` on AAC-in-MP3 files before reaching the `ffmpeg` fallback. Isolated `sf` in its own try/except so `ffmpeg`/`audio_diagnostics.read_audio_segment` fallback executes cleanly + regression test.
- **C2 (`colab_review.py`):** Aligned warning keys (`clipping_rate`, `clipping_count`, `intra_utterance_level_range_db`, `dynamic_range_db`, `reverb_suspected`, `background_music_suspected`, `overlap_speech_suspected`) and `pitch.py` dict contour formats (`energy_contour`, `pitch_contour`) + regression test.
- **C3 (`VieNeu4Promax_Colab_T4.ipynb`):** Fixed double-nested `--drive-backup-dir` (`DRIVE_BACKUP_ROOT` instead of `DRIVE_RUN_BACKUP_DIR`), upgraded Section 18 to atomic `backup_checkpoint_to_drive`, separated Section 12 `--probe`/`--queue`, added Section 20/21 pre-checks for Section 22 packaging, omitted `--pronunciation-dict` on pure `V4 (v4_legacy thuần)` baseline, and printed `phones_for_text`.
- **C4 (`DATA_QUALITY_GUIDE_VI.md`):** Corrected `--overlap-sec` default (`15s`) and exact `audio_diagnostics.py` field names.

---

## 5. Actually Implemented Features

- **Precision & FP16 Safety:** `--precision auto|fp16|bf16|fp32`, native BF16 detection, FP32 master/LoRA/loss preservation, `FP16StepGuard` (`unscale_` before `clip_grad_norm_`, overflow detection & step/scheduler skip, NaN/Inf detection, `--max-consecutive-overflows`).
- **Atomic Checkpoints, Resume & Drive Backup:** Temp-dir staging + SHA-256 `checkpoint_manifest.json` + loadability check + atomic directory swap, complete state bundle (adapter, optimizer, scheduler, GradScaler, global/successful step, epoch/sample cursor, sampler state, best_val_loss, early stopping, Python/NumPy/PyTorch CPU+CUDA RNG, precision, `dataset_fingerprint`, `base_model_revision`, `pronunciation_dict_fingerprint` & version), `--resume <path|latest>`, strict mismatch refusal, `backup_checkpoint_to_drive`.
- **Bounded Train-Only Balanced Sampler:** `BoundedWeightedSampler` + `pitch.compute_training_sample_weights`, repeat-capped, never upweights `pitch_uncertain`/`speaker_uncertain`, refuses validation/heldout, deterministic + resumable.
- **Multi-MP3 Streaming Ingest & Diagnostics:** Supports 1/2/3+ mixed-SR sources, bounded chunk streaming (`ffmpeg`/WAV/FLAC), `ingest_state.json` resume, `reconcile_asr_segments`, `rejected_segments.json`, cross-source duplicate detection (text + SHA + acoustic fingerprint) & strict cross-split anti-leakage, `measured` vs `estimated` diagnostics (`audio_diagnostics.py`), per-source cleaning policies (`source_cleaning.py`), TRAIN-only multi-anchor speaker verification (`speaker_verify.py`), GPU-aware Faster Whisper + external JSONL (`asr_engine.py`).
- **Prosody, Pronunciation & Pause/Joining:** 16 review-required prosody tags + 8-factor analysis + distribution reports (`pitch.py`), 4-stage text pipeline (`text_pipeline.py`), external versioned `pronunciation_dict.json` (17 required terms + `Wiki`, all unapproved pending human review, forbidding `Al -> AI/ây ai/An`), meaning-based name-preserving splitting (`core_utils.py`), silence-aware `join_chunks` with active-tail preservation & `v4_legacy`/`v5_natural` profiles + pre-infer `phones_pre_infer.jsonl` (`inference.py`).
- **Notebook-Native Review UI & Complete Colab T4 Notebook:** `colab_review.py` (`ColabReviewController` + `ipywidgets`), hardened local-only `ui.py`, 23-section `VieNeu4Promax_Colab_T4.ipynb` with `False` opt-in guards and verified CLI flags.

---

## 6. Config / Docs-Only Items (Not Executed as Live Services/Models)

- `requirements_colab_t4.txt`: audited optional Colab T4 dependency list (not installed locally, unverified on live Colab T4).
- `source_cleaning.py` external enhancer entries (`Demucs`, `DeepFilterNet`, `SpeechBrain`): official GitHub URLs + availability probes + config validation only (no auto-install, no download, no fake execution).
- `VieNeu-TTS/finetune/4promax/pronunciation_dict.json`: all 18 entries ship as `approved: false` (`status: "candidate_needs_review"`) so experimental guesses are never applied silently before human approval.
- `VieNeu4Promax_Colab_T4.ipynb` side-effect cells: all guarded by `= False` defaults (`RUN_PIP_INSTALL`, `MOUNT_GOOGLE_DRIVE`, `RUN_MODEL_DOWNLOAD`, `RUN_CODEC_DOWNLOAD`, `RUN_TRAINING`, `ENABLE_PUBLISH`, etc.).
- Documentation deliverables: `COLAB_T4_GUIDE_VI.md`, `DATA_QUALITY_GUIDE_VI.md`, `TRAINING_LIMITATIONS.md`, `TEST_REPORT.md`, `ANTIGRAVITY_HANDOFF.md`.

---

## 7. Test Results (Real vs Mocked vs Not-Run)

Full breakdown is in [TEST_REPORT.md](TEST_REPORT.md):
- **Real Local Runs:**
  - `py_compile`: **35/35** modified/new `.py` files PASS.
  - **Py3.11 full suite (8 files, 103 tests):** **102/103 PASSED, 1 FAILED** (59/59 new tests PASS; 43/44 baseline PASS; sole failure is expected baseline `test_contracts.py::test_question_and_exclamation_are_not_forced_to_periods` due to missing local `sea_g2p`).
  - **Py3.12 CUDA suite (6 files, 68 tests):** **68/68 PASSED (100%)**, exercising real CUDA `torch.amp.GradScaler` overflow skipping on local P104-100 (CC 6.1) and pure-NumPy YIN fallback.
  - **Read-only audio probe:** verified `ffmpeg`/`ffprobe` bounded streaming & acoustic fingerprint duplicate detection on the 3 actual user `.mp3` (AAC 44.1 kHz stereo) recordings without copying media into git.
  - **Git hygiene:** **0 violations**.
- **Mocked / Synthetic Coverage:** T4 CC 7.5 / Ampere CC 8.0+ GPU properties, tiny synthetic FP32 PyTorch models, synthetic WAV signals, mocked Faster Whisper / CTranslate2 / cuDNN env, mocked 4-stage `sea_g2p` plumbing, headless `ColabReviewController` & simulated `LibsndfileError` -> `ffmpeg` fallback, temp Drive backup directories on `F:`.
- **Not Run:** Live Colab T4 training/inference/VRAM benchmark, real `peft`/`sea_g2p`/`faster_whisper`/`kaldi_native_fbank` execution, live Google Drive mount, live Colab `ipywidgets` browser rendering, Demucs/DeepFilterNet/SpeechBrain, human blind A/B listening.

---

## 8. Missing Dependencies in Local Environment

- **Missing in BOTH local Python 3.11 and Python 3.12:** `sea-g2p`, `kaldi-native-fbank`, `faster-whisper`, `ctranslate2`, `peft`, `accelerate`, `ipywidgets`, `nbformat`, `demucs`, `DeepFilterNet` (`df`), `speechbrain`.
- **Split across local interpreters:**
  - Py3.11 has `soundfile`, `librosa`, `soxr`, `scipy`, `gradio`, `pyarrow`, `torchaudio`, `ipython` — but **CPU-only `torch 2.10.0`** and **no `onnxruntime`**.
  - Py3.12 has **CUDA `torch 2.5.1+cu121`** and **`onnxruntime 1.31.1`** — but lacks `soundfile`, `librosa`, `soxr`, `scipy`, `gradio`, `pyarrow`.

---

## 9. Items Unverified on Live Google Colab T4

1. End-to-end execution of `VieNeu4Promax_Colab_T4.ipynb` on a live Google Colab T4 (CC 7.5, 15 GB VRAM) runtime.
2. Exact dependency resolution of `requirements_colab_t4.txt` against Colab's current pre-installed `torch`/CUDA/cuDNN/`numpy`/`transformers` image.
3. Peak VRAM, step time, and FP16 numerical stability during real LoRA rank-32 `target=all` fine-tuning of `VieNeu-TTS-v3-Turbo` (`61b85e3d937fbbacb387714180e8182823512523`) on T4 15 GB.
4. Real `peft` adapter attach/save/resume/merge and `prepare.py --build` MOSS ONNX encoding.
5. Real `sea-g2p` output on Vietnamese + Re:Zero/English proper nouns (`Al`, `Abel`, `Re:Zero`, `Mizelda`, etc.) and `test_contracts.py::test_question_and_exclamation_are_not_forced_to_periods`.
6. Real `faster-whisper` + `ctranslate2` GPU execution & cuDNN compatibility on Colab T4.
7. Real `OnnxSpeakerEncoder` embedding extraction using `kaldi-native-fbank` + `onnxruntime` on full source recordings.
8. Live Google Drive mount checkpoint backup & reconnect resume, and browser rendering of `colab_review.py` `ipywidgets`.
9. **Audible voice quality, pronunciation accuracy, prosody naturalness, and speaker similarity via blind human A/B listening** (Original vs V4 vs newly trained model).

---

## 10. Commands for Codex to Re-Verify (Windows PowerShell 5.1, Temp on `F:`)

### 10.1. Git Status, Diff Summary & Hygiene Check
```powershell
git -C F:\YT_ReZero\VieNeu4Promax status --short
git -C F:\YT_ReZero\VieNeu4Promax diff --stat
```

### 10.2. Syntax Compile All Modified/New Python Files
```powershell
$py = "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe"
$files = git -C F:\YT_ReZero\VieNeu4Promax status --porcelain | ForEach-Object { $_.Substring(3).Trim() } | Where-Object { $_ -like "*.py" }
& $py -m py_compile ($files | ForEach-Object { Join-Path "F:\YT_ReZero\VieNeu4Promax" $_ })
Write-Host "py_compile exit=$LASTEXITCODE ($($files.Count) files)"
```

### 10.3. Full Py3.11 Test Suite (Expect 102/103 PASS; 1 expected baseline `sea_g2p` fail)
```powershell
$tmp = "F:\YT_ReZero\VieNeu4Promax\4promax\evaluation\pytest_tmp"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$env:TEMP = $tmp; $env:TMP = $tmp; $env:NUMBA_CACHE_DIR = "$tmp\numba"
$env:PYTHONPATH = "F:\YT_ReZero\VieNeu4Promax\VieNeu-TTS\finetune\4promax;F:\YT_ReZero\VieNeu4Promax\VieNeu-TTS\finetune\4promax\commercial;F:\YT_ReZero\VieNeu4Promax\VieNeu-TTS\finetune;F:\YT_ReZero\VieNeu4Promax\VieNeu-TTS\src"
& "C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe" -m pytest -v -p no:cacheprovider -o tmp_path_retention_policy=none --basetemp="$tmp\py311" `
  VieNeu-TTS/finetune/4promax/test_t4_training.py `
  VieNeu-TTS/finetune/4promax/test_audio_ingest.py `
  VieNeu-TTS/finetune/4promax/test_prosody_text.py `
  VieNeu-TTS/finetune/4promax/test_colab_notebook.py `
  VieNeu-TTS/finetune/4promax/test_contracts.py `
  VieNeu-TTS/finetune/4promax/test_voice_review.py `
  VieNeu-TTS/finetune/tests/test_lora_data.py `
  VieNeu-TTS/finetune/4promax/commercial/test_estimate.py
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
```

### 10.4. CUDA Py3.12 Test Suite (Expect 68/68 PASS)
```powershell
$tmp = "F:\YT_ReZero\VieNeu4Promax\4promax\evaluation\pytest_tmp"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$env:TEMP = $tmp; $env:TMP = $tmp
$env:PYTHONPATH = "F:\YT_ReZero\VieNeu4Promax\VieNeu-TTS\finetune\4promax;F:\YT_ReZero\VieNeu4Promax\VieNeu-TTS\finetune\4promax\commercial;F:\YT_ReZero\VieNeu4Promax\VieNeu-TTS\finetune;F:\YT_ReZero\VieNeu4Promax\VieNeu-TTS\src"
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\python.exe" -m pytest -v -p no:cacheprovider -o tmp_path_retention_policy=none --basetemp="$tmp\py312" `
  VieNeu-TTS/finetune/4promax/test_t4_training.py `
  VieNeu-TTS/finetune/4promax/test_audio_ingest.py `
  VieNeu-TTS/finetune/4promax/test_prosody_text.py `
  VieNeu-TTS/finetune/4promax/test_colab_notebook.py `
  VieNeu-TTS/finetune/tests/test_lora_data.py `
  VieNeu-TTS/finetune/4promax/commercial/test_estimate.py
Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
```

---

## 11. Specific Areas Codex Should Review Closely

1. **SDK Dtype & Precision Changes (`hub_load_v3_turbo.py`, `inference_v3_turbo.py`, `modeling_v3_turbo.py`, `vieneu_lora/utils.py`):** Double-check FP16 autocast interaction with `Qwen3Model` + `AcousticAttention` + `export_merged` and verify `revision` forwarding works cleanly for both local snapshot directories and Hub IDs.
2. **Resume & Checkpoint Atomicity (`4promax/train.py`, `finetune/train_lora.py`, `vieneu_lora/utils.py`):** Verify resume compatibility errors (`dataset_fingerprint`, `precision`, `base_model_revision`, `pronunciation_dict_fingerprint`) leave existing `config.json` and best checkpoints untouched, and confirm sampler cursor resume semantics match exact epoch boundaries.
3. **Edited-Transcript Anchor & Cross-Split Anti-Leakage (`prepare.py`, `speaker_verify.py`, `import_recordings.py`):** Review `build_train_anchor_for_selected` / `_row_passes_review` (fix A1) and `assign_source_block_split` (fix A2) to ensure edited approved TRAIN transcripts pass while tampered transcripts and validation/heldout/guard clips remain strictly rejected.
4. **Pronunciation Pipeline & Cache Invalidation (`text_pipeline.py`, `pronunciation_dict.json`, `phonemize_text.py`):** Review content-SHA-256 dictionary caching (fix P1), verify `Al` never maps to `AI`/`ây ai`/`An`, confirm unapproved entries stay inactive until explicitly approved, and check the `sea_g2p` lazy-import path once `sea-g2p` is available in a Colab or Linux env.
5. **Chunk Splitting & Waveform Joining (`core_utils.py`, `inference.py`):** Verify `v4_legacy` preserves exact legacy V4 behavior for clean A/B comparison, and inspect `join_chunks` bounded active-speech level nudge (`±2.5 dB`) and silence-aware padding to ensure no clipping or tail truncation.
6. **Colab Review UI & Notebook Safety (`colab_review.py`, `ui.py`, `VieNeu4Promax_Colab_T4.ipynb`):** Audit `colab_review.py` approval gates, refusal of batch auto-approve, AAC-in-MP3 `ffmpeg` context fallback (fix C1), and every opt-in `False` guard and Drive backup path (`DRIVE_BACKUP_ROOT` vs `DRIVE_RUN_BACKUP_DIR`, fix C3) in `VieNeu4Promax_Colab_T4.ipynb`.
7. **Pre-Commit Hygiene:** Before committing or creating any archive/export, inspect `git status --short` and `release.json` (note `release.json` was intentionally untouched because it tracks the existing published `repair-v3-r32-acoustic` release hashes; decide separately when updating release bundles).
