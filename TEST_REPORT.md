# Test & Verification Report — VieNeu 4Promax (Colab T4 & Voice Data Prep Upgrade)

- **Repository:** `F:\YT_ReZero\VieNeu4Promax`
- **Branch:** `codex/voice-review-v4`
- **Base Commit:** `8622c00` *(0 new commits created; 0 pushes; working tree clean of runtime/media/secret artifacts)*
- **Scope Verified:** 26 modified tracked files (`+8,131 / -1,074` lines) + 17 new files (including this report and `ANTIGRAVITY_HANDOFF.md`)

> **Honesty & Separation Policy:** This report strictly separates **(A) Real local executions**, **(B) Mocked / synthetic tests**, and **(C) Not run / unverified on live Google Colab T4**. No live T4 GPU run, no real fine-tuning, no package installation, no model download, no Google Drive mount, and no human listening comparison were performed in this session. **No claim is made that any newly trained voice sounds closer to the original narrator before actual training and blind A/B listening.**

---

## 1. Local Test Environment Inventory

| Component | Details Verified Locally |
|---|---|
| **OS / Shell** | Windows (PowerShell 5.1) |
| **Local GPU** | `NVIDIA P104-100` (8,192 MiB VRAM, driver 577.00, **Compute Capability 6.1** — Pascal; **NOT** Tesla T4 CC 7.5; no native BF16) |
| **Media Tools** | `ffmpeg` & `ffprobe` 9.0.2 on `PATH` |
| **Primary Suite Interpreter (Py3.11)** | `C:\Users\Admin\AppData\Local\Programs\Python\Python311\python.exe` (3.11.0): `torch==2.10.0` (CPU-only), `transformers==5.4.0`, `gradio==6.29.0`, `librosa==0.11.0`, `soundfile==0.14.0`, `soxr==1.1.0`, `scipy==1.17.0`, `numpy==1.26.4`, `huggingface-hub==1.33.0`, `tokenizers==0.22.2`, `PyYAML==6.0.2`, `pyarrow==25.0.1`, `safetensors==0.7.0`, `pytest==9.1.1`, `matplotlib==3.11.2`, `torchaudio==2.11.0`, `ipython==9.16.1` |
| **CUDA + ONNX Interpreter (Py3.12)** | `C:\Users\Admin\AppData\Local\Programs\Python\Python312\python.exe` (3.12.10): `torch==2.5.1+cu121` (CUDA 12.1), `onnxruntime==1.31.1`, `transformers==4.49.0`, `numpy==2.5.4`, `huggingface-hub==0.36.2`, `tokenizers==0.21.4`, `PyYAML==6.0.3`, `safetensors==0.8.0`, `pytest==9.2.0`, `matplotlib==3.11.2` *(lacks `soundfile`, `librosa`, `soxr`, `scipy`, `gradio`, `pyarrow`)* |
| **Missing in ALL Local Interpreters** | `sea-g2p` (`sea_g2p`), `kaldi-native-fbank`, `faster-whisper`, `ctranslate2`, `peft`, `accelerate`, `ipywidgets`, `nbformat`, `demucs`, `DeepFilterNet` (`df`), `speechbrain` |

---

## 2. Summary of Verified Results (Real Local Execution)

| Check / Test Suite | Interpreter | Passed | Failed | Notes |
|---|---|---:|---:|---|
| `py_compile` across all modified & new `.py` files | Py3.11 / Py3.12 | **35/35** | 0 | Zero syntax errors |
| `VieNeu-TTS/finetune/4promax/test_t4_training.py` *(new)* | Py3.11 (CPU) | **15/15** | 0 | Precision, FP16 overflow, atomic checkpoint/resume, Drive backup, train-only sampler, revision forwarding |
| `VieNeu-TTS/finetune/4promax/test_audio_ingest.py` *(new)* | Py3.11 | **14/14** | 0 | Multi-source ingest, diagnostics, overlap fix, duplicate anti-leakage, speaker verify, GPU/CPU ASR, approval gates |
| `VieNeu-TTS/finetune/4promax/test_prosody_text.py` *(new)* | Py3.11 (`librosa`) | **17/17** | 0 | Pitch/prosody tags, 8-factor analysis, `Al`/`Abel`/Re:Zero dict, SHA-256 cache invalidation, meaning-based split, silence-aware join |
| `VieNeu-TTS/finetune/4promax/test_colab_notebook.py` *(new)* | Py3.11 | **13/13** | 0 | Notebook schema/23 sections/AST/opt-in guards/CLI alignment, `colab_review.py` controller, AAC-in-MP3 `ffmpeg` fallback, no `share=True`, git hygiene |
| `VieNeu-TTS/finetune/4promax/test_contracts.py` *(existing)* | Py3.11 | **31/32** | **1** | Improved from baseline 30/32 -> **31/32** (`test_inference_chunk_plan_preserves_punctuation_and_paragraphs` now PASSES thanks to lazy `sea_g2p`). Sole failure is expected baseline `test_question_and_exclamation_are_not_forced_to_periods` (`ModuleNotFoundError: No module named 'sea_g2p'`). |
| `VieNeu-TTS/finetune/4promax/test_voice_review.py` *(existing)* | Py3.11 | **3/3** | 0 | Full backwards compatibility preserved |
| `VieNeu-TTS/finetune/tests/test_lora_data.py` *(existing)* | Py3.11 | **4/4** | 0 | Full backwards compatibility preserved |
| `VieNeu-TTS/finetune/4promax/commercial/test_estimate.py` *(existing)* | Py3.11 | **5/5** | 0 | Full backwards compatibility preserved |
| **Py3.11 Full Suite Total (8 files)** | **Py3.11.0** | **102/103** | **1** | **59/59 new tests PASS (100%)**; **43/44 existing baseline PASS** (59.52s) |
| **Py3.12 CUDA Suite Total (6 compatible files)** | **Py3.12.10 + CUDA 12.1** | **68/68** | **0** | **100% PASS** (14.25s): `test_t4_training` 15/15 (exercises **real CUDA `GradScaler`** overflow skip on P104-100), `test_audio_ingest` 14/14, `test_prosody_text` 17/17 (NumPy YIN fallback), `test_colab_notebook` 13/13, `test_lora_data` 4/4, `test_estimate` 5/5 |
| **Git Hygiene Audit (`git status --porcelain`)** | Repo root | **PASS** | 0 | **0 violations** — zero audio/dataset/cache/checkpoint/weights/personal-data leaks; temp dirs cleaned |
| **Read-only In-Memory Source Audio Probe** | Local `ffmpeg`/`ffprobe` | **PASS** | 0 | Inspected `3tieng13p.mp3`, `5tieng27p.mp3`, `5tieng34p.mp3` read-only (not copied into repo): confirmed AAC 44.1 kHz stereo (~14.27h total); acoustic fingerprint matched repeated intro (`5tieng27p` vs `5tieng34p`) at `0.9302` while `3tieng13p` differed in noise floor (~5.75 dB) |

---

## 3. Clear Separation: Real Local Runs vs Mocked/Synthetic vs Not Run

### A. Verified via Real Local Execution
- **Python syntax (`py_compile`) & AST parsing** across all 35 modified/new `.py` files and all 30 code cells in `VieNeu4Promax_Colab_T4.ipynb`.
- **Real CUDA `torch.amp.GradScaler` overflow handling** on Py3.12 (`torch 2.5.1+cu121`, NVIDIA P104-100 CC 6.1): verified `scaler.unscale_` before `clip_grad_norm_`, real scale backoff on inf gradients, skipping `optimizer.step()` and `scheduler.step()`, and preserving step counts.
- **Real PyTorch 2.x emulated-BF16 behavior check** on local P104-100 CC 6.1: directly observed `torch.cuda.is_bf16_supported() == True` while `torch.cuda.is_bf16_supported(including_emulation=False) == False`, validating the necessity of the native BF16 guard.
- **Real `librosa.pyin` + `soxr` (Py3.11)** and **pure-NumPy YIN fallback (Py3.12)** on synthetic multi-frequency waveforms.
- **Real `ffmpeg`/`ffprobe` read-only bounded streaming** on the 3 actual user recordings (in memory only, zero files copied into git).
- **Real atomic filesystem checkpoint writes, SHA-256 verification, corruption detection, Drive-dir atomic backup copies, `decisions.json` persistence, and disconnect recovery** using temporary directories strictly on drive `F:` (cleaned up after test runs).
- **Real CLI flag alignment check**: AST-verified all CLI flags invoked in `VieNeu4Promax_Colab_T4.ipynb` against the real `argparse` definitions in all 10 target scripts + validated the embedded `source_config.json` schema via `source_cleaning.load_cleaning_config`.

### B. Verified via Mocked / Synthetic Tests Only
- **Tesla T4 (CC 7.5) auto-precision selection & Ampere+ BF16 GPU detection**: mocked `torch.cuda.get_device_properties` / `is_bf16_supported` because the local GPU is CC 6.1, not T4 CC 7.5 or A100/L4 CC 8.0+.
- **Training loop, checkpoint/resume, and merge tests**: executed using tiny synthetic FP32 PyTorch toy models and synthetic datasets (no real 124M-param `VieNeuV3TurboForTTS` / `Qwen3Model` or real `peft` LoRA training).
- **Faster Whisper GPU/CPU fallback & explicit `cuda` error**: tested via mocked CTranslate2/CUDA/cuDNN environment and mock model factory (`faster_whisper`/`ctranslate2` not installed locally).
- **4-stage SEA-G2P phonemization plumbing**: tested via mocked G2P callable while preserving the real `sea_g2p` runtime path (`sea_g2p` not installed locally).
- **Speaker verification clustering & multi-anchor logic**: tested with synthetic 192-D normalized embeddings (real `OnnxSpeakerEncoder` requires both `onnxruntime` and `kaldi_native_fbank` in the same interpreter).
- **Notebook review UI (`colab_review.py`)**: tested headlessly via `ColabReviewController` + matplotlib PNG & pure-Python SVG output (`ipywidgets` not installed locally); AAC-in-MP3 `ffmpeg` fallback tested by simulating `sf.info` raising `LibsndfileError`.

### C. Not Run / Unverified on Live Google Colab T4
- **Live Google Colab T4 (CC 7.5, 15 GB VRAM) runtime execution** (notebook cells, VRAM consumption, throughput, thermal/timeout behavior).
- **Real supervised LoRA fine-tuning, full `peft` adapter save/load/merge, and real `prepare.py --build` MOSS ONNX encoding** against pinned `pnnbao-ump/VieNeu-TTS-v3-Turbo` (`61b85e3d937fbbacb387714180e8182823512523`).
- **Real `sea-g2p` Vietnamese phonemization** on Re:Zero/English terms (`Al`, `Abel`, `Re:Zero`, `Mizelda`, etc.) and `test_contracts.py::test_question_and_exclamation_are_not_forced_to_periods`.
- **Real `faster-whisper` + `ctranslate2` CUDA/cuDNN compatibility** on live Colab T4.
- **Real `OnnxSpeakerEncoder` end-to-end inference** with `kaldi-native-fbank` + `onnxruntime`.
- **Live Google Drive mount & Colab browser `ipywidgets` interactive rendering**.
- **Optional external tools (`Demucs`, `DeepFilterNet`, `SpeechBrain`)** — config/probe hooks only.
- **Real TTS GPU `synthesize()` and human blind A/B listening** (Original vs V4 `v4_legacy` vs V4 `v5_natural` vs newly trained model).

---

## 4. Section-16 Regression Scenario Coverage Matrix

| # | Scenario | Test File & Verification Status |
|---|---|---|
| 1 | T4 (CC 7.5) `--precision auto` -> FP16 + GradScaler | `test_t4_training.py` — **PASS** (mocked T4 CC 7.5) |
| 2 | BF16 on supported GPU + hard error on unsupported GPU | `test_t4_training.py` — **PASS** (mocked CC 8.0 vs CC 7.5) |
| 3 | FP16 overflow skips optimizer + scheduler + consecutive overflow limit + NaN/Inf | `test_t4_training.py` — **PASS** (CPU mock Py3.11 + **real CUDA `GradScaler`** Py3.12) |
| 4 | Atomic checkpoint write/verify & `--resume` / `--resume latest` | `test_t4_training.py` — **PASS** (real filesystem on `F:`) |
| 5 | Missing / corrupt checkpoint handling & config preservation | `test_t4_training.py` — **PASS** (real filesystem on `F:`) |
| 6 | Resume mismatch refusal (dataset / precision / base_rev / dict) | `test_t4_training.py` — **PASS** (asserts `config.json` bit-for-bit untouched) |
| 7 | Drive backup atomic verified copy | `test_t4_training.py` — **PASS** (temp backup dir on `F:`) |
| 8 | Bounded balanced train-only sampler (reproducible, resumable, repeat-capped, val/heldout untouched) | `test_t4_training.py` — **PASS** |
| 9 | 1 / 2 / 3 recording sources, mixed sample rates, decode-boundary continuity | `test_audio_ingest.py` — **PASS** |
| 10 | Noisy / clipping / silent audio, sudden volume changes, two distinct mics (`measured` vs `estimated`) | `test_audio_ingest.py` — **PASS** |
| 11 | Cross-source duplicate detection & zero train/val/heldout leakage | `test_audio_ingest.py` — **PASS** |
| 12 | ASR overlapping-timestamp bug fix + GPU `auto` CPU fallback vs loud `cuda` error + external JSONL | `test_audio_ingest.py` — **PASS** |
| 13 | Multi-anchor speaker verification (TRAIN-only, edited-transcript safe, pitch-tolerant) | `test_audio_ingest.py` — **PASS** |
| 14 | Approve / reject / recut & blocking training on unapproved data | `test_audio_ingest.py` & `test_colab_notebook.py` — **PASS** |
| 15 | Natural rising/falling pitch, volume jumps, `pitch_uncertain`, `tags_require_review`, distributions | `test_prosody_text.py` — **PASS** |
| 16 | `Al` (never `AI`/`ây ai`/`An`) & `Abel` + all 17 Re:Zero/English terms + unapproved candidates | `test_prosody_text.py` — **PASS** |
| 17 | English-in-Vietnamese 4-stage pipeline & dict change fingerprint/cache invalidation | `test_prosody_text.py` — **PASS** (includes same-size/same-mtime NTFS/FUSE test) |
| 18 | Meaning-based splitting (no name/phrase split), silence-aware `join_chunks`, V4 legacy mode | `test_prosody_text.py` — **PASS** |
| 19 | Valid nbformat-4 `.ipynb` (23 sections, AST-valid, `False` opt-in guards, CLI alignment, zero `share=True`) | `test_colab_notebook.py` — **PASS** |
| 20 | Notebook review UI controller (`decisions.json` persistence/recovery, AAC-in-MP3 fallback, no batch-approve) & git hygiene | `test_colab_notebook.py` — **PASS** |

---

## 5. Reproducible Verification Commands (Windows PowerShell 5.1, Temp on Drive `F:`)

### Full Suite on Python 3.11 (102/103 PASS; 1 expected baseline `sea_g2p` failure)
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

### CUDA Suite on Python 3.12 (68/68 PASS)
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
