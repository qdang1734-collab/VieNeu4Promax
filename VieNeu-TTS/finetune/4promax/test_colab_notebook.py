"""Tests for VieNeu4Promax_Colab_T4.ipynb, colab_review.py, ui.py safety, and git hygiene."""
from __future__ import annotations

import ast
import json
import math
import re
import struct
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import colab_review
import ui
from common import PROJECT, digest, fingerprint, reviewed

NOTEBOOK_PATH = PROJECT / "VieNeu4Promax_Colab_T4.ipynb"
COLAB_REVIEW_PATH = PROJECT / "VieNeu-TTS" / "finetune" / "4promax" / "colab_review.py"
UI_PATH = PROJECT / "VieNeu-TTS" / "finetune" / "4promax" / "ui.py"
REQUIREMENTS_COLAB_PATH = PROJECT / "requirements_colab_t4.txt"

EXPECTED_23_SECTIONS = [
    "1. Kiểm tra GPU, RAM và dung lượng",
    "2. Kiểm tra phiên bản Python và CUDA",
    "3. Kiểm tra thư viện còn thiếu",
    "4. Đọc repo từ ZIP hoặc thư mục người dùng cung cấp",
    "5. Thiết lập đường dẫn local và Drive",
    "6. Kiểm tra mô hình nền",
    "7. Kiểm tra codec",
    "8. Chọn file MP3",
    "9. Phân tích chất lượng nguồn",
    "10. Xử lý âm thanh tùy chọn",
    "11. ASR",
    "12. Đánh giá cao độ và speaker",
    "13. Duyệt dữ liệu",
    "14. Kiểm tra dataset",
    "15. Build dataset",
    "16. Cấu hình train T4",
    "17. Train",
    "18. Backup checkpoint",
    "19. Resume",
    "20. Đánh giá heldout",
    "21. So sánh giọng gốc, V4 và giọng mới",
    "22. Merge và đóng gói",
    "23. Xuất kết quả",
]

REQUIRED_OPT_IN_GUARDS = [
    "RUN_PIP_INSTALL",
    "MOUNT_GOOGLE_DRIVE",
    "RUN_MODEL_DOWNLOAD",
    "RUN_CODEC_DOWNLOAD",
    "RUN_SOURCE_DIAGNOSTICS",
    "RUN_OPTIONAL_AUDIO_CLEANING",
    "RUN_ASR_MODEL_DOWNLOAD",
    "RUN_INGEST_AND_ASR",
    "RUN_SPEAKER_VERIFY",
    "LAUNCH_REVIEW_UI",
    "RUN_DATASET_BUILD",
    "RUN_TRAINING",
    "RUN_CHECKPOINT_BACKUP",
    "RUN_RESUME_TRAINING",
    "RUN_HELDOUT_EVAL",
    "RUN_COMPARISON_SYNTHESIS",
    "RUN_MERGE_AND_PACKAGE",
    "RUN_LOCAL_EXPORT",
    "ENABLE_PUBLISH",
]

FORBIDDEN_PUBLIC_RE = re.compile(
    r"share\s*=\s*True|ngrok|bore\.pub|cloudflared|localtunnel",
    re.IGNORECASE,
)


def _strip_ipython_magics(source: str) -> str:
    cleaned = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            cleaned.append("# " + line)
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def _write_sine_wav(path: Path, duration_s: float = 2.0, freq_hz: float = 180.0, sr: int = 16000, amp: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_s * sr))
    samples = [
        max(-32768, min(32767, int(round(amp * math.sin(2.0 * math.pi * freq_hz * i / sr) * 32767.0))))
        for i in range(n)
    ]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def find_git_hygiene_violations(repo_root: Path = PROJECT) -> list[str]:
    """Return any newly staged/untracked forbidden media, dataset, cache, weight, or secret files."""
    res = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    forbidden_suffixes = {
        ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac",
        ".parquet", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".bin",
        ".zip", ".tar", ".gz", ".7z", ".env", ".pem", ".key",
    }
    forbidden_prefixes = (
        "hf_cache/",
        "4promax/data/",
        "4promax/data_versions/",
        "4promax/evaluation/",
        "4promax/requests/",
        "4promax/review_context/",
        ".credentials/",
    )
    forbidden_names = {"decisions.json", "queue.json", "approved_manifest.json", "speaker_embeddings.json"}
    violations = []
    for raw_line in res.stdout.splitlines():
        if not raw_line.strip():
            continue
        status = raw_line[:2]
        path_str = raw_line[3:].strip().strip('"').replace("\\", "/")
        if " -> " in path_str:
            path_str = path_str.split(" -> ", 1)[1].strip().strip('"')
        # Check untracked (??) or staged/modified files
        if status.startswith("??") or status[0] in ("A", "M") or status[1] in ("M",):
            p = Path(path_str)
            if p.suffix.lower() in forbidden_suffixes:
                violations.append(f"forbidden_extension:{status.strip()}:{path_str}")
            if any(path_str.startswith(pref) for pref in forbidden_prefixes):
                violations.append(f"forbidden_dir:{status.strip()}:{path_str}")
            if p.name in forbidden_names:
                violations.append(f"forbidden_runtime_file:{status.strip()}:{path_str}")
    return violations


class ColabNotebookTests(unittest.TestCase):
    def setUp(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}")
        self.nb_raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
        self.nb = json.loads(self.nb_raw)

    def test_notebook_nbformat4_schema_and_all_23_sections_in_order(self) -> None:
        self.assertEqual(self.nb.get("nbformat"), 4)
        self.assertIsInstance(self.nb.get("nbformat_minor"), int)
        self.assertIsInstance(self.nb.get("metadata"), dict)
        cells = self.nb.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 46)

        markdown_texts = []
        for idx, cell in enumerate(cells):
            self.assertIn(cell.get("cell_type"), ("markdown", "code"))
            self.assertIsInstance(cell.get("source"), list)
            text = "".join(cell["source"])
            if cell["cell_type"] == "markdown":
                markdown_texts.append((idx, text))

        last_cell_idx = -1
        for expected in EXPECTED_23_SECTIONS:
            found_idx = None
            for idx, text in markdown_texts:
                if f"## {expected}" in text:
                    found_idx = idx
                    break
            self.assertIsNotNone(found_idx, f"Missing section header in notebook: {expected}")
            self.assertGreater(
                found_idx,
                last_cell_idx,
                f"Section out of order: {expected} (idx={found_idx}, prev={last_cell_idx})",
            )
            last_cell_idx = found_idx

        # Pinned model & codec references
        self.assertIn("pnnbao-ump/VieNeu-TTS-v3-Turbo", self.nb_raw)
        self.assertIn("61b85e3d937fbbacb387714180e8182823512523", self.nb_raw)
        self.assertIn("OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX", self.nb_raw)
        self.assertIn("OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano", self.nb_raw)
        self.assertIn("colab_review", self.nb_raw)
        self.assertIn("--precision", self.nb_raw)
        self.assertIn("--resume", self.nb_raw)
        self.assertIn("latest", self.nb_raw)

    def test_notebook_all_code_cells_are_valid_python_ast(self) -> None:
        code_cells = [c for c in self.nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 23)
        for i, cell in enumerate(code_cells):
            src = _strip_ipython_magics("".join(cell["source"]))
            try:
                ast.parse(src)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in code cell #{i}: {exc}\n{src}")

    def test_notebook_opt_in_guards_default_to_false(self) -> None:
        assignments: dict[str, list[object]] = {}
        for cell in self.nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse(_strip_ipython_magics("".join(cell["source"])))
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                            assignments.setdefault(target.id, []).append(node.value.value)

        for guard in REQUIRED_OPT_IN_GUARDS:
            self.assertIn(guard, assignments, f"Missing opt-in guard variable: {guard}")
            self.assertEqual(
                assignments[guard],
                [False],
                f"Opt-in guard {guard} must default strictly to False, got {assignments[guard]}",
            )

    def test_no_public_share_or_tunnel_patterns(self) -> None:
        self.assertIsNone(FORBIDDEN_PUBLIC_RE.search(self.nb_raw), "Notebook contains forbidden public tunnel/share pattern")
        self.assertIsNone(
            FORBIDDEN_PUBLIC_RE.search(COLAB_REVIEW_PATH.read_text(encoding="utf-8")),
            "colab_review.py contains forbidden public tunnel/share pattern",
        )
        self.assertFalse(colab_review.ALLOW_PUBLIC_SHARE)
        self.assertFalse(ui.DEFAULT_SHARE)
        kwargs = ui.launch_kwargs()
        self.assertFalse(kwargs["share"])
        self.assertEqual(kwargs["server_name"], "127.0.0.1")
        with self.assertRaisesRegex(ValueError, "disabled by default"):
            ui.launch_kwargs(share=True)
        self.assertTrue(REQUIREMENTS_COLAB_PATH.is_file())

    def test_notebook_cli_flags_match_real_scripts(self) -> None:
        fourpromax_dir = PROJECT / "VieNeu-TTS" / "finetune" / "4promax"

        def _script_flags(rel_path: str) -> set[str]:
            src = (fourpromax_dir / rel_path).read_text(encoding="utf-8-sig")
            tree = ast.parse(src)
            found: set[str] = set()
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                ):
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                            found.add(arg.value)
            return found

        expected_pairs = [
            ("audio_diagnostics.py", ["--window-sec", "--max-windows", "--output"]),
            ("source_cleaning.py", ["--validate-config"]),
            (
                "import_recordings.py",
                [
                    "--sources",
                    "--chunk-sec",
                    "--overlap-sec",
                    "--transcripts",
                    "--asr-model-dir",
                    "--asr-device",
                    "--asr-compute-type",
                    "--resume",
                    "--source-config",
                    "--exclude-sources",
                    "--speaker-encoder-onnx",
                ],
            ),
            ("speaker_verify.py", ["--probe", "--onnx", "--queue", "--embeddings", "--decisions", "--anchor-clips", "--output"]),
            ("prepare.py", ["--build", "--pronunciation-dict", "--anchor-clips"]),
            (
                "train.py",
                [
                    "--run",
                    "--precision",
                    "--device",
                    "--target",
                    "--rank",
                    "--lr",
                    "--steps",
                    "--batch-size",
                    "--grad-accum",
                    "--eval-every",
                    "--save-every",
                    "--patience",
                    "--min-epochs",
                    "--max-grad-norm",
                    "--max-consecutive-overflows",
                    "--sampler-mode",
                    "--max-sample-repeat",
                    "--seed",
                    "--pronunciation-dict",
                    "--drive-backup-dir",
                    "--resume",
                ],
            ),
            ("evaluate_heldout.py", ["--run", "--precision", "--device", "--pronunciation-dict"]),
            ("inference.py", ["--model", "--text", "--seed", "--profile", "--device", "--dtype", "--pronunciation-dict"]),
            ("package.py", ["--run", "--precision", "--device", "--pronunciation-dict"]),
            ("distribution/export_release.py", ["--destination"]),
        ]
        for script_rel, flags in expected_pairs:
            actual = _script_flags(script_rel)
            for flag in flags:
                self.assertIn(flag, actual, f"Notebook references {flag} not found in {script_rel}: {sorted(actual)}")
                self.assertIn(flag, self.nb_raw, f"Expected flag {flag} to appear in notebook for {script_rel}")

        # Verify source_cleaning schema embedded in notebook validates cleanly
        import source_cleaning

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "source_config.json"
            policy = {
                "schema_version": 1,
                "no_blanket_processing": True,
                "per_source": {
                    "3tieng13p.mp3": {
                        "source": "3tieng13p.mp3",
                        "mode": "none",
                        "exclude": False,
                        "exclude_reason": "",
                        "highpass_hz": 60.0,
                        "max_gain_db": 6.0,
                        "preserve_breaths": True,
                        "preserve_sustained_endings": True,
                        "notes": "test",
                    }
                },
            }
            cfg_path.write_text(json.dumps(policy), encoding="utf-8")
            bundle = source_cleaning.load_cleaning_config(cfg_path)
            self.assertEqual(bundle.policy_for("3tieng13p.mp3").mode, "none")

        # C3 regression: verify no double-nested drive_backup_dir and atomic backup helper used
        all_code = "\n".join("".join(c["source"]) for c in self.nb["cells"] if c["cell_type"] == "code")
        self.assertIn('"drive_backup_dir": str(DRIVE_BACKUP_ROOT)', all_code)
        self.assertNotIn('"drive_backup_dir": str(DRIVE_RUN_BACKUP_DIR)', all_code)
        self.assertIn("backup_checkpoint_to_drive", all_code)
        self.assertIn("phones_for_text", all_code)


class ColabReviewControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data_dir = self.root / "data_v5"
        self.raw_dir = self.data_dir / "raw_audio"
        self.ctx_dir = self.root / "review_context"
        self.src_dir = self.root / "sources"
        self.raw_dir.mkdir(parents=True)
        self.src_dir.mkdir(parents=True)

        # Synthetic source WAV (12 seconds)
        self.src_a = self.src_dir / "src_a.wav"
        _write_sine_wav(self.src_a, duration_s=12.0, freq_hz=150.0, sr=16000, amp=0.22)

        # Synthetic clip WAVs
        clips_spec = [
            (
                "clip_01.wav",
                "Al và Abel nói về Anime Wiki.",
                1.0,
                3.5,
                ["english", "foreign_name", "check_music_noise_or_continuous_speech"],
                ["english", "foreign_name"],
                [],
                {"median_hz": 155.0, "p10_hz": 135.0, "p90_hz": 180.0, "contrast_db": 9.5, "floor_db": -30.0, "speech_db": -20.5, "window_hz": [[10, 150.0], [22, 165.0]]},
                0.86,
            ),
            (
                "clip_02.wav",
                "Giọng trầm nhẹ xuống cuối câu.",
                4.0,
                6.5,
                ["low", "fall"],
                ["low", "fall"],
                [],
                {"median_hz": 115.0, "p10_hz": 100.0, "p90_hz": 128.0, "prosody": ["low", "fall"], "level_range_db": 18.0},
                0.83,
            ),
            (
                "clip_03.wav",
                "Ủa! Thật vậy sao?!",
                7.0,
                9.5,
                ["high", "emphasis", "exclamation", "speaker_uncertain"],
                ["high", "emphasis"],
                [],
                {"median_hz": 240.0, "p10_hz": 210.0, "p90_hz": 275.0, "clipped_fraction": 0.002, "peak": 0.995},
                0.65,
            ),
            (
                "clip_04_bad.wav",
                "Đoạn bị lỗi cứng clipping.",
                9.6,
                11.6,
                ["check_cut_boundary"],
                [],
                ["silence_or_clipping"],
                {"median_hz": None, "clipped_fraction": 0.02, "peak": 1.0},
                0.80,
            ),
        ]

        self.queue = []
        for fname, text, start, end, flags, suggested, hard_errors, quality, sim in clips_spec:
            clip_path = self.raw_dir / fname
            _write_sine_wav(clip_path, duration_s=end - start, freq_hz=quality.get("median_hz") or 160.0)
            row = {
                "file_name": fname,
                "audio_path": str(clip_path),
                "source": "src_a.wav",
                "start": start,
                "end": end,
                "original_start": start,
                "original_end": end,
                "duration": end - start,
                "text": text,
                "display_text": text,
                "audio_sha256": digest(clip_path),
                "sample_rate": 16000,
                "channels": 1,
                "quality": quality,
                "flags": flags,
                "suggested_tags": suggested,
                "tags_require_review": True,
                "hard_errors": hard_errors,
                "speaker_similarity": sim,
                "speaker_cluster_id": 0,
                "review_status": "pending",
            }
            row["fingerprint"] = fingerprint(row)
            self.queue.append(row)

        (self.data_dir / "queue.json").write_text(json.dumps(self.queue, ensure_ascii=False, indent=2), encoding="utf-8")
        (self.data_dir / "recordings.json").write_text(
            json.dumps({"src_a.wav": str(self.src_a)}, ensure_ascii=False), encoding="utf-8"
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_controller(self, restore_session: bool = True) -> colab_review.ColabReviewController:
        return colab_review.ColabReviewController(
            data_dir=self.data_dir,
            context_dir=self.ctx_dir,
            restore_session=restore_session,
        )

    def test_filters_for_english_foreign_name_low_high_emphasis_and_warnings(self) -> None:
        ctrl = self._make_controller()
        self.assertEqual([r["file_name"] for r in ctrl.filter_rows(tag="english")], ["clip_01.wav"])
        self.assertEqual([r["file_name"] for r in ctrl.filter_rows(tag="foreign_name")], ["clip_01.wav"])
        self.assertEqual([r["file_name"] for r in ctrl.filter_rows(tag="low")], ["clip_02.wav"])
        self.assertEqual([r["file_name"] for r in ctrl.filter_rows(tag="high")], ["clip_03.wav"])
        self.assertEqual([r["file_name"] for r in ctrl.filter_rows(tag="emphasis")], ["clip_03.wav"])

        # Warning categories
        self.assertEqual([r["file_name"] for r in ctrl.filter_rows(warning_category="noise")], ["clip_01.wav"])
        self.assertIn("clip_03.wav", [r["file_name"] for r in ctrl.filter_rows(warning_category="clipping")])
        self.assertIn("clip_02.wav", [r["file_name"] for r in ctrl.filter_rows(warning_category="mic")])
        self.assertEqual([r["file_name"] for r in ctrl.filter_rows(warning_category="speaker")], ["clip_03.wav"])
        self.assertEqual([r["file_name"] for r in ctrl.filter_rows(warning_category="hard_errors")], ["clip_04_bad.wav"])

    def test_inspect_clip_context_plot_and_warnings(self) -> None:
        ctrl = self._make_controller()
        info = ctrl.inspect_clip("clip_01.wav", include_context=True, include_plot=True, context_sec=2.0)
        self.assertEqual(info["source"], "src_a.wav")
        self.assertEqual(info["original_start"], 1.0)
        self.assertEqual(info["original_end"], 3.5)
        self.assertTrue(info["context_audio"]["available"])
        self.assertTrue(Path(info["context_audio"]["path"]).is_file())
        self.assertAlmostEqual(info["context_audio"]["context_start"], 0.0, places=2)
        self.assertAlmostEqual(info["context_audio"]["context_end"], 5.5, places=2)
        self.assertTrue(info["warnings"]["noise"])
        self.assertTrue(info["warnings"]["tags_require_review"])
        self.assertEqual(info["text_preview"]["display_text"], "Al và Abel nói về Anime Wiki.")

        # Pitch & volume plot data + SVG + PNG (when matplotlib installed)
        plot_data = info["plot_data"]
        self.assertGreater(len(plot_data["times_s"]), 10)
        self.assertEqual(plot_data["median_hz"], 155.0)
        svg = colab_review.render_pitch_volume_svg(plot_data, title="clip_01.wav")
        self.assertIn("<svg", svg)
        png = colab_review.render_pitch_volume_plot(plot_data, title="clip_01.wav")
        if png is not None:
            self.assertTrue(png.startswith(b"\x89PNG"))

    def test_approve_reject_skip_recut_persistence_and_disconnect_recovery(self) -> None:
        ctrl = self._make_controller()

        # Approval blocks when checks/note/hard_errors fail
        with self.assertRaises(ValueError):
            ctrl.approve(
                "clip_01.wav",
                text="Al và Abel nói về Anime Wiki.",
                transcript_ok=True,
                speaker_ok=False,
                audio_ok=True,
                boundary_ok=True,
                reviewer="tester",
                note="Missing speaker check",
            )
        with self.assertRaises(ValueError):
            ctrl.approve(
                "clip_04_bad.wav",
                text="Đoạn bị lỗi cứng clipping.",
                transcript_ok=True,
                speaker_ok=True,
                audio_ok=True,
                boundary_ok=True,
                reviewer="tester",
                note="Should fail due to hard error",
            )

        # 1. Valid approval persists immediately to decisions.json and passes common.reviewed()
        approved = ctrl.approve(
            "clip_01.wav",
            text="Al và Abel nói về Anime Wiki.",
            transcript_ok=True,
            speaker_ok=True,
            audio_ok=True,
            boundary_ok=True,
            reviewer="nguoi_duyet",
            note="Đã nghe clip và ngữ cảnh nguồn, rõ ràng.",
        )
        self.assertTrue(reviewed(self.queue[0], approved))
        self.assertEqual(approved["fingerprint"], fingerprint(self.queue[0]))

        # 2. Reject persists immediately and is never approved
        rejected = ctrl.reject("clip_04_bad.wav", reviewer="nguoi_duyet", note="Clipping nặng.")
        self.assertEqual(rejected["decision"], "reject")
        self.assertFalse(reviewed(self.queue[3], rejected))

        # 3. Skip persists immediately and is never approved
        skipped = ctrl.skip("clip_02.wav", reviewer="nguoi_duyet", note="Nghe lại sau.")
        self.assertEqual(skipped["decision"], "skip")
        self.assertFalse(reviewed(self.queue[1], skipped))

        # 4. Suggest recut validates bounds and persists without approving
        with self.assertRaises(ValueError):
            ctrl.suggest_recut("clip_03.wav", new_start=7.0, new_end=7.5, text="Quá ngắn", reviewer="nguoi_duyet", note="bad")
        recut_dec = ctrl.suggest_recut(
            "clip_03.wav",
            new_start=6.8,
            new_end=9.7,
            text="Ủa! Thật vậy sao?!",
            reviewer="nguoi_duyet",
            note="Mở rộng mép 0.2s để không cụt âm.",
            execute=False,
        )
        self.assertEqual(recut_dec["decision"], "recut_suggested")
        self.assertFalse(reviewed(self.queue[2], recut_dec))
        self.assertEqual(recut_dec["recut_suggestion"]["suggested_start"], 6.8)
        self.assertEqual(recut_dec["recut_suggestion"]["suggested_end"], 9.7)

        # Simulate Colab disconnect & reconnect with a brand-new controller instance
        ctrl.set_filters(status="all", tag="english")
        reconnected = self._make_controller(restore_session=True)
        self.assertEqual(reconnected.reviewer, "nguoi_duyet")
        self.assertEqual(reconnected.filters["tag"], "english")
        summary = reconnected.progress_summary()
        self.assertEqual(summary["approve"], 1)
        self.assertEqual(summary["reject"], 1)
        self.assertEqual(summary["skip"], 1)
        self.assertEqual(summary["recut_suggested"], 1)
        self.assertEqual(summary["pending"], 0)
        self.assertEqual(reconnected.row_status(self.queue[0]), "approve")

    def test_fingerprint_mismatch_and_audio_tamper_and_frozen_release(self) -> None:
        ctrl = self._make_controller()
        ctrl.approve(
            "clip_01.wav",
            text="Al và Abel nói về Anime Wiki.",
            transcript_ok=True,
            speaker_ok=True,
            audio_ok=True,
            boundary_ok=True,
            reviewer="nguoi_duyet",
            note="Hợp lệ trước khi đổi queue.",
        )

        # Mutate text in queue.json -> invalidates fingerprint!
        mutated = json.loads((self.data_dir / "queue.json").read_text(encoding="utf-8"))
        mutated[0]["text"] = "Nội dung đã thay đổi sau khi duyệt."
        (self.data_dir / "queue.json").write_text(json.dumps(mutated, ensure_ascii=False), encoding="utf-8")
        reloaded = self._make_controller(restore_session=False)
        self.assertEqual(reloaded.row_status(mutated[0]), "stale")
        self.assertEqual(reloaded.progress_summary()["approve"], 0)
        self.assertEqual(reloaded.progress_summary()["stale"], 1)

        # Audio file tamper blocks approval
        _write_sine_wav(self.raw_dir / "clip_02.wav", duration_s=2.5, freq_hz=330.0)
        with self.assertRaisesRegex(ValueError, "Audio SHA-256 changed"):
            reloaded.approve(
                "clip_02.wav",
                text="Giọng trầm nhẹ xuống cuối câu.",
                transcript_ok=True,
                speaker_ok=True,
                audio_ok=True,
                boundary_ok=True,
                reviewer="nguoi_duyet",
                note="Audio đã bị sửa đổi.",
            )

        # Frozen release.json blocks all mutations
        (self.data_dir / "release.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "frozen"):
            reloaded.reject("clip_02.wav", reviewer="nguoi_duyet", note="Frozen")

    def test_auto_batch_approve_is_strictly_forbidden(self) -> None:
        ctrl = self._make_controller()
        self.assertFalse(colab_review.ALLOW_AUTO_BATCH_APPROVE)
        with self.assertRaises(PermissionError):
            ctrl.batch_approve(["clip_01.wav", "clip_02.wav"])
        with self.assertRaises(PermissionError):
            ctrl.auto_approve()

    def test_aac_in_mp3_context_falls_back_to_ffmpeg_when_soundfile_raises(self) -> None:
        # C1 regression: when soundfile is present (e.g., Colab/Py3.11) and sf.info raises
        # LibsndfileError on an AAC-in-MP3 file, extract_context_audio must fall through to ffmpeg.
        fake_mp3 = self.src_dir / "fake_aac.mp3"
        fake_mp3.write_bytes(b"not-a-libsndfile-format")
        ctrl = colab_review.ColabReviewController(
            data_dir=self.data_dir,
            context_dir=self.ctx_dir,
            recordings={"fake_aac.mp3": fake_mp3},
            restore_session=False,
        )
        row = {
            "file_name": "clip_aac.wav",
            "source": "fake_aac.mp3",
            "start": 5.0,
            "end": 7.5,
            "original_start": 5.0,
            "original_end": 7.5,
        }

        class _BrokenSF:
            @staticmethod
            def info(_path: str) -> None:
                raise RuntimeError("LibsndfileError: Format not recognised (AAC in MP3)")

        def _fake_ffmpeg_run(cmd: list[str], check: bool = True) -> None:
            out_wav = Path(cmd[-1])
            _write_sine_wav(out_wav, duration_s=1.0, freq_hz=200.0, sr=24000)

        with patch.object(colab_review, "sf", _BrokenSF), patch.object(
            colab_review.shutil, "which", return_value="ffmpeg"
        ), patch.object(colab_review.subprocess, "run", side_effect=_fake_ffmpeg_run) as mock_run:
            ctx = ctrl.extract_context_audio(row, context_sec=2.0)

        self.assertTrue(ctx["available"], f"Expected ffmpeg fallback to succeed, got: {ctx}")
        self.assertEqual(ctx["reader"], "ffmpeg")
        self.assertTrue(Path(ctx["path"]).is_file())
        self.assertEqual(mock_run.call_count, 1)

    def test_cross_file_audio_diagnostics_and_pitch_dict_contours(self) -> None:
        # C2 regression: verify categorize_warnings & compute_pitch_volume_data understand
        # real audio_diagnostics.py keys and pitch.py dict contours.
        row = {
            "file_name": "clip_schema.wav",
            "source": "src_a.wav",
            "start": 0.0,
            "end": 2.0,
            "duration": 2.0,
            "flags": [],
            "hard_errors": [],
            "diagnostics": {
                "measured": {
                    "clipping_rate": 0.004,
                    "clipping_count": 12,
                    "intra_utterance_level_range_db": 19.5,
                    "spectral_centroid_hz": 520.0,
                },
                "estimated": {
                    "dynamic_range_db": 9.2,
                    "reverb_suspected": True,
                    "background_music_suspected": True,
                    "overlap_speech_suspected": True,
                },
            },
            "quality": {
                "median_hz": 175.0,
                "energy_contour": {"times_s": [0.1, 0.5, 1.0], "rms_db": [-25.0, -18.0, -22.0], "hop_s": 0.02},
                "pitch_contour": {"times_s": [0.1, 0.5, 1.0], "f0_hz": [160.0, None, 195.0]},
            },
        }
        w = colab_review.categorize_warnings(row)
        self.assertTrue(any("clipping_rate" in x for x in w["clipping"]))
        self.assertTrue(any("clipping_count=12" in x for x in w["clipping"]))
        self.assertTrue(any("intra_utterance_level_range_db" in x for x in w["mic"]))
        self.assertTrue(any("reverb_suspected" in x for x in w["noise"]))
        self.assertTrue(any("background_music_suspected" in x for x in w["noise"]))
        self.assertTrue(any("overlap_speech_suspected" in x for x in w["noise"]))
        self.assertTrue(any("low_dynamic_range" in x for x in w["noise"]))

        pd = colab_review.compute_pitch_volume_data(row)
        self.assertEqual(pd["times_s"], [0.1, 0.5, 1.0])
        self.assertEqual(pd["volume_db"], [-25.0, -18.0, -22.0])
        self.assertEqual(pd["pitch_times_s"], [0.1, 1.0])
        self.assertEqual(pd["pitch_hz"], [160.0, 195.0])


class GitHygieneTests(unittest.TestCase):
    def test_no_forbidden_audio_dataset_cache_model_or_personal_files_in_git_status(self) -> None:
        violations = find_git_hygiene_violations(PROJECT)
        self.assertEqual(violations, [], f"Git hygiene violations detected: {violations}")


if __name__ == "__main__":
    unittest.main()
