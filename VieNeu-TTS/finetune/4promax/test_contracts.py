"""Focused tests for review gates, transcript integrity and source-block leakage."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from common import DATA, fingerprint, machine_screened, read_metadata, reviewed
from prepare import require_ready, select_rows
from train import verified_release


def row(name="clip.wav",start=100,end=105):
    return {"file_name":name,"text":"Một câu chính xác.","source":"3tieng13p_vocals.flac",
            "start":start,"end":end,"duration":end-start,"audio_sha256":"abc","hard_errors":[]}


def approve(r):
    return {"fingerprint":fingerprint(r),"decision":"approve","corrected_text":r["text"],
            "transcript_ok":True,"audio_ok":True,"speaker_ok":True,"boundary_ok":True,
            "reviewer":"listener","note":"Listened to clip and source context"}


class Contracts(unittest.TestCase):
    def test_repair_subtracts_old_data_and_keeps_eval_blocks_frozen(self):
        from repair_remaining import unused_intervals
        accepted=[{"source":"s","start":110,"end":120}]
        self.assertEqual(unused_intervals("s",100,130,accepted),[(100,110),(120,130)])
        self.assertEqual(unused_intervals("s",4810,4850,[]),[])
        self.assertEqual(unused_intervals("s",595,625,[]),[(620,625)])
        self.assertEqual(unused_intervals("s",110,120,accepted),[])

    def test_warm_start_requires_completed_compatible_isolated_adapter(self):
        import json
        from train import initializer_identity
        from common import BASE_REVISION
        with tempfile.TemporaryDirectory() as folder,patch("train.HOME",Path(folder)):
            parent=Path(folder)/"runs/parent"; adapter=parent/"best_adapter"
            adapter.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,"incomplete"):
                initializer_identity(adapter,32,"all")
            (parent/"complete.json").write_text("{}")
            (parent/"config.json").write_text(json.dumps({"rank":32,"target":"all","base_revision":BASE_REVISION}))
            (parent/"best.json").write_text(json.dumps({"step":848,"release_sha256":"parent"}))
            (adapter/"adapter_model.safetensors").write_bytes(b"weights")
            self.assertEqual(initializer_identity(adapter,32,"all")["parent_step"],848)
            with self.assertRaisesRegex(ValueError,"differs"):
                initializer_identity(adapter,64,"all")
            with self.assertRaisesRegex(ValueError,"isolated"):
                initializer_identity(Path(folder)/"training/full/best_adapter",32,"all")

    def test_long_text_limit_matches_ui_and_inference(self):
        from inference import MAX_TEXT_CHARS,validate_text
        validate_text("a"*18270)
        validate_text("a"*MAX_TEXT_CHARS)
        with self.assertRaisesRegex(ValueError,"vượt giới hạn"):
            validate_text("a"*(MAX_TEXT_CHARS+1))
        with self.assertRaisesRegex(ValueError,"chưa nhập"):
            validate_text(" \n ")

    def test_intentional_interjections_are_not_penalized_as_babble(self):
        from inference import effective_repetition_penalty
        self.assertEqual(effective_repetition_penalty("Ủa? Ủa…",1.3,"preserve"),1.05)
        self.assertEqual(effective_repetition_penalty("Tôi đã về nhà.",1.3,"preserve"),1.3)
        self.assertEqual(effective_repetition_penalty("Của, của tôi.",1.3,"preserve"),1.3)
        self.assertEqual(effective_repetition_penalty("Ủa? Ủa…",1.3,"off"),1.3)
        self.assertEqual(effective_repetition_penalty("Ủa, ủa!",1.0,"preserve"),1.0)
        with self.assertRaises(ValueError): effective_repetition_penalty("Ủa",1.3,"unknown")

    def test_reading_ui_does_not_offer_old_pilot_as_new_model(self):
        import json
        import ui
        with tempfile.TemporaryDirectory() as folder,patch("ui.HOME",Path(folder)):
            home=Path(folder)
            (home/"pipeline_status.json").write_text(json.dumps({"run":"new","stage":"training"}))
            (home/"active_model.json").write_text(json.dumps({"run":"pilot","supervised":True,"inference_smoke_passed":True}))
            self.assertFalse(ui.reading_status()[1]["interactive"])
            (home/"active_model.json").write_text(json.dumps({"run":"new","supervised":True,"inference_smoke_passed":True}))
            self.assertTrue(ui.reading_status()[1]["interactive"])
            (home/"active_model.json").write_text(json.dumps({"run":"new","supervised":True,"inference_smoke_passed":False}))
            self.assertFalse(ui.reading_status()[1]["interactive"])

    def test_full_listener_approval_rejects_duration_guards_and_overlap(self):
        from full_review import validate_interval
        validate_interval("source",100,105,[])
        for start,end in [(100,121),(100,100.5),(595,600),(601,610)]:
            with self.assertRaises(ValueError): validate_interval("source",start,end,[])
        with self.assertRaisesRegex(ValueError,"overlaps"):
            validate_interval("source",100,105,[{"source":"source","start":103,"end":107}])

    def test_recovery_never_accepts_disagreement_or_uncertain_words(self):
        from recover_data import consensus
        words=[{"probability":.95}]
        check={"mean_word_probability":.95,"min_word_probability":.3}
        evidence={"matching_fraction":.9}
        self.assertEqual(consensus(["đúng"],["đúng"],words,check,evidence),[])
        self.assertIn("parent_subclip_words_disagree",consensus(["đúng"],["sai"],words,check,evidence))
        self.assertIn("parent_word_uncertain",consensus(["đúng"],["đúng"],[{"probability":.1}],check,evidence))
        self.assertIn("subclip_word_uncertain",consensus(["đúng"],["đúng"],words,{**check,"min_word_probability":.1},evidence))
        self.assertIn("legacy_disagreement",consensus(["đúng"],["đúng"],words,check,{"matching_fraction":.5}))

    def test_short_asr_windows_have_unique_ownership_and_context(self):
        from full_data import asr_windows
        windows=list(asr_windows(125))
        self.assertEqual(windows,[(0,60,0,62),(60,120,58,122),(120,125,118,125)])
        for timestamp in [0,59.9,60,119.9,120,124.9]:
            self.assertEqual(sum(a<=timestamp<b for a,b,_,_ in windows),1)

    def test_legacy_override_requires_exact_high_confidence_consensus(self):
        import json
        import numpy as np
        from full_data import recut_acceptance
        evidence={"matching_fraction":.5,"first_word_matches":False,"last_word_matches":True}
        high={"mean_word_probability":.98,"min_word_probability":.6}
        expected=["một","câu","đúng"]
        self.assertTrue(recut_acceptance(expected,expected,high,evidence)[0])
        self.assertFalse(recut_acceptance(expected,["một","câu","sai"],high,evidence)[0])
        self.assertFalse(recut_acceptance(expected,expected,{**high,"min_word_probability":.19},evidence)[0])
        self.assertFalse(recut_acceptance(expected,expected,{**high,"mean_word_probability":.96},evidence)[0])
        result=recut_acceptance(expected,expected,{"mean_word_probability":np.float64(.98),
            "min_word_probability":np.float64(.6)},evidence)
        json.dumps(result)

    def test_boundary_search_never_uses_quiet_inside_adjacent_words(self):
        import numpy as np
        from full_data import natural_spans
        words=[{"start":.3,"end":1.4,"word":"Một."},
               {"start":1.42,"end":2.5,"word":"Hai."}]
        env=np.full(300,.1)
        env[:25]=0; env[128:139]=0; env[260:]=0
        spans,pending=natural_spans(words,env,3)
        self.assertEqual(len(spans),1)
        self.assertEqual(len(spans[0]["words"]),2)

    def test_pipe_transcript_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/"metadata.csv"
            p.write_text("file_name|text\nclip.wav|Một | câu, chính xác!\n",encoding="utf-8")
            self.assertEqual(read_metadata(p)[0]["text"],"Một | câu, chính xác!")

    def test_asr_is_not_approval(self):
        r = row()
        self.assertFalse(reviewed(r,None))
        d = approve(r)
        self.assertTrue(reviewed(r,d))
        for key in ("transcript_ok","audio_ok","speaker_ok","boundary_ok"):
            broken = {**d,key:False}
            self.assertFalse(reviewed(r,broken))

    def test_modified_audio_or_text_invalidates_review(self):
        r = row(); d = approve(r)
        for key in ("text","audio_sha256","source"):
            changed = {**r,key:"changed"}
            self.assertFalse(reviewed(changed,d))

    def test_hard_error_never_enters_training(self):
        r = {**row(),"hard_errors":["duration_outside_1_20"]}
        self.assertFalse(reviewed(r,approve(r)))

    def test_block_split_and_boundary_guards(self):
        rows = [row("train.wav",100,105),row("val.wav",4900,4905),
                row("held.wav",5500,5505),row("guard.wav",4795,4801)]
        for i,r in enumerate(rows): r["text"] += str(i)
        with patch("prepare.digest",return_value="abc"):
            selected,_ = select_rows(rows,{r["file_name"]:approve(r) for r in rows})
        self.assertEqual({r["file_name"]:r["split"] for r in selected},
                         {"train.wav":"train","val.wav":"validation","held.wav":"heldout"})

    def test_duplicate_transcript_cannot_leak(self):
        rows = [row("train.wav",100,105),row("val.wav",4900,4905)]
        with patch("prepare.digest",return_value="abc"):
            selected,_ = select_rows(rows,{r["file_name"]:approve(r) for r in rows})
        self.assertEqual(selected,[])

    def test_overlapping_approved_clips_block_build(self):
        rows = [row("a.wav",100,105),row("b.wav",104,108)]
        rows[1]["text"] = "Câu khác."
        with patch("prepare.digest",return_value="abc"):
            with self.assertRaisesRegex(ValueError,"Overlapping"):
                select_rows(rows,{r["file_name"]:approve(r) for r in rows})

    def test_empty_review_blocks_preparation(self):
        with self.assertRaises(ValueError): require_ready([])

    def test_missing_release_blocks_train_before_gpu(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch("train.DATA",Path(folder)):
                with self.assertRaisesRegex(ValueError,"No reviewed dataset release"):
                    verified_release()

    def test_inference_chunk_plan_preserves_punctuation_and_paragraphs(self):
        from inference import split_text
        text = "Anh hỏi: bạn đã về chưa? Tuyệt quá!\n\nTôi đã trở về nhà, và sẽ kể lại mọi chuyện; bạn đợi nhé."
        chunks,gaps = split_text(text,30)
        self.assertEqual(" ".join(text.split())," ".join(" ".join(chunks).split()))
        self.assertIn("para",gaps)
        self.assertEqual(len(gaps),len(chunks)-1)

    def test_question_and_exclamation_are_not_forced_to_periods(self):
        from text_pipeline import phones_for_text
        self.assertTrue(phones_for_text("Thật sao?").endswith("?"))
        self.assertTrue(phones_for_text("Tuyệt quá!").endswith("!"))

    def test_asr_flags_missing_final_words_and_extra_repetition(self):
        from inference import asr_signals
        self.assertIn("asr_final_words_mismatch_listen",asr_signals("Tôi đã trở về nhà.","Tôi đã trở về.")["warnings"])
        signals = asr_signals("Tôi đã về nhà.","Tôi đã về nhà. Tôi đã về nhà.")
        self.assertIn("asr_possible_repetition_listen",signals["warnings"])
        self.assertEqual(asr_signals("Tôi về nhà!","tôi về nhà.")["warnings"],[])

    def test_machine_screening_never_appears_as_human_approval(self):
        r=row()
        d={"fingerprint":fingerprint(r),"decision":"machine_accept","review_mode":"automatic_approximate",
           "speaker_source_confirmed_by_user":True,"asr_agreement_passed":True,"audio_screen_passed":True,
           "boundary_screen_passed":True,"corrected_text":r["text"],"human_clip_review":False}
        self.assertTrue(machine_screened(r,d))
        self.assertFalse(reviewed(r,d))
        self.assertFalse(machine_screened(r,{**d,"asr_agreement_passed":False}))

    def test_automatic_splits_follow_frozen_policy(self):
        import json
        rows=[row("train.wav",100,105),row("val.wav",4300,4305),row("held.wav",3700,3705)]
        decisions={}
        for i,r in enumerate(rows):
            r["text"] += str(i)
            decisions[r["file_name"]]={"fingerprint":fingerprint(r),"decision":"machine_accept",
                "review_mode":"automatic_approximate","speaker_source_confirmed_by_user":True,
                "asr_agreement_passed":True,"audio_screen_passed":True,"boundary_screen_passed":True,
                "corrected_text":r["text"],"human_clip_review":False}
        with tempfile.TemporaryDirectory() as folder:
            policy=Path(folder)/"screening_policy.json"
            policy.write_text(json.dumps({"validation_block_modulo":[7,8],"heldout_block_modulo":[6,9]}))
            with patch("prepare.DATA",Path(folder)),patch("prepare.digest",return_value="abc"):
                selected,_=select_rows(rows,decisions,automatic=True)
            self.assertEqual({r["file_name"]:r["split"] for r in selected},
                             {"train.wav":"train","val.wav":"validation","held.wav":"heldout"})
            policy.write_text(json.dumps({"validation_block_modulo":[7],"heldout_block_modulo":[7]}))
            with patch("prepare.DATA",Path(folder)):
                with self.assertRaisesRegex(ValueError,"overlapping"):
                    select_rows(rows,decisions,automatic=True)

    def test_domain_repairs_preserve_unrelated_words(self):
        from machine_data import repair
        text,edits=repair("Nanohoshi hỏi Rudyus. Lilia đang giặt rũ.")
        self.assertEqual(text,"Nanahoshi hỏi Rudeus. Lilia đang giặt giũ.")
        self.assertEqual(repair("Tôi nói rồi, trời vẫn đẹp.")[0],"Tôi nói rồi, trời vẫn đẹp.")

    def test_context_names_require_local_evidence(self):
        from full_data import repair_in_context
        self.assertEqual(repair_in_context("Rosie hỏi Siphi.","Roxy hỏi Sylphy.")[0],"Roxy hỏi Sylphy.")
        self.assertEqual(repair_in_context("Rosie hỏi Siphi.","Một người hỏi chuyện.")[0],"Rosie hỏi Siphi.")

    def test_natural_recut_never_slices_continuous_long_speech(self):
        import numpy as np
        from full_data import natural_spans
        words=[{"word":"từ","start":i*.5,"end":(i+1)*.5} for i in range(60)]
        spans,pending=natural_spans(words,np.full(3000,.2),30)
        self.assertEqual(spans,[])
        self.assertTrue(pending)
        self.assertEqual(pending[0]["end"],30)

    def test_natural_recut_has_bounded_nonoverlapping_spans(self):
        import numpy as np
        from full_data import natural_spans
        words=[{"word":"Một","start":.2,"end":1.}, {"word":"câu.","start":1.1,"end":2.},
               {"word":"Câu","start":2.4,"end":3.1},{"word":"khác!","start":3.2,"end":4.}]
        env=np.full(450,.2); env[:20]=.001; env[201:239]=.001; env[401:]=.001
        spans,pending=natural_spans(words,env,4.5)
        self.assertFalse(pending)
        self.assertTrue(spans)
        self.assertTrue(all(1<=s["end"]-s["start"]<=20 for s in spans))
        self.assertTrue(all(a["end"]<=b["start"] for a,b in zip(spans,spans[1:])))
        self.assertEqual(sum(len(s["words"]) for s in spans),len(words))

    def test_emotional_order_retains_every_training_row(self):
        from train import training_order
        rows=[{}, {"emotion_tokens":["ủa"]},{}]
        order=training_order(rows,42,0,3)
        self.assertEqual(sorted(order),[0,1,1,1,2])
        self.assertEqual(order,training_order(rows,42,0,3))
        self.assertEqual(sorted(training_order(rows,42,1,1)),[0,1,2])

    def test_fixed_anchor_uses_train_only_and_all_batch_items(self):
        import json
        import numpy as np
        import torch
        from common import digest
        from conditioning import load_anchor,move_batch
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"speaker_anchor.json"
            vector=np.zeros(192,np.float32); vector[0]=1
            path.write_text(json.dumps({"source_split":"train","speaker_embedding":vector.tolist()}))
            release={"conditioning":"fixed_train_speaker_anchor","files":{path.name:digest(path)}}
            with patch("conditioning.DATA",Path(folder)):
                anchor=load_anchor(release)
                batch=move_batch({"speaker_emb":torch.zeros(2,192)},anchor,device="cpu")
                self.assertTrue(torch.equal(batch["speaker_emb"][0],batch["speaker_emb"][1]))
                self.assertEqual(float(batch["speaker_emb"][0,0]),1)
                path.write_text(json.dumps({"source_split":"validation","speaker_embedding":vector.tolist()}))
                release["files"][path.name]=digest(path)
                with self.assertRaisesRegex(ValueError,"training data only"):
                    load_anchor(release)

    def test_pitch_drift_is_advisory_and_keeps_waveform_unchanged(self):
        from pitch import mark_pitch_drift
        rows=[{"pitch":{"median_hz":100},"warnings":[]},
              {"pitch":{"median_hz":100},"warnings":[]},
              {"pitch":{"median_hz":200},"warnings":[]}]
        result=mark_pitch_drift(rows)
        self.assertFalse(result["audio_pitch_modified"])
        self.assertTrue(rows[-1]["warnings"])

    def test_pyin_reports_tone_and_ignores_silence(self):
        import numpy as np
        from pitch import pitch_summary
        time=np.arange(16000)/16000
        result=pitch_summary(.15*np.sin(2*np.pi*160*time),16000)
        self.assertTrue(150 < result["median_hz"] < 170)
        self.assertIsNone(pitch_summary(np.zeros(16000),16000)["median_hz"])


if __name__ == "__main__":
    unittest.main()
