import unittest
import tempfile
import os
from pathlib import Path
from unittest.mock import patch
import numpy as np
from pitch import pitch_summary, describe_recordings
from import_recordings import assess, speech_range
from text_pipeline import spoken_form


class ReviewTests(unittest.TestCase):
    def test_pitch_and_gain(self):
        sr = 16000
        t = np.arange(sr)/sr
        wave = np.concatenate([amp*np.sin(2*np.pi*f*t) for amp,f in
                               [(.25,120),(.05,190),(.25,120)]]).astype('float32')
        q = pitch_summary(wave,sr)
        self.assertGreater(q['rise_st'],5)
        self.assertLess(q['fall_st'],-5)
        self.assertGreater(speech_range(wave,sr),10)
        self.assertFalse(assess(wave,sr)[2])
        self.assertTrue(assess(np.ones(sr),sr)[2])

    def test_source_relative(self):
        rows = [dict(source=s, flags=[], quality=dict(median_hz=f*k))
                for s,f in [('a',110),('b',190)] for k in [.7,1,1.6]]
        for result in describe_recordings(rows).values():
            self.assertEqual(result['counts']['low'],1)
            self.assertEqual(result['counts']['high'],1)
            self.assertEqual(result['counts']['listen_pitch_jump'],1)

    def test_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'map.json'
            p.write_text('{"Al":"A ru","Al Smith":"full"}')
            with patch.dict(os.environ,V4_PRONUNCIATION=str(p)):
                self.assertEqual(spoken_form('Al, Abel [Al] Al Smith'), 'A ru, Abel [Al] full')
