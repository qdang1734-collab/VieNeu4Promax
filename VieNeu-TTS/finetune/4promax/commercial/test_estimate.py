import copy
import unittest
from estimate import estimate


class EstimateTests(unittest.TestCase):
    def setUp(self):
        self.job = {"unique_audio_seconds":1800,"approved_audio_seconds":1200,"planned_optimizer_steps":100}
        self.profile = {"calibrated":True,"benchmark_id":"synthetic-unit-test",
            "rtf":{k:[1,2] for k in ("decode","clean","context_asr","clip_asr","qa","encode")},
            "seconds_per_optimizer_step":[1,2],
            "fixed_seconds":{k:[0,0] for k in ("validation","merge_eval_pack","startup")}}

    def test_serial_sum_and_unknown_review(self):
        result = estimate(self.job,self.profile)
        self.assertEqual(result["machine_seconds"],[9100,18200])
        self.assertIsNone(result["full_order_seconds"])

    def test_order_requires_all_ranges(self):
        self.job.update({"human_review_seconds":[10,20],"customer_response_seconds":[0,30],"rework_seconds":[0,40]})
        self.assertEqual(estimate(self.job,self.profile)["full_order_seconds"],[9110,18290])

    def test_no_denoise_charge_when_bypassed(self):
        self.job["denoise_fraction"] = 0
        self.assertEqual(estimate(self.job,self.profile)["stage_seconds"]["clean"],[0,0])

    def test_reject_uncalibrated(self):
        self.profile["calibrated"] = False
        with self.assertRaises(ValueError): estimate(self.job,self.profile)

    def test_reject_invalid_numbers_and_durations(self):
        for key,value in (("unique_audio_seconds",1799),("approved_audio_seconds",2000),
                          ("planned_optimizer_steps",1.5),("denoise_fraction",2),
                          ("approved_audio_seconds",float("nan"))):
            job = copy.deepcopy(self.job); job[key]=value
            with self.assertRaises(ValueError): estimate(job,self.profile)


if __name__ == "__main__": unittest.main()
