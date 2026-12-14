import unittest

import pandas as pd

from experiments.build_prompts import MANIFEST
from experiments.human_eval import SCALE, design_sets, krippendorff_interval, read_ratings, within_sketch_rho


class FormDesignTest(unittest.TestCase):
    def setUp(self):
        self.key = design_sets(pd.read_csv(MANIFEST), seed=0)

    def test_every_set_has_each_backbone_and_strategy_once_at_one_scale(self):
        self.assertEqual(self.key["set"].nunique(), 14)
        for _, s in self.key.groupby("set"):
            self.assertEqual((s["model_key"].nunique(), s["prompt_strategy"].nunique(), s[SCALE].nunique()), (3, 3, 1))

    def test_each_profile_is_rated_once_at_each_scale(self):
        sets = self.key.drop_duplicates("set")
        self.assertTrue((sets.groupby(["kansei_profile", SCALE]).size() == 1).all())
        self.assertEqual(sets["kansei_profile"].nunique(), 7)
        self.assertEqual(sets["sketch_id"].nunique(), 7)

    def test_strategies_are_balanced_over_backbones(self):
        counts = self.key.groupby(["model_key", "prompt_strategy"]).size()
        self.assertEqual((len(counts), counts.min(), counts.max()), (9, 4, 5))

    def test_form_export_maps_to_the_hidden_condition(self):
        resp = pd.DataFrame({"Which describes you best?": ["Fashion design student", "Student in another field"],
                             "Q1 (S01): How well ...? [B]": ["4", "2"], "Q3: How useful ...?": [5, 3]})
        r = read_ratings(resp, self.key)
        b = self.key[(self.key["set"] == "S01") & (self.key["letter"] == "B")].iloc[0]
        self.assertEqual(r["rating"].tolist(), [4, 2])
        self.assertEqual(r["fashion_rater"].tolist(), [True, False])
        self.assertEqual(set(r["model_key"]), {b["model_key"]})


class WithinSketchRhoTest(unittest.TestCase):
    def test_ignores_differences_between_sketches(self):
        # perfectly ordered inside every sketch, while the sketch averages run the other way
        both = pd.DataFrame([{"sketch_id": s, "x": i - 100 * s, "y": i + 100 * s} for s in range(7) for i in range(6)])
        rho, p = within_sketch_rho(both, "x", "y", n_perm=2000)
        self.assertAlmostEqual(rho, 1.0)
        self.assertLess(p, 0.001)

    def test_constant_ratings_give_nan(self):
        both = pd.DataFrame({"sketch_id": [0, 0, 1, 1], "x": [3, 3, 3, 3], "y": [1, 2, 3, 4]})
        self.assertTrue(pd.isna(within_sketch_rho(both, "x", "y")[0]))


class KrippendorffTest(unittest.TestCase):
    def test_perfect_agreement(self):
        self.assertAlmostEqual(krippendorff_interval([[1, 1], [4, 4, 4]]), 1.0)

    def test_published_example(self):
        # Krippendorff's standard 4-observer example (12 units, missing values): interval alpha = 0.849
        units = [[1, 1, 1], [2, 2, 3, 2], [3, 3, 3, 3], [3, 3, 3, 3], [2, 2, 2, 2], [1, 2, 3, 4], [4, 4, 4, 4],
                 [1, 1, 2, 1], [2, 2, 2, 2], [5, 5, 5], [1, 1], [3]]
        self.assertAlmostEqual(krippendorff_interval(units), 0.849, places=3)


if __name__ == "__main__":
    unittest.main()
