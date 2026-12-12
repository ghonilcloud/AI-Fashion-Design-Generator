import unittest

from experiments.human_eval import krippendorff_nominal


class KrippendorffTest(unittest.TestCase):
    def test_perfect_agreement(self):
        self.assertAlmostEqual(krippendorff_nominal([["llm", "llm"], ["direct", "direct", "direct"]]), 1.0)

    def test_hand_computed(self):
        # 2 raters, 4 units: n_a = 3, n_b = 5, n = 8, disagreements = 2 -> alpha = 1 - 7 * 2 / 30
        units = [["a", "a"], ["a", "b"], ["b", "b"], ["b", "b"]]
        self.assertAlmostEqual(krippendorff_nominal(units), 1 - 14 / 30)


if __name__ == "__main__":
    unittest.main()
