import unittest

import cv2
import numpy as np

from experiments.metrics.structure import SIZE, compare


def _sketch(shift: int = 0) -> np.ndarray:
    img = np.full((SIZE, SIZE), 255, np.uint8)
    pts = np.array([[200, 100], [312, 100], [360, 420], [152, 420]]) + shift  # A-line "dress"
    cv2.polylines(img, [pts], True, 0, 2)
    cv2.line(img, (256 + shift, 100 + shift), (256 + shift, 420 + shift), 0, 1)  # centre seam
    return img


def _render(sketch: np.ndarray) -> np.ndarray:
    """Fake render: grey background, coloured garment filled inside the sketch outline, dark outline."""
    rgb = np.full((SIZE, SIZE, 3), 150, np.uint8)
    contours, _ = cv2.findContours((sketch < 200).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, (200, 60, 90), cv2.FILLED)
    rgb[sketch < 200] = 20
    return rgb


class StructureMetricTests(unittest.TestCase):
    def test_identical_structure_scores_perfect(self):
        m = compare(_sketch(), _render(_sketch()))
        self.assertGreater(m["silhouette_iou"], 0.95)
        self.assertGreater(m["boundary_f1"], 0.9)
        self.assertLess(m["chamfer_px"], 2.0)

    def test_outline_with_gap_still_fills(self):
        # Pilot case (Dress-01): the render's outline broke for ~10 px at the shoulder and the fill collapsed.
        rgb = np.full((SIZE, SIZE, 3), 150, np.uint8)
        pts = np.array([[216, 100], [312, 100], [360, 420], [152, 420], [200, 100]])
        cv2.polylines(rgb, [pts], False, (20, 20, 20), 2)  # open between (200,100) and (216,100)
        self.assertGreater(compare(_sketch(), rgb)["silhouette_iou"], 0.9)

    def test_garment_as_bright_as_its_background_is_still_seen(self):
        # First full run: a pink garment on a pink background had no edges in greyscale and scored ~0.
        contours, _ = cv2.findContours((_sketch() < 200).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rgb = np.full((SIZE, SIZE, 3), 150, np.uint8)
        cv2.drawContours(rgb, contours, -1, (230, 100, 198), cv2.FILLED)  # luminance 150, like the background
        self.assertGreater(compare(_sketch(), rgb)["silhouette_iou"], 0.95)

    def test_blank_render_scores_zero(self):
        m = compare(_sketch(), np.full((SIZE, SIZE, 3), 150, np.uint8))
        self.assertEqual(m["silhouette_iou"], 0.0)
        self.assertEqual(m["boundary_f1"], 0.0)

    def test_small_shift_keeps_tolerant_f1_but_breaks_exact_iou(self):
        # Why exact edge IoU was near zero in the original paper: a 2 px offset destroys it.
        m = compare(_sketch(), _render(_sketch(shift=2)))
        self.assertGreater(m["boundary_f1"], 0.8)
        self.assertLess(m["edge_iou"], 0.2)

    def test_wrong_garment_scores_lower(self):
        other = np.full((SIZE, SIZE), 255, np.uint8)
        cv2.circle(other, (256, 300), 60, 0, 2)
        good, bad = compare(_sketch(), _render(_sketch())), compare(_sketch(), _render(other))
        self.assertLess(bad["silhouette_iou"], good["silhouette_iou"] / 2)
        self.assertLess(bad["boundary_f1"], good["boundary_f1"] / 2)


if __name__ == "__main__":
    unittest.main()
