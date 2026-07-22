"""Small, dependency-light checks for the portfolio release."""

from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from compare_methods import mask_region_grow, metrics  # noqa: E402
from evaluate import overlap_metrics  # noqa: E402


class PipelineSmokeTest(unittest.TestCase):
    def test_region_growing_returns_a_nonempty_mask(self):
        image = np.asarray(Image.open(ROOT / "data/images/case_01.jpg").convert("L"))
        mask = mask_region_grow(image, 427.042, 225.186)
        self.assertEqual(mask.shape, image.shape)
        self.assertGreater(mask.sum(), 1000)
        self.assertGreater(metrics(mask)["equivalent_diameter_mm"], 0)

    def test_identical_masks_score_one(self):
        mask = np.array([[False, True], [True, False]])
        result = overlap_metrics(mask, mask)
        self.assertEqual(result["dice"], 1.0)
        self.assertEqual(result["iou"], 1.0)


if __name__ == "__main__":
    unittest.main()
