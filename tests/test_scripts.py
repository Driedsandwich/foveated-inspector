"""Keep development selection isolated from the held-out surfaces."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts.run_eval import resized_truth, tune_on_dev


class ScriptTests(unittest.TestCase):
    def test_tuning_never_evaluates_test_entries(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            (root / "manifest.json").write_text(json.dumps({"images": [
                {"image": "development.jpg", "split": "dev"},
                {"image": "held_out.jpg", "split": "test"}]}))
            seen = []

            def evaluate(bench, entries, methods, budgets, size, config):
                seen.extend(entries)
                return [{"recall": 0.5, "false_positives": 2}]

            with patch("scripts.run_eval.evaluate_entries", side_effect=evaluate):
                config, history = tune_on_dev(root, limit=2, out_dir=root / "tuning")
            self.assertEqual(len(history), 8)
            self.assertTrue(seen)
            self.assertTrue(all(item["split"] == "dev" for item in seen))
            self.assertEqual(config.positive_threshold, config.detection_threshold)


    def test_a_defect_below_the_criterion_at_every_scale_is_not_called_visible(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            labels = np.zeros((400, 400), np.uint16)
            labels[100:110, 100:110] = 1
            labels[200:300, 200:300] = 2
            cv2.imwrite(str(root / "labels.png"), labels)
            entry = {"image": "a.jpg", "labels": "labels.png", "defects": [
                {"id": 1, "kind": "spot", "visible_at": 0.5}, {"id": 2, "kind": "spot", "visible_at": 0.25}]}
            _, defects = resized_truth(root, entry, (100, 100))
            self.assertLess(defects[0]["area_px"], 40)
            self.assertEqual([d["visible_at"] for d in defects], ["none", 0.5])

if __name__ == "__main__":
    unittest.main()