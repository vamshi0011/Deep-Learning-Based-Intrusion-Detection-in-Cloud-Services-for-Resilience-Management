import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiment import attack_scores, evaluate
from generate_datasets import generate_data, write_splits


class ScoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        write_splits(generate_data(100), self.root)

    def test_class_order(self):
        model = SimpleNamespace(
            classes_=["Normal", "Attack"],
            predict_proba=lambda x: np.array([[0.2, 0.8]]),
        )
        np.testing.assert_array_equal(attack_scores(model, None), [0.8])

    def test_export_preserves_row_order_and_includes_threshold(self):
        def constant(x, labels, holdout):
            return np.full(len(holdout), 0.5)

        result = evaluate("example", constant, self.root, scores=True)
        for row in result.itertuples():
            train, test = row.split.split("/")
            actual = pd.read_csv(self.root / f"test_{test}.csv").attack_type
            exported = pd.read_csv(self.root / f"example_scores_{train}.csv")
            self.assertEqual(exported.columns.tolist(), ["label", "score"])
            self.assertEqual(exported.label.tolist(), actual.tolist())
            self.assertTrue((exported.score == 0.5).all())
            self.assertEqual(row.accuracy, (actual == "Attack").mean())

    def test_invalid_scores(self):
        for value in (np.nan, -0.1, 1.1, np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluate(
                    "bad",
                    lambda x, y, h: np.full(len(h), value),
                    self.root,
                    scores=True,
                )
