import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiment import evaluate, preprocess_data
from generate_datasets import generate_data, write_splits
from intrusion_dbn import predict


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.frame = generate_data(100)

    def test_partitions_are_complete_and_disjoint(self):
        write_splits(self.frame.assign(row_id=range(100)), self.root)
        for size in (80, 70, 60, 50):
            train = pd.read_csv(self.root / f"train_{size}.csv")
            test = pd.read_csv(self.root / f"test_{100-size}.csv")
            self.assertEqual((len(train), len(test)), (size, 100-size))
            self.assertCountEqual([*train.row_id, *test.row_id], range(100))

    def test_unseen_category_and_extreme_values(self):
        train, test = self.root / "train.csv", self.root / "test.csv"
        self.frame.to_csv(train, index=False)
        self.frame.iloc[:2].to_csv(test, index=False)
        original = preprocess_data(train, test)[0]
        self.frame.iloc[:2].assign(service="NEW", duration=999999).to_csv(test, index=False)
        fitted, holdout, *_ = preprocess_data(train, test)
        np.testing.assert_array_equal(original, fitted)
        self.assertEqual(fitted.shape[1], holdout.shape[1])
        self.assertTrue(((holdout >= 0) & (holdout <= 1)).all())

    def test_metrics_and_saved_output(self):
        write_splits(self.frame, self.root)
        result = evaluate("dbn", predict, self.root)
        self.assertEqual(list(result.split), ["80/20", "70/30", "60/40", "50/50"])
        self.assertTrue(result.iloc[:, 1:].apply(lambda s: s.between(0, 1)).all().all())
        pd.testing.assert_frame_equal(
            result, pd.read_csv(self.root / "dbn_results_comparison.csv")
        )

    def test_missing_data(self):
        with self.assertRaisesRegex(FileNotFoundError, "generate_datasets"):
            evaluate("dbn", predict, self.root)
