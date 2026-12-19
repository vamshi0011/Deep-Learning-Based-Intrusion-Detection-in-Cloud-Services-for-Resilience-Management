import unittest

import numpy as np
from tensorflow import keras

from intrusion_gan import augment, network, train_gan


class GanTests(unittest.TestCase):
    def setUp(self):
        keras.utils.set_random_seed(42)
        self.x = np.random.default_rng(42).random((10, 4))

    def test_both_networks_update(self):
        gen, disc = network(4, 4), network(4, 1)
        initial = [model.get_weights() for model in (gen, disc)]
        train_gan(gen, disc, self.x, steps=2)
        for model, before in zip((gen, disc), initial):
            self.assertTrue(any(
                np.any(a != b) for a, b in zip(before, model.get_weights())
            ))

    def test_only_minority_rows_added(self):
        labels = np.array(["Normal"] * 7 + ["Attack"] * 3)
        features, targets = augment(self.x, labels)
        np.testing.assert_array_equal(features[:10], self.x)
        np.testing.assert_array_equal(targets, [*labels, *(["Attack"] * 4)])
        self.assertEqual(features.shape, (14, 4))
