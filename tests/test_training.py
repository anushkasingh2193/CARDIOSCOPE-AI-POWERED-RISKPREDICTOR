import unittest

import pandas as pd

from cardioscope.training import split_then_resample


class TrainingSplitTests(unittest.TestCase):
    def test_resampling_sees_only_training_partition(self):
        features = pd.DataFrame({"value": range(10)})
        target = pd.Series([0, 1] * 5)

        class RecordingSampler:
            seen_rows = None

            def fit_resample(self, train_features, train_target):
                self.seen_rows = len(train_features)
                synthetic = pd.DataFrame({"value": [999]})
                synthetic_target = pd.Series([1])
                return (
                    pd.concat([train_features, synthetic], ignore_index=True),
                    pd.concat([train_target, synthetic_target], ignore_index=True),
                )

        sampler = RecordingSampler()
        train_features, test_features, train_target, test_target = split_then_resample(
            features,
            target,
            sampler,
            test_size=0.2,
            random_state=42,
        )

        self.assertEqual(8, sampler.seen_rows)
        self.assertEqual(2, len(test_features))
        self.assertEqual(9, len(train_features))
        self.assertIn(999, train_features["value"].tolist())
        self.assertNotIn(999, test_features["value"].tolist())
        self.assertEqual(len(train_features), len(train_target))
        self.assertEqual(len(test_features), len(test_target))


if __name__ == "__main__":
    unittest.main()
