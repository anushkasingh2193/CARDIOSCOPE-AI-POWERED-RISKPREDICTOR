import unittest

from cardioscope.core import MODEL_SHA256, load_model_metrics


class ModelMetadataTests(unittest.TestCase):
    def test_metrics_are_bound_to_the_retrained_model(self):
        metrics = load_model_metrics()

        self.assertEqual(MODEL_SHA256, metrics["model_sha256"])
        self.assertEqual(1753, metrics["test_rows"])

    def test_metrics_disclose_that_model_is_not_predictive(self):
        metrics = load_model_metrics()

        self.assertAlmostEqual(0.5079830148619957, metrics["roc_auc"])
        self.assertAlmostEqual(0.23089171974522293, metrics["recall"])
        self.assertFalse(metrics["clinically_validated"])


if __name__ == "__main__":
    unittest.main()
