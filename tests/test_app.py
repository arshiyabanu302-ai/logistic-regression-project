"""Automated tests for the Insurance Prediction Flask app and training pipeline."""

import unittest

from app import app
from train_model import validate_target_for_logistic_regression
import pandas as pd


class InsuranceAppTestCase(unittest.TestCase):
    """Test Flask routes, validation, predictions, and target suitability checks."""

    def setUp(self):
        self.client = app.test_client()

    def test_home_page_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Insurance Purchase Predictor", html)
        self.assertIn("Customer Age", html)
        self.assertIn("Predict", html)
        self.assertIn("Reset", html)

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["features"], ["age"])
        self.assertEqual(data["target"], "bought_insurance")

    def test_predict_young_age_unlikely(self):
        response = self.client.post("/predict", json={"age": 22})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["prediction"], 0)
        self.assertEqual(data["label"], "Unlikely to Buy Insurance")
        self.assertIsNotNone(data["probabilities"])
        self.assertGreater(data["probabilities"]["not_buy"], data["probabilities"]["buy"])

    def test_predict_older_age_likely(self):
        response = self.client.post("/predict", json={"age": 55})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["prediction"], 1)
        self.assertEqual(data["label"], "Likely to Buy Insurance")
        self.assertIsNotNone(data["probabilities"])
        self.assertGreater(data["probabilities"]["buy"], data["probabilities"]["not_buy"])

    def test_predict_outside_training_range_includes_note(self):
        response = self.client.post("/predict", json={"age": 80})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIsNotNone(data["range_note"])

    def test_predict_error_handling(self):
        for bad_payload in [{}, {"age": ""}, {"age": "abc"}, {"age": -5}, {"age": 150}]:
            response = self.client.post("/predict", json=bad_payload)
            self.assertEqual(response.status_code, 400)
            data = response.get_json()
            self.assertIn("error", data)

    def test_continuous_target_rejected(self):
        continuous = pd.Series([1200.5, 2345.75, 1890.2, 4120.9, 3050.1], name="charges")
        suitable, message = validate_target_for_logistic_regression(continuous)
        self.assertFalse(suitable)
        self.assertIn("continuous", message.lower())


if __name__ == "__main__":
    unittest.main()
