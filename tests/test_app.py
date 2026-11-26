import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app  # noqa: E402

SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
VIRGINICA = {"sepal_length": 6.5, "sepal_width": 3.0, "petal_length": 5.5, "petal_width": 2.0}


class IrisAppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.app = create_app({"TESTING": True, "DATABASE": Path(self.tmp.name) / "test.db"})
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def test_health(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "ok")

    def test_api_predicts_correct_species(self):
        self.assertEqual(self.client.post("/api/predict", json=SETOSA).get_json()["species"], "setosa")
        self.assertEqual(self.client.post("/api/predict", json=VIRGINICA).get_json()["species"], "virginica")

    def test_api_response_shape(self):
        data = self.client.post("/api/predict", json=SETOSA).get_json()
        self.assertEqual(set(data), {"species", "confidence", "probabilities"})
        self.assertAlmostEqual(sum(data["probabilities"].values()), 100, delta=0.5)

    def test_api_rejects_bad_input(self):
        bad_cases = [
            {},                                 # missing fields
            {**SETOSA, "petal_width": "abc"},   # not a number
            {**SETOSA, "sepal_length": 99},     # out of range
            {**SETOSA, "sepal_width": -1},      # negative
        ]
        for payload in bad_cases:
            resp = self.client.post("/api/predict", json=payload)
            self.assertEqual(resp.status_code, 400, payload)
            self.assertIn("error", resp.get_json())

    def test_api_rejects_non_json(self):
        self.assertEqual(self.client.post("/api/predict", data="hello").status_code, 400)

    def test_form_prediction_page(self):
        resp = self.client.post("/", data=SETOSA)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Setosa", resp.data)

    def test_form_shows_error(self):
        resp = self.client.post("/", data={**SETOSA, "petal_length": "x"})
        self.assertIn(b"must be a number", resp.data)

    def test_history_saved_and_cleared(self):
        self.client.post("/api/predict", json=SETOSA)
        self.assertIn(b"Setosa", self.client.get("/history").data)
        self.client.post("/history/clear")
        self.assertIn(b"No predictions yet", self.client.get("/history").data)

    def test_unknown_api_route_is_json_404(self):
        resp = self.client.get("/api/nope")
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.get_json(), {"error": "Not found"})


if __name__ == "__main__":
    unittest.main()
