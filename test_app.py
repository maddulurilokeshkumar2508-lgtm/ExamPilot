import unittest
import pandas as pd

from app import app, features, options, model


class ExamPilotTests(unittest.TestCase):

    def setUp(self):

        self.client = app.test_client()

        self.answers = {
            feature: options[feature][0]
            for feature in features
        }

    def test_homepage(self):

        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
    def test_css(self):

        response = self.client.get("/static/style.css")

        try:
            self.assertEqual(response.status_code, 200)
        finally:
            response.close()
    

    def test_valid_prediction(self):

        response = self.client.post(
            "/",
            data=self.answers
        )

        expected = model.predict(
            pd.DataFrame(
                [self.answers],
                columns=features
            )
        )[0]

        self.assertEqual(response.status_code, 200)

        self.assertIn(
            f"<h2>{expected}</h2>",
            response.get_data(as_text=True)
        )

    def test_missing_input(self):

        answers = self.answers.copy()
        answers.pop(features[0])

        response = self.client.post("/", data=answers)

        self.assertEqual(response.status_code, 400)

    def test_invalid_input(self):

        answers = self.answers.copy()
        answers[features[0]] = "Invalid Answer"

        response = self.client.post("/", data=answers)

        self.assertEqual(response.status_code, 400)

    def test_empty_form(self):

        response = self.client.post("/", data={})

        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)