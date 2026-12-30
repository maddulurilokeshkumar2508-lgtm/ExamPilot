from flask import Flask, render_template, request
from pathlib import Path
import pandas as pd
import joblib

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "best_readiness_model.pkl"

# Load the original trained model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
model_name = saved_data["model_name"]
features = saved_data["feature_columns"]

# Recover valid answers from the trained encoder
preprocessor = model.named_steps["preprocessor"]

categorical_columns = next(
    columns
    for name, transformer, columns in preprocessor.transformers_
    if name == "categorical"
)

encoder = (
    preprocessor.named_transformers_["categorical"]
    .named_steps["encoder"]
)

options = {
    column: categories.tolist()
    for column, categories in zip(
        categorical_columns,
        encoder.categories_
    )
}

if set(options) != set(features):
    raise ValueError("Model input schema does not match.")

# Display the form and generate predictions
@app.route("/", methods=["GET", "POST"])
def home():

    answers = {}
    errors = []
    prediction = None
    probabilities = []

    if request.method == "POST":

        # Validate every answer
        for feature in features:

            values = request.form.getlist(feature)

            if len(values) != 1:
                errors.append(
                    f"Select one answer for: {feature}"
                )
                continue

            value = values[0]

            if value not in options[feature]:
                errors.append(
                    f"Invalid answer for: {feature}"
                )
                continue

            answers[feature] = value

        # Predict only when all inputs are valid
        if not errors:

            try:
                student_data = pd.DataFrame(
                    [answers],
                    columns=features
                )

                prediction = str(
                    model.predict(student_data)[0]
                )

                scores = model.predict_proba(
                    student_data
                )[0]

                probabilities = [
                    {
                        "category": str(category),
                        "score": round(float(score) * 100, 2)
                    }
                    for category, score in zip(
                        model.classes_,
                        scores
                    )
                ]

                probabilities.sort(
                    key=lambda item: item["score"],
                    reverse=True
                )

            except Exception:
                app.logger.exception("Prediction failed")

                errors.append(
                    "Prediction could not be completed. "
                    "Please try again."
                )

                prediction = None
                probabilities = []

    return render_template(
        "index.html",
        features=features,
        options=options,
        answers=answers,
        errors=errors,
        prediction=prediction,
        probabilities=probabilities,
        model_name=model_name
    ), 400 if errors and any(
        feature not in answers for feature in features
    ) else 500 if errors else 200


@app.errorhandler(413)
def too_large(error):
    return "Request is too large.", 413


if __name__ == "__main__":
    app.run(debug=False)