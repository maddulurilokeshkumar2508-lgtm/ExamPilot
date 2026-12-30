# ExamPilot

## Student Exam Readiness Prediction Using Flask

Machine Learning Internship - Task 12  
Voidmain Technologies

## Project Objective

ExamPilot converts a previously approved machine learning
model into an interactive Flask web application that
estimates student examination readiness.

## Dataset

- Student examination preparation survey
- 250 respondents
- 14 input features
- 5 readiness categories

## Machine Learning Model

- Random Forest Classifier
- Previously trained in Task 5
- Original preprocessing pipeline preserved
- Model saved and loaded using Joblib
- No additional model training performed

Original project:
https://github.com/maddulurilokeshkumar2508-lgtm/Student_Exam_Readiness_Classification

## Application Features

- Interactive student assessment form
- Input validation
- Readiness prediction
- Model score visualization
- Error handling
- Responsive web interface
- Automated application testing

## Technologies Used

- Python
- Flask
- HTML and CSS
- Pandas
- Scikit-learn
- Joblib

## Project Structure

```text
ExamPilot/
├── models/
│   └── best_readiness_model.pkl
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── app.py
├── test_app.py
├── requirements.txt
└── README.md
```

## Installation

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

## Run the Application

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Application Testing

```bash
python test_app.py
```

Tests cover homepage loading, CSS loading, valid predictions,
missing inputs, invalid inputs and empty forms.

## Limitations

- The model was trained on a small survey dataset.
- Predictions are experimental estimates.
- Model scores do not guarantee examination success.
- Generalization to other student populations is unverified.
- The original model was selected using test F1-score,
  so its reported performance may be optimistic.
- Application tests verify software functionality,
  not predictive accuracy.

## Developer

Madduluri Lokesh Kumar

Machine Learning Internship  
Voidmain Technologies
## Online Deployment

Hosting platform: Render

- Service type: Web Service
- Runtime: Python 3.14
- Build command:

```bash
pip install -r requirements.txt
```

- Start command:

```bash
gunicorn --bind 0.0.0.0:$PORT --workers 1 app:app
```

The application loads the existing trained model at startup.
The original survey dataset is not required during deployment.