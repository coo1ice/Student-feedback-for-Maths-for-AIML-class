import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SCRIPT_FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_FOLDER, "MathforAIML.csv")
PREDICTOR_COLUMNS = [
    "SubjectInterest",
    "Participation",
    "QuestionAsking",
    "Answering",
    "TeachingEngagement",
    "ConceptClarity",
    "SyllabusDifficulty",
]
FREQUENCY_MAP = {"Never": 1, "Rarely": 2, "Sometimes": 3, "Often": 4, "Very Often": 5}
DIFFICULTY_MAP = {"Very Easy": 1, "Easy": 2, "Moderate": 3, "Difficult": 4, "Very Difficult": 5}
ALPHAS = [1.0, 10.0, 100.0]


def load_training_data():
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    data = data.drop_duplicates().copy()

    rename_map = {
        "How interested are you in Mathematics for AIML?": "SubjectInterest",
        "How often do you participate in Mathematics for AIML classes?": "Participation",
        "How often do you ask questions or clear doubts during class?": "QuestionAsking",
        "How often do you answer questions asked by the instructor?": "Answering",
        "How engaging do you find the instructor's teaching style?": "TeachingEngagement",
        "How clearly does the instructor explain concepts?": "ConceptClarity",
        "How difficult do you find the overall Mathematics for AIML syllabus?": "SyllabusDifficulty",
        "What was your score in the Mathematics for AIML Mid-Semester Examination (Survey will remain anonymous)?": "MidSemMarks",
    }
    data = data.rename(columns=rename_map)

    required_columns = PREDICTOR_COLUMNS + ["MidSemMarks"]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"The CSV is missing required columns: {missing_columns}")

    for column in ["SubjectInterest", "TeachingEngagement", "ConceptClarity", "MidSemMarks"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in ["Participation", "QuestionAsking", "Answering"]:
        data[column] = data[column].astype("string").str.strip().map(FREQUENCY_MAP)
    data["SyllabusDifficulty"] = data["SyllabusDifficulty"].astype("string").str.strip().map(DIFFICULTY_MAP)
    data.loc[~data["MidSemMarks"].between(0, 25), "MidSemMarks"] = np.nan

    training_data = data[required_columns].dropna().copy()
    return training_data


def build_model():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))


def print_equation(model):
    ridge = model.named_steps["ridgecv"]
    print("\nCURRENT RIDGE EQUATION")
    print("Predicted mid-sem marks =")
    print(f"  {ridge.intercept_:.4f}")
    for feature, coefficient in zip(PREDICTOR_COLUMNS, ridge.coef_):
        print(f"  {coefficient:+.4f} × {feature}")
    print(f"Regularization (alpha): {ridge.alpha_:g}")


def print_validation(model, x, y):
    predictions = cross_val_predict(model, x, y, cv=LeaveOneOut())
    mae = mean_absolute_error(y, predictions)
    rmse = np.sqrt(mean_squared_error(y, predictions))
    r2 = r2_score(y, predictions)
    print("\nMODEL CHECK — LEAVE-ONE-OUT CROSS-VALIDATION")
    print("Raw Ridge predictions:")
    print(f"  Mean absolute error (MAE):  {mae:>6.3f} marks")
    print(f"  Root mean squared error:    {rmse:>6.3f} marks")
    print(f"  R-squared:                  {r2:>6.3f}")
    return predictions


def prompt_for_prediction(model):
    print("\nENTER SURVEY RATINGS")
    print("Use 1–10 for interest, teaching engagement, and concept clarity.")
    print("Use 1–5 for participation, question asking, answering, and syllabus difficulty.\n")
    values = {}
    scale_limits = {
        "SubjectInterest": (1, 10),
        "Participation": (1, 5),
        "QuestionAsking": (1, 5),
        "Answering": (1, 5),
        "TeachingEngagement": (1, 10),
        "ConceptClarity": (1, 10),
        "SyllabusDifficulty": (1, 5),
    }
    for feature in PREDICTOR_COLUMNS:
        minimum, maximum = scale_limits[feature]
        while True:
            try:
                value = float(input(f"{feature} ({minimum}-{maximum}): "))
                if minimum <= value <= maximum:
                    values[feature] = value
                    break
            except ValueError:
                pass
            print(f"Enter a number between {minimum} and {maximum}.")

    row = pd.DataFrame([values], columns=PREDICTOR_COLUMNS)
    prediction = float(model.predict(row)[0])
    prediction = float(np.clip(prediction, 0, 25))
    print("\nPREDICTION")
    print(f"Ridge estimate: {prediction:.2f} / 25")
    print("Treat this as an exploratory estimate based on the current survey data.")


def main():
    data = load_training_data()
    if len(data) < 10:
        raise ValueError(f"Only {len(data)} complete usable responses found; at least 10 are required.")

    x = data[PREDICTOR_COLUMNS]
    y = data["MidSemMarks"]
    model = build_model()

    print("=" * 58)
    print("MID-SEMESTER MARKS PREDICTOR")
    print("=" * 58)
    print(f"Training responses: {len(data)}")
    print_validation(model, x, y)
    model.fit(x, y)
    print_equation(model)
    print("\n" + "-" * 58)
    prompt_for_prediction(model)


if __name__ == "__main__":
    main()
