import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_FOLDER = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(SCRIPT_FOLDER, "MathforAIML.csv")
OUTPUT_FOLDER = os.path.join(SCRIPT_FOLDER, "MAIML_Graphs")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

COLUMN_MAP = {
    "How interested are you in Mathematics for AIML?": "SubjectInterest",
    "How often do you participate in Mathematics for AIML classes?": "Participation",
    "How often do you ask questions or clear doubts during class?": "QuestionAsking",
    "How often do you answer questions asked by the instructor?": "Answering",
    "How engaging do you find the instructor's teaching style?": "TeachingEngagement",
    "How clearly does the instructor explain concepts?": "ConceptClarity",
    "How difficult do you find the overall Mathematics for AIML syllabus?": "SyllabusDifficulty",
    "Which teaching methods are commonly used in this class?": "CurrentTeachingMethods",
    "Which teaching methods would encourage you to participate more?": "PreferredTeachingMethods",
    "What is the biggest factor affecting your participation in this class?": "ParticipationFactor",
    "What was your score in the Mathematics for AIML Mid-Semester Examination (Survey will remain anonymous)?": "MidSemMarks",
    "Which topics were hectic in this semester?": "HecticTopics",
    "What changes would you suggest to make Mathematics for AIML classes more engaging and interactive?": "Suggestions",
}

FREQUENCY_MAP = {"Never": 1, "Rarely": 2, "Sometimes": 3, "Often": 4, "Very Often": 5}
DIFFICULTY_MAP = {"Very Easy": 1, "Easy": 2, "Moderate": 3, "Difficult": 4, "Very Difficult": 5}
RATING_COLUMNS = [
    "SubjectInterest", "Participation", "QuestionAsking", "Answering",
    "TeachingEngagement", "ConceptClarity", "SyllabusDifficulty",
]
FIVE_POINT_COLUMNS = {"Participation", "QuestionAsking", "Answering", "SyllabusDifficulty"}
PREDICTOR_COLUMNS = [
    "SubjectInterest", "Participation", "QuestionAsking", "Answering",
    "TeachingEngagement", "ConceptClarity", "SyllabusDifficulty",
]
NUMERIC_COLUMNS = PREDICTOR_COLUMNS + ["MidSemMarks"]
EXPECTED_COLUMNS = [
    "Timestamp", *PREDICTOR_COLUMNS, "CurrentTeachingMethods", "PreferredTeachingMethods",
    "ParticipationFactor", "MidSemMarks", "HecticTopics", "Suggestions",
]

HECTIC_TOPIC_OPTIONS = [
    "Foundations of Mathematics (Sets, Relations, Logic and Functions)",
    "Growth of Functions",
    "Overfitting and Underfitting",
    "Graphs and Graph Representations",
    "Probability Theory and Random Variables",
    "Probability Distributions (Binomial and Normal)",
    "Mean",
    "Variance and Correlation",
    "Hypothesis Testing and p-values",
    "Linear Algebra (Vectors and Matrices)",
    "Linear Dependence and Independence",
    "Norms",
    "Distance and Similarity Measures",
    "Eigenvalues and Eigenvectors",
    "Principal Component Analysis (PCA)",
    "Singular Value Decomposition (SVD)",
    "Linear Discriminant Analysis (LDA)",
    "Least Squares Regression",
    "Loss Functions and Error Minimization",
    "Gradient Descent",
    "Regularization",
    "Model Evaluation Metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC)",
    "Cross-Validation",
    "Model Interpretability",
    "None of the above",
]

CATEGORY_LABELS = {
    "Participation": {1: "Never", 2: "Rarely", 3: "Sometimes", 4: "Often", 5: "Very Often"},
    "QuestionAsking": {1: "Never", 2: "Rarely", 3: "Sometimes", 4: "Often", 5: "Very Often"},
    "Answering": {1: "Never", 2: "Rarely", 3: "Sometimes", 4: "Often", 5: "Very Often"},
    "SyllabusDifficulty": {1: "Very Easy", 2: "Easy", 3: "Moderate", 4: "Difficult", 5: "Very Difficult"},
}


def save_bar_chart(counts, title, xlabel, ylabel, filename, horizontal=False, rotation=0):
    if counts is None or counts.empty:
        print(f"Skipping {title}: no responses available.")
        return
    size = (11, max(5, 0.38 * len(counts))) if horizontal else (10, 6)
    plt.figure(figsize=size)
    counts.sort_values().plot(kind="barh") if horizontal else counts.plot(kind="bar")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if not horizontal:
        plt.xticks(rotation=rotation, ha="right" if rotation else "center")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, filename), dpi=300, bbox_inches="tight")
    plt.close()


def split_multiselect(series):
    values = series.dropna().astype(str)
    items = values.str.split(",").explode().str.strip()
    return items[items.ne("") & items.str.lower().ne("nan")]


def load_and_clean_data():
    data = pd.read_csv(INPUT_PATH)
    print("Original dataset shape:", data.shape)
    data.columns = data.columns.str.strip()
    data = data.dropna(axis=1, how="all")
    data = data.dropna(axis=0, how="all").drop_duplicates().copy()
    data = data.rename(columns=COLUMN_MAP)

    for column in data.select_dtypes(include=["object", "str"]).columns:
        data[column] = data[column].map(lambda value: value.strip() if isinstance(value, str) else value)

    for column in ["SubjectInterest", "TeachingEngagement", "ConceptClarity", "MidSemMarks"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    for column in ["Participation", "QuestionAsking", "Answering"]:
        data[column] = data[column].map(FREQUENCY_MAP)
    data["SyllabusDifficulty"] = data["SyllabusDifficulty"].map(DIFFICULTY_MAP)
    data.loc[~data["MidSemMarks"].between(0, 25), "MidSemMarks"] = np.nan
    data = data.drop(columns=["Email address"], errors="ignore")

    missing = [column for column in EXPECTED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}\nFound columns: {data.columns.tolist()}")
    data.to_csv(os.path.join(OUTPUT_FOLDER, "Cleaned_MAIML_Data.csv"), index=False)
    return data


def create_rating_summaries(data):
    rows = []
    for column in RATING_COLUMNS:
        mean = data[column].mean()
        if column in FIVE_POINT_COLUMNS:
            mean *= 2
        rows.append({
            "Factor": column,
            "AverageOutOf10": round(mean, 2),
            "ValidResponses": int(data[column].count()),
        })
    summary = pd.DataFrame(rows)
    print("\n========== AVERAGE SURVEY RATINGS (OUT OF 10) ==========")
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(OUTPUT_FOLDER, "Average_Survey_Ratings_Out_of_10.csv"), index=False)

    stats = data[NUMERIC_COLUMNS].describe().T.round(2)
    stats.to_csv(os.path.join(OUTPUT_FOLDER, "Descriptive_Statistics.csv"))
    print("\n========== DESCRIPTIVE STATISTICS (ORIGINAL SCALES) ==========")
    print(stats)
    return summary


def create_rating_charts(data):
    for column in RATING_COLUMNS:
        values = data[column].dropna()
        if column in CATEGORY_LABELS:
            counts = values.map(CATEGORY_LABELS[column]).value_counts()
            counts = counts.reindex(list(CATEGORY_LABELS[column].values())).dropna()
            xlabel = column
        else:
            counts = values.value_counts().sort_index()
            xlabel = "Rating (Out of 10)"
        save_bar_chart(counts, f"{column} Response Distribution", xlabel,
                       "Number of Students", f"{column}_Distribution.png")


def create_timestamp_charts(data):
    timestamps = pd.to_datetime(data["Timestamp"], dayfirst=True, errors="coerce")
    if not timestamps.notna().any():
        return
    response_dates = timestamps.dt.date.value_counts().sort_index()
    response_dates.index = response_dates.index.astype(str)
    save_bar_chart(response_dates, "Survey Responses by Date", "Date", "Number of Responses",
                   "Responses_By_Date.png", rotation=35)
    response_hours = timestamps.dt.hour.value_counts().sort_index()
    save_bar_chart(response_hours, "Survey Responses by Hour", "Hour of Day", "Number of Responses",
                   "Responses_By_Hour.png")
    print("\nResponses by date:\n", response_dates)


def create_categorical_summaries(data):
    current_methods = split_multiselect(data["CurrentTeachingMethods"]).value_counts()
    print("\n========== CURRENT TEACHING METHODS ==========")
    print(current_methods)
    current_methods.rename_axis("TeachingMethod").to_csv(
        os.path.join(OUTPUT_FOLDER, "Current_Teaching_Methods.csv"))
    save_bar_chart(current_methods, "Teaching Methods Currently Used", "Number of Selections",
                   "Teaching Method", "Current_Teaching_Methods.png", horizontal=True)

    topic_counts = pd.Series(0, index=HECTIC_TOPIC_OPTIONS, dtype=int)
    for response in data["HecticTopics"].dropna().astype(str):
        for topic in HECTIC_TOPIC_OPTIONS:
            if topic in response.strip():
                topic_counts.loc[topic] += 1
    topic_counts = topic_counts[topic_counts.gt(0)].sort_values(ascending=False)
    print("\n========== HECTIC TOPICS ==========")
    print(topic_counts)
    topic_counts.rename_axis("Topic").to_csv(os.path.join(OUTPUT_FOLDER, "Hectic_Topics_Frequency.csv"))
    save_bar_chart(topic_counts, "Most Frequently Reported Hectic Topics", "Number of Selections",
                   "Topic", "Hectic_Topics.png", horizontal=True)

    participation_factors = data["ParticipationFactor"].dropna().value_counts()
    print("\n========== FACTORS AFFECTING PARTICIPATION ==========")
    print(participation_factors)
    participation_factors.rename_axis("ParticipationFactor").to_csv(
        os.path.join(OUTPUT_FOLDER, "Participation_Factors.csv"))
    save_bar_chart(participation_factors, "Factors Affecting Student Participation", "Number of Students",
                   "Factor", "Participation_Factors.png", horizontal=True)


def save_verbatim_responses(data, column, filename, heading):
    responses = data[[column]].dropna().copy()
    responses = responses[responses[column].astype(str).str.strip().ne("")]
    responses.insert(0, "ResponseNumber", range(1, len(responses) + 1))
    responses.to_csv(os.path.join(OUTPUT_FOLDER, filename), index=False)
    print(f"\n========== {heading} ==========")
    for number, response in enumerate(responses[column], start=1):
        print(f"{number}. {response}")


def create_marks_summary(data):
    marks = data["MidSemMarks"].dropna()
    print("\n========== MID-SEMESTER MARKS (OUT OF 25) ==========")
    print("Valid responses:", len(marks))
    if marks.empty:
        return
    print("Mean:", round(marks.mean(), 2))
    print("Median:", round(marks.median(), 2))
    print("Mode:", marks.mode().tolist())
    print("Standard deviation:", round(marks.std(), 2))
    print("Minimum:", marks.min())
    print("Maximum:", marks.max())

    plt.figure(figsize=(9, 6))
    plt.hist(marks, bins=7, edgecolor="black")
    plt.title("Distribution of Mid-Semester Marks")
    plt.xlabel("Marks (Out of 25)")
    plt.ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "Marks_Distribution.png"), dpi=300, bbox_inches="tight")
    plt.close()


def create_correlations(data):
    columns = RATING_COLUMNS + ["MidSemMarks"]
    matrix = data[columns].corr(method="spearman")
    print("\n========== SPEARMAN CORRELATION MATRIX ==========")
    print(matrix.round(3))
    matrix.to_csv(os.path.join(OUTPUT_FOLDER, "Correlation_Matrix.csv"))

    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1,
                center=0, linewidths=0.5, square=True)
    plt.title("Spearman Correlation Heatmap")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "Correlation_Heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()

    with_marks = matrix["MidSemMarks"].drop("MidSemMarks").sort_values(ascending=False)
    with_marks.rename_axis("Factor").to_csv(
        os.path.join(OUTPUT_FOLDER, "Correlation_With_Marks.csv"), header=["SpearmanCorrelation"])
    print("\n========== FACTOR CORRELATION WITH MARKS ==========")
    print(with_marks.round(3))


def compare_regression_models(data):
    regression_data = data[PREDICTOR_COLUMNS + ["MidSemMarks"]].dropna().copy()
    x = regression_data[PREDICTOR_COLUMNS]
    y = regression_data["MidSemMarks"]
    print("\n========== REGRESSION MODEL COMPARISON ==========")
    print("Complete observations:", len(regression_data))
    print("Predictors:", len(PREDICTOR_COLUMNS))
    if len(regression_data) < 10:
        print("Too few complete observations for a meaningful model comparison; regression skipped.")
        return None

    cv = LeaveOneOut()
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=[1.0, 10.0, 100.0]))
    raw_predictions = cross_val_predict(model, x, y, cv=cv)
    y_values = y.to_numpy(dtype=float)

    ordinary_model = LinearRegression().fit(x, y)
    ordinary_training_predictions = ordinary_model.predict(x)
    model.fit(x, y)
    ridge_training_predictions = model.predict(x)

    baseline_predictions = np.empty(len(y), dtype=float)
    for train_indices, test_indices in cv.split(x):
        baseline_predictions[test_indices[0]] = y_values[train_indices].mean()

    result_rows = [
        {
            "Evaluation": "Ordinary multiple regression — training fit",
            "MAE": mean_absolute_error(y, ordinary_training_predictions),
            "RMSE": np.sqrt(mean_squared_error(y, ordinary_training_predictions)),
            "R2": r2_score(y, ordinary_training_predictions),
        },
        {
            "Evaluation": "Ridge — training fit",
            "MAE": mean_absolute_error(y, ridge_training_predictions),
            "RMSE": np.sqrt(mean_squared_error(y, ridge_training_predictions)),
            "R2": r2_score(y, ridge_training_predictions),
        },
        {
            "Evaluation": "Ridge — nested LOOCV, raw",
            "MAE": mean_absolute_error(y, raw_predictions),
            "RMSE": np.sqrt(mean_squared_error(y, raw_predictions)),
            "R2": r2_score(y, raw_predictions),
        },
        {
            "Evaluation": "Mean baseline — LOOCV",
            "MAE": mean_absolute_error(y, baseline_predictions),
            "RMSE": np.sqrt(mean_squared_error(y, baseline_predictions)),
            "R2": r2_score(y, baseline_predictions),
        },
    ]
    results = pd.DataFrame(result_rows)
    results.to_csv(os.path.join(OUTPUT_FOLDER, "Regression_Model_Comparison.csv"), index=False)
    predictions_data = pd.DataFrame({
        "ActualMarks": y.to_numpy(),
        "RidgeRaw": raw_predictions,
    }, index=regression_data.index)
    predictions_data.to_csv(os.path.join(OUTPUT_FOLDER, "LOOCV_Predictions.csv"), index_label="ResponseIndex")
    print("Ordinary multiple regression — training fit only:")
    print(results.iloc[[0]].round(3).to_string(index=False))
    print("Ridge regression — training fit only:")
    print(results.iloc[[1]].round(3).to_string(index=False))
    print("Nested LOOCV — held-out evaluation:")
    print(results.iloc[[2]].round(3).to_string(index=False))
    print("Mean baseline — held-out LOOCV evaluation:")
    print(results.iloc[[3]].round(3).to_string(index=False))

    scaler = model.named_steps["standardscaler"]
    ridge = model.named_steps["ridgecv"]
    print("Ridge alpha selected on full data:", ridge.alpha_)

    minimum = min(y.min(), raw_predictions.min())
    maximum = max(y.max(), raw_predictions.max())
    plt.figure(figsize=(8, 6))
    plt.scatter(y, raw_predictions)
    plt.plot([minimum, maximum], [minimum, maximum], linestyle="--")
    plt.title("Actual vs Nested LOOCV-Predicted Mid-Semester Marks (Ridge)")
    plt.xlabel("Actual Marks")
    plt.ylabel("LOOCV-Predicted Marks")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, "Actual_vs_Predicted.png"), dpi=300, bbox_inches="tight")
    plt.close()

    coefficients = ridge.coef_ / scaler.scale_
    intercept = ridge.intercept_ - np.dot(coefficients, scaler.mean_)
    terms = [f"{intercept:.4f}"]
    terms.extend(
        f"({coefficient:.4f} * {feature})"
        for feature, coefficient in zip(PREDICTOR_COLUMNS, coefficients)
    )
    print("Fitted equation: MidSemMarks = " + " + ".join(terms))
    coefficient_path = os.path.join(OUTPUT_FOLDER, "Regression_Coefficients.csv")
    coefficient_plot_path = os.path.join(OUTPUT_FOLDER, "Regression_Coefficients.png")
    coefficient_data = pd.Series(coefficients, index=PREDICTOR_COLUMNS, name="Coefficient")
    coefficient_data.to_csv(coefficient_path)
    plt.figure(figsize=(9, 6))
    coefficient_data.sort_values().plot(kind="barh")
    plt.title("Ridge Coefficients (fit on all responses)")
    plt.xlabel("Regression Coefficient")
    plt.ylabel("Survey Factors")
    plt.tight_layout()
    plt.savefig(coefficient_plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    return results


def main():
    data = load_and_clean_data()
    print("\n========== DATA CLEANING REPORT ==========")
    print("Responses after duplicate removal:", len(data))
    print("Missing values by column:\n", data.drop(columns=["Timestamp"]).isna().sum())

    rating_summary = create_rating_summaries(data)
    create_rating_charts(data)
    create_timestamp_charts(data)
    create_categorical_summaries(data)
    save_verbatim_responses(data, "PreferredTeachingMethods", "Preferred_Teaching_Methods_Verbatim.csv",
                            "PREFERRED TEACHING METHODS (VERBATIM)")
    save_verbatim_responses(data, "Suggestions", "Suggestions_Verbatim.csv", "STUDENT SUGGESTIONS (VERBATIM)")
    create_marks_summary(data)
    create_correlations(data)
    compare_regression_models(data)

    valid_marks = data["MidSemMarks"].dropna()
    print("\n========== FINAL SUMMARY ==========")
    print("Total responses:", len(data))
    print("Valid marks responses:", len(valid_marks))
    print("Average marks:", round(valid_marks.mean(), 2) if not valid_marks.empty else "N/A")
    print("\nAverage Survey Ratings (all displayed out of 10):")
    for _, row in rating_summary.iterrows():
        print(f"{row['Factor']}: {row['AverageOutOf10']:.2f}/10 (n={row['ValidResponses']})")
    print("\nAll graphs and analysis files saved in:", OUTPUT_FOLDER)
    print("===================================")

if __name__ == "__main__":
    main()
