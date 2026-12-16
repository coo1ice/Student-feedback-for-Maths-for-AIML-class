# Student Feedback Analysis for Mathematics for AIML

This project analyzes a Mathematics for AIML course feedback survey and provides an exploratory Ridge regression estimate of mid-semester marks.

## Setup

1. Install Python 3.10 or newer.
2. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Place your survey export beside the Python files and name it `MathforAIML.csv`.

The CSV is intentionally excluded from this repository because it contains student-level survey data and may include identifying information. Keep it local and ensure the column headers match the expected Google Forms export.

## Run the analysis

```powershell
python feedbackmaiml.py
```

The script writes cleaned summaries, charts, and separate training and nested LOOCV regression metrics under `MAIML_Graphs/`.

## Run the marks predictor

```powershell
python midsem_predictor.py
```

The predictor refits Ridge regression from the current CSV on each run, reports pooled LOOCV metrics, prints the fitted equation, and prompts for survey ratings. Its estimate is exploratory; it should not be treated as a reliable or causal prediction.

Generated reports, charts, cleaned data, caches, and the raw survey export are excluded from version control.
