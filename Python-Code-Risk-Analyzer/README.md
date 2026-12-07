# Python Code Risk Analyzer

This repository contains the original project notebook and the Python code exported from each notebook cell.

## Project overview

A Python code-risk analysis prototype that combines:
- Hugging Face SecurityEval dataset loading and preparation
- Abstract Syntax Tree (AST) feature extraction
- Random Forest classification with scikit-learn
- Overall and line-level risk indicators
- Rule-based checks
- Suggested test cases
- A Gradio interface for interactive analysis

## Repository structure

```text
Python-Code-Risk-Analyzer/
├── Python_Code_Risk_Analyzer.ipynb
├── all_notebook_code.py
├── README.md
├── requirements.txt
├── .gitignore
└── src/
    ├── 01_dataset_preparation.py
    ├── 02_ast_feature_extraction.py
    ├── 03_random_forest_training.py
    ├── 04_overall_and_line_risk_analysis.py
    ├── 05_analysis_and_test_case_suggestions.py
    ├── 06_rule_based_risk_detection.py
    └── 07_gradio_application.py
```

## Technologies

Python, AST, Hugging Face Datasets, Pandas, NumPy, scikit-learn, Random Forest, Matplotlib, Seaborn, Joblib, Gradio, Pygments, and Google Colab.

## Run the project

The notebook is the primary runnable workflow. Run its cells from top to bottom in Google Colab or Jupyter.

Install dependencies first:

```bash
pip install -r requirements.txt
```

The first notebook cell downloads `s2e-lab/SecurityEval` from Hugging Face and therefore requires internet access. Later cells create intermediate data/model files that are used by subsequent cells.

You can also open the notebook directly in Google Colab by uploading `Python_Code_Risk_Analyzer.ipynb`.

## Important notes

- The scripts in `src/` are direct exports of the notebook code cells. They preserve the notebook's original code; they are not a refactored standalone package. Run the notebook cells in order because later cells use files and variables created earlier.
- The safe examples in the notebook are a small set of manually written functions, repeated to balance the dataset.
- Static-analysis indicators and model scores can produce false positives and false negatives. A score is not proof that code is exploitable or safe.
- Suggested test cases are recommendations; the notebook does not automatically execute them.
- The notebook's branch-coverage display is an estimate implemented in the original code and should not be interpreted as measured test coverage.
- Do not execute untrusted source code merely because this tool labels it low risk.

## Disclaimer

For educational use and preliminary code review only. This project does not replace professional security testing or dedicated static-analysis tools.
