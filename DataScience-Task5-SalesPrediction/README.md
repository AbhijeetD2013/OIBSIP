# OIBSIP Data Science Internship — Task 5: Sales Prediction Using Python

## Objective

Predict Sales from advertising expenditure across TV, Radio, and Newspaper channels.

## Dataset

Place the classic `Advertising.csv` file in `data/`. Expected columns: `TV`, `Radio`, `Newspaper`, `Sales`. Verify the dataset source and column names before use. If redistribution is not permitted by the source, do not commit the dataset to GitHub; include source/download instructions instead.

## Setup (Windows PowerShell / VS Code)

1. Open this project folder in VS Code.
2. Open Terminal → New Terminal.
3. Create an environment: `py -3.11 -m venv .venv_sales`
4. Activate: `.\.venv_sales\Scripts\Activate.ps1`
5. Install: `python -m pip install -r requirements.txt`
6. Open `notebooks/OIBSIP_Task5_Sales_Prediction.ipynb`.
7. Select `.venv_sales` as the Jupyter kernel.
8. Run cells from top to bottom and complete the interpretation sections using your actual outputs.

## Run the Python script

From the project root: `python sales_prediction.py`

## Models and evaluation

- Linear Regression baseline
- Random Forest Regressor
- MAE, RMSE, and R²
- Pairplot, three scatter plots, correlation heatmap, actual-vs-predicted plots, residual plot
- Linear Regression coefficients and Random Forest feature importance when applicable

## Submission

Save the notebook with outputs visible. Include source code, README, and relevant output files. Do not invent metric values or observations; run the analysis and explain the results you obtain.
