"""
OASIS INFOBYTE — Data Science Internship
Task 5: Sales Prediction Using Python

Run from this project folder:
    python sales_prediction.py

Place Advertising.csv in data/ with columns TV, Radio, Newspaper, Sales.
"""
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "Advertising.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid")


def load_data(path):
    """Load the CSV, standardise columns, and perform basic data cleaning."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Put Advertising.csv in the data folder."
        )
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip()
    data.drop(
        columns=[c for c in data.columns if c.lower().startswith("unnamed")],
        inplace=True, errors="ignore"
    )
    data.columns = [c.strip().title() for c in data.columns]
    required = ["Tv", "Radio", "Newspaper", "Sales"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}; expected {required}.")
    data = data[required].copy()
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    return data.dropna().drop_duplicates().reset_index(drop=True)


def save_eda_plots(data):
    """Save the required EDA charts to the outputs folder."""
    data.hist(bins=20, figsize=(12, 8), edgecolor="black")
    plt.suptitle("Distribution of Advertising Features and Sales", y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_distributions.png", dpi=150)
    plt.close()

    grid = sns.pairplot(data, diag_kind="hist")
    grid.fig.suptitle("Advertising Spend and Sales Pairplot", y=1.02)
    grid.savefig(OUTPUT_DIR / "advertising_pairplot.png", dpi=150)
    plt.close("all")

    for channel in ["Tv", "Radio", "Newspaper"]:
        plt.figure(figsize=(7, 4))
        sns.regplot(data=data, x=channel, y="Sales", scatter_kws={"alpha": 0.65})
        plt.title(f"Sales vs. {channel} Advertising Spend")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"sales_vs_{channel.lower()}.png", dpi=150)
        plt.close()

    plt.figure(figsize=(7, 5))
    sns.heatmap(data.corr(), annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
    plt.title("Advertising and Sales Correlation Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()


def main():
    df = load_data(DATA_PATH)
    print("Dataset shape:", df.shape)
    print("\\nData types:\\n", df.dtypes)
    print("\\nMissing values:\\n", df.isna().sum())
    print("\\nDuplicate rows:", df.duplicated().sum())
    print("\\nDescriptive statistics:\\n", df.describe().T)

    save_eda_plots(df)

    features = ["Tv", "Radio", "Newspaper"]
    X, y = df[features], df["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300, random_state=RANDOM_STATE, min_samples_leaf=2
        )
    }

    rows, predictions = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R2 Score": r2_score(y_test, pred)
        })

        plt.figure(figsize=(6, 5))
        sns.scatterplot(x=y_test, y=pred, alpha=0.75)
        low, high = min(float(y_test.min()), float(np.min(pred))), max(float(y_test.max()), float(np.max(pred)))
        plt.plot([low, high], [low, high], "--", color="red")
        plt.title(f"Actual vs Predicted — {name}")
        plt.xlabel("Actual Sales")
        plt.ylabel("Predicted Sales")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"actual_vs_predicted_{name.lower().replace(' ', '_')}.png", dpi=150)
        plt.close()

    results = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    results.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\\nMODEL COMPARISON\\n", results.to_string(index=False))

    best_name = results.iloc[0]["Model"]
    best_model = models[best_name]
    residuals = y_test.to_numpy() - np.asarray(predictions[best_name])

    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=predictions[best_name], y=residuals, alpha=0.75)
    plt.axhline(0, linestyle="--", color="red")
    plt.title(f"Residual Plot — {best_name}")
    plt.xlabel("Predicted Sales")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "best_model_residual_plot.png", dpi=150)
    plt.close()

    coef = pd.DataFrame({"Channel": features, "Coefficient": models["Linear Regression"].coef_})
    coef.to_csv(OUTPUT_DIR / "linear_regression_coefficients.csv", index=False)

    plt.figure(figsize=(7, 4))
    sns.barplot(data=coef, x="Coefficient", y="Channel")
    plt.title("Linear Regression Coefficients by Channel")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "channel_coefficients.png", dpi=150)
    plt.close()

    if best_name == "Random Forest Regressor":
        importance = pd.DataFrame({
            "Channel": features,
            "Importance": best_model.feature_importances_
        }).sort_values("Importance", ascending=False)
        importance.to_csv(OUTPUT_DIR / "random_forest_feature_importance.csv", index=False)

    df.to_csv(OUTPUT_DIR / "advertising_cleaned.csv", index=False)
    joblib.dump(best_model, OUTPUT_DIR / "best_sales_prediction_model.joblib")
    print(f"\\nSelected model (lowest test RMSE): {best_name}")
    print("Outputs saved to:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
