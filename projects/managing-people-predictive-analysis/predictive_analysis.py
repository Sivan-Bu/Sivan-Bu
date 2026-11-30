"""SMO307 predictive analysis: work arrangements, collaboration and outcomes.

Provide authorized input files locally; this repository does not include employee
records or Stata bootstrap draws. See README.md for methodology and limitations.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

def main():
    """Run OLS estimation, five-fold out-of-fold evaluation, and split sensitivity."""
    p = argparse.ArgumentParser(
        description="Compare OLS-based predictive models for team outcome scores."
    )
    p.add_argument(
        "--employee-data", required=True,
        help="Path to the authorized employee-level Excel workbook."
    )
    p.add_argument(
        "--output-dir", default="deliverables",
        help="Directory for generated CSV outputs (default: deliverables)."
    )
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_excel(args.employee_data)

    required_columns = {
        "Employee_ID", "Remote_Work", "Department", "Age", "Gender",
        "Education_Level", "Tenure_Years", "Team_Collaboration",
        "Team_Outcome_Score"
    }
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Employee workbook is missing required columns: {missing_columns}")
    if len(data) != 800:
        raise ValueError(f"Expected 800 employee observations; received {len(data)}.")
    if data["Employee_ID"].isna().any() or not data["Employee_ID"].is_unique:
        raise ValueError("Employee_ID must be present and unique in the input workbook.")

    analysis_columns = sorted(required_columns - {"Employee_ID"})
    if data[analysis_columns].isna().any().any():
        missing = data[analysis_columns].columns[data[analysis_columns].isna().any()].tolist()
        raise ValueError(f"Missing values found in analysis columns: {missing}")
    numeric_columns = ["Age", "Tenure_Years", "Team_Collaboration", "Team_Outcome_Score"]
    for col in numeric_columns:
        data[col] = pd.to_numeric(data[col], errors="raise")
    if not np.isfinite(data[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Numeric analysis columns must contain only finite values.")

    collaboration, outcome = "Team_Collaboration", "Team_Outcome_Score"
    work = "C(Remote_Work, Treatment(reference=1))"
    controls = "C(Department)+Age+C(Gender)+C(Education_Level)+Tenure_Years"
    formulas = {
        "collaboration": f"{collaboration} ~ {work} + {controls}",
        "total": f"{outcome} ~ {work} + {controls}",
        "full": f"{outcome} ~ {work} + {collaboration} + {controls}",
    }
    models = {k: smf.ols(v, data).fit() for k, v in formulas.items()}
    coef_rows = []
    for label, model in models.items():
        for term, value in model.params.items():
            ci = model.conf_int().loc[term]
            coef_rows.append({
                "model": label, "term": term, "B": value,
                "SE": model.bse[term], "p": model.pvalues[term],
                "CI_low": ci.iloc[0], "CI_high": ci.iloc[1],
                "R_squared": model.rsquared, "N": int(model.nobs)
            })
    pd.DataFrame(coef_rows).to_csv(out / "ols_coefficients.csv", index=False)

    # Five-fold CV: learn category levels and coefficients on training rows only.
    categorical = ["Remote_Work", "Department", "Gender", "Education_Level"]
    numeric = ["Age", "Tenure_Years"]
    y = data[outcome].to_numpy()
    names = ["Mean baseline", "Model A", "Model B"]

    def design(train, test, include_collaboration):
        train, test = train.copy(), test.copy()
        for col in categorical:
            levels = sorted(train[col].unique())
            if not set(test[col]).issubset(levels):
                raise ValueError(f"Unseen category in validation fold: {col}")
            train[col] = pd.Categorical(train[col], categories=levels)
            test[col] = pd.Categorical(test[col], categories=levels)
        features = categorical + numeric + ([collaboration] if include_collaboration else [])
        x_train = pd.get_dummies(train[features], columns=categorical, drop_first=True, dtype=float)
        x_test = pd.get_dummies(test[features], columns=categorical, drop_first=True, dtype=float)
        x_test = x_test.reindex(columns=x_train.columns, fill_value=0)
        return (np.column_stack([np.ones(len(x_train)), x_train]),
                np.column_stack([np.ones(len(x_test)), x_test]))

    def metrics(actual, predicted):
        mae = np.mean(np.abs(actual - predicted))
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))
        r2 = 1 - np.sum((actual - predicted) ** 2) / np.sum((actual - actual.mean()) ** 2)
        return mae, rmse, r2

    def cross_validate(seed):
        folds = np.array_split(np.random.default_rng(seed).permutation(n), 5)
        predictions = np.zeros((n, 3))
        fold_ids = np.zeros(n, dtype=int)
        for fold, validation_idx in enumerate(folds, start=1):
            train_idx = np.setdiff1d(np.arange(n), validation_idx)
            fold_ids[validation_idx] = fold
            predictions[validation_idx, 0] = y[train_idx].mean()
            for col, add_collaboration in [(1, False), (2, True)]:
                x_train, x_test = design(data.iloc[train_idx], data.iloc[validation_idx], add_collaboration)
                if np.linalg.matrix_rank(x_train) != x_train.shape[1]:
                    raise ValueError("Rank-deficient training design matrix")
                beta = np.linalg.lstsq(x_train, y[train_idx], rcond=None)[0]
                predictions[validation_idx, col] = x_test @ beta
        return predictions, fold_ids

    predictions, fold_ids = cross_validate(20261120)
    results = pd.DataFrame(
        [metrics(y, predictions[:, j]) for j in range(3)],
        index=names, columns=["MAE", "RMSE", "OOF_R2"]
    )
    results.to_csv(out / "prediction_metrics.csv", index_label="model")
    # Export row numbers, not employee identifiers.
    exported = pd.DataFrame({"row_number": np.arange(1, n + 1), "fold": fold_ids, "actual": y})
    for j, name in enumerate(names):
        exported[name] = predictions[:, j]
    exported.to_csv(out / "out_of_fold_predictions.csv", index=False)

    sensitivity = []
    for seed in range(20261121, 20261141):
        pred, _ = cross_validate(seed)
        sensitivity.append({"seed": seed, **{
            names[j]: metrics(y, pred[:, j])[0] for j in range(3)
        }})
    pd.DataFrame(sensitivity).to_csv(out / "sensitivity_20_splits.csv", index=False)

    print(results.to_string())
    print("Model B MAE reduction vs Model A:",
          100 * (results.loc["Model A", "MAE"] - results.loc["Model B", "MAE"])
          / results.loc["Model A", "MAE"], "%")

if __name__ == "__main__":
    main()
