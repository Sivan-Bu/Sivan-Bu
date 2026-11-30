# Predictive Analysis of Work Arrangements and Team Outcomes

**Course project:** SMO307 Managing People  
**Role:** Python predictive-analysis workflow  
**Dataset:** 800 employee observations (the original dataset is not included)

## Objective

Compare the out-of-sample predictive performance of two OLS-based models for team outcome scores:

- **Model A:** work arrangement plus department, age, gender, education level, and tenure.
- **Model B:** Model A plus team collaboration.

## Methods implemented in the public Python script

- Data loading and validation with Pandas.
- Categorical feature encoding and numerical computation with NumPy.
- OLS regression and coefficient summaries with Statsmodels.
- Five-fold cross-validation using the same fold assignments for both predictive models.
- Fold-specific category encoding and coefficient estimation using training folds only.
- Out-of-fold evaluation using MAE, RMSE, and out-of-fold R-squared.
- Sensitivity analysis across 20 additional predefined random partitions.
- Export of coefficient summaries, prediction metrics, row-number-based out-of-fold predictions, and sensitivity results.

## Reported project results

| Metric | Model A | Model B |
|---|---:|---:|
| MAE | 0.901 | 0.848 |
| RMSE | 1.150 | 1.044 |

The extended model reduced MAE by approximately 5.9% in the reported five-fold evaluation. Its RMSE was also lower. Across 20 additional partitions, Model B produced lower MAE in each partition.

The reported out-of-fold R-squared for Model B was 0.174, so substantial individual-level prediction error remained. These are project-specific cross-validation results, not a claim of future forecasting accuracy or a causal effect. The public repository does not contain the original dataset, so these reported metrics cannot be independently reproduced from the repository alone.

## Reproducibility and privacy

The public repository contains the analysis script and dependency list, but not the employee-level dataset. To run the predictive workflow, provide an authorized employee workbook locally:

```bash
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
python predictive_analysis.py --employee-data /path/to/employee_data.xlsx
```

The script validates required columns, the expected 800 observations, unique employee identifiers, missing values, and finite numeric inputs before analysis. It exports CSV results to the `deliverables/` directory. The original employee-level dataset is not publicly included, so the reported project metrics cannot be independently regenerated from this repository alone. The separate SURF bootstrap mediation analysis is not part of this Python predictive-analysis script.

Do not publish employee-level records, identifying fields, or original course materials without permission.

## Source files

- [Python analysis script](predictive_analysis.py)
- [Python dependencies](requirements.txt)

## Tools used in the public script

Python · Pandas · NumPy · Statsmodels
