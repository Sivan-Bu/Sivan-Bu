# Predictive Analysis of Work Arrangements and Team Outcomes

**Course project:** SMO307 Managing People  
**Role:** Python predictive-analysis workflow  
**Dataset:** 800 employee observations (the original dataset is not included)

## Objective

Compare the out-of-sample predictive performance of two OLS-based models for team outcome scores:

- **Model A:** work arrangement plus department, age, gender, education level, and tenure.
- **Model B:** Model A plus team collaboration.

## Methods

- Data processing and categorical feature encoding with Pandas.
- Numerical computation with NumPy.
- OLS regression and statistical summaries with Statsmodels.
- Five-fold cross-validation using identical folds for model comparison.
- Fold-specific categorical encoding and coefficient estimation to avoid data leakage.
- Out-of-fold evaluation using MAE, RMSE, and out-of-fold R-squared.
- Sensitivity analysis across 20 additional predefined partitions.

## Reported results

| Metric | Model A | Model B |
|---|---:|---:|
| MAE | 0.901 | 0.848 |
| RMSE | 1.150 | 1.044 |

The extended model reduced MAE by approximately 5.9% in the predefined five-fold evaluation. Across 20 additional partitions, Model B also produced lower MAE in each partition.

These are project-specific cross-validation results, not a claim of future forecasting accuracy or causal effect. The reported out-of-fold R-squared for Model B was 0.174, so substantial individual-level prediction error remained.

## Reproducibility and privacy

The original employee dataset and Stata bootstrap files are not published. To run the analysis, provide authorized input files locally:

```bash
pip install -r requirements.txt
python predictive_analysis.py --employee-data /path/to/employee_data.xlsx --bootstrap-draws /path/to/bootstrap_draws.dta
```

The sanitized script is planned for release after a final privacy and reproducibility review. Dataset access and original course materials remain subject to their respective permissions.

## Tools

Python · Pandas · NumPy · Statsmodels · Matplotlib
