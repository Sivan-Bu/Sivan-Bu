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

The public repository contains the analysis script, but not the employee-level dataset or Stata bootstrap draws. To run it, provide authorized input files locally:

```bash
pip install -r requirements.txt
python predictive_analysis.py --employee-data /path/to/employee_data.xlsx --bootstrap-draws /path/to/bootstrap_draws.dta
```

The script validates the supplied bootstrap file's expected structure; it does not perform or reproduce the separate bootstrap mediation analysis. The script exports row numbers rather than employee identifiers in its out-of-fold prediction file. Do not publish employee-level records, identifying fields, original course materials, or bootstrap draws without permission.

## Source files

- [Python analysis script](predictive_analysis.py)
- [Python dependencies](requirements.txt)

## Tools used in the public script

Python · Pandas · NumPy · Statsmodels
