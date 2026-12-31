# At-Risk Transformation for U.S. Recession Prediction

Rahul Billakanti and Minchul Shin · *International Journal of Forecasting*

The **at-risk transformation** flags when an economic indicator is unusually weak. For example, we code industrial production growth as **1** if it falls below a threshold estimated from its own history and **0** otherwise. We combine 122 such signals in a simple logistic regression to forecast U.S. recession probabilities.

## What we find

In our [1990–2024 out-of-sample evaluation (Table 2)](reference/output/main/tables/table02_zt_vs_benchmarks.csv) using revised data, the at-risk model outperformed the same regression with continuous predictors at all three horizons.

- **Three months ahead**, the transformation raised the area under the precision–recall curve (PR AUC) from **0.492 to 0.726**. It outperformed two machine learning benchmarks, XGBoost and Random Forest, on both PR AUC and Brier score.
- **Six and twelve months ahead**, the at-risk model retained the highest PR AUC. Random Forest produced more accurate probability forecasts, with the lowest Brier score.

## Replication

[Reproduce the tables and figures in Python](docs/README.md) · [Supplementary exercises](docs/supplement/README.md)

## License

The authors' code is distributed under the [MIT license](LICENSE). [Data providers’ terms](docs/data_rights.md) apply separately.
