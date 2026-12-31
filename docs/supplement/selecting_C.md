# Selecting C by recursive cross-validation

*Supplementary note to “At-Risk Transformation for U.S. Recession Prediction”*

For the penalized logistic regressions in Table 2, we select the inverse regularization parameter *C* = 1/λ once per model and forecast horizon. We then hold it fixed throughout the out-of-sample exercise. **Neither procedure uses outcomes from January 1990 through December 2024 to select *C*.**

## Selection in the paper

We use scikit-learn’s `TimeSeriesSplit` to form five expanding-window splits. For each candidate value of *C*, we fit the model once per split and use that fit for the entire validation block.

If the first target month in a block is *v*, training ends in *v* − 1. The *h*-month-ahead forecast for that target originates in *v* − *h*. For the first *h* − 1 targets in each block, the model therefore uses outcomes dated after their respective forecast origins. This timing difference occurs entirely within the initial sample.

## Alternative selection

In the out-of-sample exercise, we estimate the model for target month *t* using outcomes only through the forecast origin *t* − *h*. We apply the same rule in validation by refitting each candidate monthly over the original validation blocks. We fix the at-risk quantile at the first forecast origin of each block and update the data-unit cutoffs monthly.

Both procedures select the value of *C* that minimizes the mean validation Brier score over the same 30 candidates.

### Selected values of C

| Predictors | Validation | 3 months | 6 months | 12 months |
|:---|:---|---:|---:|---:|
| Zₜ | Original | 0.032903 | 0.023950 | 0.009237 |
| Zₜ | Recursive | 0.221222 | 0.032903 | 0.012690 |
| Xₜ | Original | 0.006723 | 0.006723 | 0.001887 |
| Xₜ | Recursive | 0.012690 | 0.004894 | 0.001000 |
| PCA of Xₜ | Original | 0.006723 | 0.009237 | 0.001887 |
| PCA of Xₜ | Recursive | 0.004894 | 0.006723 | 0.001000 |

*Note.* The initial samples end in October 1989 for the 3-month horizon, July 1989 for 6 months, and January 1989 for 12 months. As in the paper, we use revised predictors and final NBER recession dates and do not model announcement lags.

## Table 2 under the two selection procedures

The main result of Table 2 is unchanged. The at-risk model has the highest PR AUC at all three horizons and the lowest Brier score at three months. Random Forest has the lowest Brier score at six and twelve months.

### Panel A. Original validation

| Model | PR AUC (3 mo.) | PR AUC (6 mo.) | PR AUC (12 mo.) | Brier (3 mo.) | Brier (6 mo.) | Brier (12 mo.) |
|:---|---:|---:|---:|---:|---:|---:|
| Zₜ, Logit-ℓ₂ (proposed) | **0.7262** | **0.4533** | **0.4291** | **0.0497** | 0.0750 | 0.0943 |
| Xₜ, Logit-ℓ₂ | 0.4918 | 0.3130 | 0.2236 | 0.0697 | 0.0920 | 0.1179 |
| PCA of Xₜ, Logit-ℓ₂ | 0.5288 | 0.3715 | 0.3583 | 0.0674 | 0.0818 | 0.0995 |
| Xₜ, XGBoost | 0.5429 | 0.3249 | 0.3008 | 0.0632 | 0.0865 | 0.1050 |
| Xₜ, Random Forest | 0.5872 | 0.3844 | 0.4126 | 0.0594 | **0.0722** | **0.0707** |
| Term spread probit | 0.2018 | 0.2140 | 0.2584 | 0.0932 | 0.0926 | 0.0837 |

### Panel B. Recursive validation

| Model | PR AUC (3 mo.) | PR AUC (6 mo.) | PR AUC (12 mo.) | Brier (3 mo.) | Brier (6 mo.) | Brier (12 mo.) |
|:---|---:|---:|---:|---:|---:|---:|
| Zₜ, Logit-ℓ₂ (proposed) | **0.7089** | **0.4224** | **0.4239** | **0.0459** | 0.0754 | 0.0903 |
| Xₜ, Logit-ℓ₂ | 0.4856 | 0.3249 | 0.2492 | 0.0692 | 0.0913 | 0.1202 |
| PCA of Xₜ, Logit-ℓ₂ | 0.5303 | 0.3764 | 0.3687 | 0.0686 | 0.0819 | 0.1076 |
| Xₜ, XGBoost | 0.5429 | 0.3249 | 0.3008 | 0.0632 | 0.0865 | 0.1050 |
| Xₜ, Random Forest | 0.5872 | 0.3844 | 0.4126 | 0.0594 | **0.0722** | **0.0707** |
| Term spread probit | 0.2018 | 0.2140 | 0.2584 | 0.0932 | 0.0926 | 0.0837 |

*Note.* Both panels cover the same 420 target months. Zₜ denotes the at-risk indicators constructed from the continuous predictors Xₜ. Only the first three models use *C*. Bold entries indicate the highest PR AUC or lowest Brier score in each column.

With recursive validation, the proposed model’s Brier score improves from 0.0497 to 0.0459 at three months and from 0.0943 to 0.0903 at twelve months. Its six-month Brier score increases slightly, and its PR AUC declines at all three horizons.
