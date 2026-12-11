# Salary Regression Report (Phase 7)

**Target:** `salary_lpa` (Placed records only: `n_train = 4397`, `n_test = 1100`)  
**Selected Best Regressor (by 5-Fold Train CV $R^2$):** **Linear Regression**  
**Skewness Handling:** `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`  
**Leakage Prevention:** Trained strictly without `student_id`, `placement_status`, `company_name`, `company_type`, or `salary_lpa` as predictors.

---

## 1. Regression Model Comparison

| Model | Train $R^2$ | 5-Fold CV $R^2$ | 5-Fold CV MAE (LPA) | 5-Fold CV RMSE (LPA) | Test $R^2$ | Test MAE (LPA) | Test RMSE (LPA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear Regression | 0.4845 | 0.4756 | 2.2841 | 2.9345 | 0.5245 | 2.1572 | 2.8255 |
| Decision Tree Regressor | 0.5334 | 0.4015 | 2.4407 | 3.1344 | 0.4394 | 2.3677 | 3.0680 |
| Random Forest Regressor | 0.6880 | 0.4557 | 2.3338 | 2.9896 | 0.5018 | 2.2255 | 2.8920 |

---

## 2. Limitations & Uncertainty

1. Pre-offer student attributes do not capture recruiter company tier, negotiation, or market cycle shifts at offer time, leaving substantial residual salary variance (reflected in MAE/RMSE).
2. Models are trained on synthetic data matching the specification schema and provide indicative ranges rather than guaranteed compensation.
