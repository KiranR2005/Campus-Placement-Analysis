# Campus Placement Data Preprocessing Report

**Raw Source:** `data/raw/Placement_Data_Full_Class.csv` (unchanged; SHA-256 verified)  
**Cleaned Output:** `data/processed/cleaned_placement_data.csv`  
**Modules Implemented:**
- `src/preprocessing/validation.py`
- `src/preprocessing/cleaning.py`
- `src/preprocessing/ml_preprocessor.py`

---

## 1. Cleaning Operations Performed

Executed via `python -m src.preprocessing.cleaning`:

1. **Read-Only Raw Ingestion:** Loaded `data/raw/Placement_Data_Full_Class.csv` (`215` rows × `15` columns) and verified file integrity via SHA-256 checksum before and after execution (`Raw SHA-256 unchanged: True`).
2. **Column Name Standardization:** Stripped surrounding whitespace and enforced lowercase snake_case column names across all columns.
3. **Identifier Removal:** Dropped sequential row identifier `sl_no` from the analytical dataset (`15` → `14` columns).
4. **String & Type Normalization:** Trimmed whitespace on all categorical/target text values and explicitly cast numerical predictors (`ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `mba_p`) and `salary` to `float64`.
5. **Duplicate Verification:** Verified exact duplicate count (`0` duplicates found; `0` rows removed).
6. **Range & Domain Validation:**
   - Verified all 5 percentage columns lie strictly within `[0.0, 100.0]`.
   - Verified all categorical columns contain only expected domain labels.
   - Preserved original target labels in `status`: `'Placed'` (`148`) and `'Not Placed'` (`67`).
7. **Post-Write Reload Verification:** Saved `data/processed/cleaned_placement_data.csv` and reloaded it from disk to confirm schema, row count (`215 × 14`), `NaN` preservation, and zero corruption.

---

## 2. Columns Retained and Excluded

### Analytical Dataset (`data/processed/cleaned_placement_data.csv` — 14 Columns)

- **Numerical Predictors (5):** `ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `mba_p`
- **Categorical Predictors (7):** `gender`, `ssc_b`, `hsc_b`, `hsc_s`, `degree_t`, `workex`, `specialisation`
- **Target Variable (1):** `status` (`Placed`: `148`, `Not Placed`: `67`)
- **Post-Placement Outcome Retained for Analytics (1):** `salary`

### Excluded Columns

| Column | Excluded From | Reason |
|---|---|---|
| `sl_no` | Cleaned CSV & ML Features | Sequential student index (`1`–`215`) carrying no analytical or predictive signal. |
| `salary` | ML Classification Features | **Severe target leakage:** `salary` is strictly present for `Placed` students (`148`) and `NaN` for `Not Placed` students (`67`). Retained in the cleaned CSV solely for post-placement salary analytics and MySQL reporting. |

---

## 3. Missing-Value Handling

| Column(s) | Missing Count | Handling Strategy |
|---|---:|---|
| `ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `mba_p` | 0 | Verified `0` missing values; no imputation applied. |
| `gender`, `ssc_b`, `hsc_b`, `hsc_s`, `degree_t`, `workex`, `specialisation`, `status` | 0 | Verified `0` missing values; no imputation applied. |
| `salary` | 67 (`31.16%`) | **Preserved as `NaN`**. All `67` missing values belong strictly to `status == 'Not Placed'` (`Placed` nulls = `0`; `Not Placed` non-nulls = `0`). Replacing `NaN` with `0` was explicitly avoided because salary is not applicable to unplaced students and `0` would distort mean/median salary metrics. |

---

## 4. Feature Preparation

- **Predictor Matrix `X` (12 columns):** `ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `mba_p`, `gender`, `ssc_b`, `hsc_b`, `hsc_s`, `degree_t`, `workex`, `specialisation`.
- **Target Vector `y`:** `status`, with helpers `encode_target_labels` (`Placed -> 1`, `Not Placed -> 0`) and `decode_target_labels` (`1 -> Placed`, `0 -> Not Placed`), while keeping original string labels (`y_train_labels`, `y_test_labels`) accessible for reporting.
- **Leakage Guard:** `prepare_features_and_target()` explicitly raises a `ValueError` if `sl_no` or `salary` is included in `feature_columns`.

---

## 5. Machine Learning Preprocessing Strategy (`src/preprocessing/ml_preprocessor.py`)

1. **Leak-Free Splitting:** `split_and_fit_preprocessor()` performs a **stratified** `train_test_split` (`80/20`, `stratify=y_encoded`, `random_state=42`) before any fitting:
   - Training split: `172` rows (`118` `Placed`, `54` `Not Placed`)
   - Test split: `43` rows (`30` `Placed`, `13` `Not Placed`)
2. **ColumnTransformer Pipeline (`build_preprocessor`):**
   - **Numerical Pipeline:** `StandardScaler()` applied to the 5 percentage features (`ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `mba_p`).
   - **Categorical Pipeline:** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` applied to the 7 categorical features, producing `21` transformed features total (`5` scaled numerical + `16` one-hot encoded categorical columns) and safely encoding unseen categories at inference time as all-zeros without error.
3. **Train-Only Fitting:** `preprocessor.fit_transform(X_train_raw)` is fitted **exclusively on `X_train_raw`**, and `preprocessor.transform(X_test_raw)` applies those learned parameters to `X_test_raw` with zero data leakage.

---

## 6. Validation Results Summary

- **Raw CSV integrity:** SHA-256 unchanged before and after execution.
- **Cleaned CSV dimensions:** `215` rows × `14` columns.
- **Duplicates:** `0`.
- **Salary missingness:** `67` `NaN` values (`Placed` nulls: `0`, `Not Placed` non-nulls: `0`).
- **Target labels:** `'Placed'` (`148`) and `'Not Placed'` (`67`) preserved.
- **ML preprocessor verification:** Stratified split `(172, 21)` / `(43, 21)`, unknown category handling verified `(1, 21)`, and leakage guard verified (`ValueError` raised when attempting to include `salary`).
