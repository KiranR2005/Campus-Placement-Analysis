# Campus Placement Dataset Profile Report

**Source File:** `data/raw/Placement_Data_Full_Class.csv` (read-only inspection)  
**Inspection Script:** `src/preprocessing/dataset_inspection.py`  
**Inspection Notebook:** `notebooks/01_dataset_inspection.ipynb`

---

## Phase 1: Dataset Inspection Summary

- **Dimensions:** `215` rows × `15` columns
- **Duplicate Records:** `0` exact duplicate rows (`0` duplicates even when excluding `sl_no`)
- **Identifier Check:** `sl_no` contains `215` unique monotonic integers (`1` to `215`)

### Column Inventory & Missing Values

| # | Column Name | Data Type | Category | Missing Count | Missing % | Unique Values / Range |
|---:|---|---|---|---:|---:|---|
| 1 | `sl_no` | `int64` | Identifier (Numeric) | 0 | 0.00% | `1` – `215` (215 unique) |
| 2 | `gender` | `object` | Categorical | 0 | 0.00% | `M` (139), `F` (76) |
| 3 | `ssc_p` | `float64` | Numerical | 0 | 0.00% | `40.89` – `89.40` |
| 4 | `ssc_b` | `object` | Categorical | 0 | 0.00% | `Central` (116), `Others` (99) |
| 5 | `hsc_p` | `float64` | Numerical | 0 | 0.00% | `37.00` – `97.70` |
| 6 | `hsc_b` | `object` | Categorical | 0 | 0.00% | `Others` (131), `Central` (84) |
| 7 | `hsc_s` | `object` | Categorical | 0 | 0.00% | `Commerce` (113), `Science` (91), `Arts` (11) |
| 8 | `degree_p` | `float64` | Numerical | 0 | 0.00% | `50.00` – `91.00` |
| 9 | `degree_t` | `object` | Categorical | 0 | 0.00% | `Comm&Mgmt` (145), `Sci&Tech` (59), `Others` (11) |
| 10 | `workex` | `object` | Categorical | 0 | 0.00% | `No` (141), `Yes` (74) |
| 11 | `etest_p` | `float64` | Numerical | 0 | 0.00% | `50.00` – `98.00` |
| 12 | `specialisation` | `object` | Categorical | 0 | 0.00% | `Mkt&Fin` (120), `Mkt&HR` (95) |
| 13 | `mba_p` | `float64` | Numerical | 0 | 0.00% | `51.21` – `77.89` |
| 14 | `status` | `object` | Categorical (Target) | 0 | 0.00% | `Placed` (148), `Not Placed` (67) |
| 15 | `salary` | `float64` | Numerical (Post-Placement) | 67 | 31.16% | `200,000.0` – `940,000.0` (`n = 148`) |

### Numerical Descriptive Statistics

| Column | Count | Mean | Std | Min | 25% | 50% | 75% | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sl_no` | 215 | 108.0000 | 62.2093 | 1.00 | 54.500 | 108.0 | 161.500 | 215.00 |
| `ssc_p` | 215 | 67.3034 | 10.8272 | 40.89 | 60.600 | 67.0 | 75.700 | 89.40 |
| `hsc_p` | 215 | 66.3332 | 10.8975 | 37.00 | 60.900 | 65.0 | 73.000 | 97.70 |
| `degree_p` | 215 | 66.3702 | 7.3587 | 50.00 | 61.000 | 66.0 | 72.000 | 91.00 |
| `etest_p` | 215 | 72.1006 | 13.2760 | 50.00 | 60.000 | 71.0 | 83.500 | 98.00 |
| `mba_p` | 215 | 62.2782 | 5.8334 | 51.21 | 57.945 | 62.0 | 66.255 | 77.89 |
| `salary` | 148 | 288,655.4054 | 93,457.4524 | 200,000.00 | 240,000.000 | 265,000.0 | 300,000.000 | 940,000.00 |

**Missingness Structure in `salary`:**
- `status == 'Placed'`: `148` non-null `salary` values, `0` missing.
- `status == 'Not Placed'`: `0` non-null `salary` values, `67` missing.

---

## Phase 2: Placement Factor Identification

| Requested Factor | Present in Dataset? | Actual Column(s) | Data Type | Missing Values | How It Can Be Analyzed | Usable for ML Placement Prediction? |
|---|---|---|---|---:|---|---|
| **CGPA / Academic Performance** | **Yes (as Percentages)** — No `cgpa` column exists; academic scores are recorded as percentages across 4 levels | `ssc_p`, `hsc_p`, `degree_p`, `mba_p` | `float64` | 0 across all 4 | Compare score distributions by `status` (box/violin plots, t-tests) and correlation with `salary` among placed students | **Yes** — Strong numerical predictors |
| **Internship Experience** | **Partial (Work Experience)** — No dedicated internship column; practical experience is captured via work experience | `workex` (`Yes` / `No`) | `object` | 0 | Group placement rate (`Placed %`) and median/mean `salary` for `Yes` (74) vs `No` (141) | **Yes** — Binary categorical predictor |
| **Technical Skills** | **Partial (Employability Score)** — No explicit technical skills list/tag column; employability test score is available | `etest_p` | `float64` | 0 | Compare `etest_p` distributions between `Placed` vs `Not Placed` and correlation with `salary` | **Yes** — Numerical predictor (note limitation: no explicit skill tags) |
| **Academic Branch** | **Yes** — Captured at Higher Secondary, Undergraduate, and MBA levels | `hsc_s`, `degree_t`, `specialisation` | `object` | 0 across all 3 | Branch-wise placement counts, placement rates, and salary comparisons across streams/specializations | **Yes** — Categorical predictors (encoded) |
| **Placement Status** | **Yes** | `status` (`Placed` / `Not Placed`) | `object` | 0 | Overall placement rate (`148 / 215 = 68.84%`) and breakdown across all features | **Target variable** (`y`) |
| **Salary Package** | **Yes** | `salary` | `float64` | 67 (31.16%) | Salary distribution, skewness/outliers, and branch/experience/score comparisons on placed students (`n = 148`) | **No (for `status`)** — Severe target leakage; analyze separately or model only on placed records |

---

## Phase 3: Machine Learning Suitability Assessment

### 1. Target Column
- **`status`**: Binary categorical target with `'Placed'` (`148`, `68.84%`) and `'Not Placed'` (`67`, `31.16%`).
- Encode as `Placed -> 1` and `Not Placed -> 0` for binary classification.

### 2. Recommended Prediction Features (12 features)
- **Numerical features (5):** `ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `mba_p`
- **Categorical / Binary features (7):** `gender`, `ssc_b`, `hsc_b`, `hsc_s`, `degree_t`, `workex`, `specialisation`

### 3. Columns to Exclude (Leakage & Identifier Risks)
- **`salary` (Critical Data Leakage):** `salary` is populated *only* for placed students (`148` non-null) and is `NaN` for all `67` unplaced students. Using `salary` (or an indicator of its missingness) to predict `status` leaks the ground-truth placement outcome. It must be excluded from placement classification models.
- **`sl_no` (Non-Predictive Identifier):** Sequential student index (`1`–`215`). Must be dropped before training to avoid spurious index memorization.

### 4. Suitability for Classification
- **Yes — Binary Classification is suitable.** Predicting `status` (`Placed` vs `Not Placed`) directly fits Logistic Regression, Decision Tree, and Random Forest.
- Because the dataset is relatively small (`215` rows) and moderately imbalanced (`68.84%` vs `31.16%`), use a **stratified train/test split** (and optionally stratified cross-validation) and evaluate with **Accuracy, Precision, Recall, F1-score, and Confusion Matrix**, paying close attention to both classes rather than Accuracy alone.

### 5. Recommended Preprocessing Methods
1. **Drop excluded columns** (`sl_no` from all ML modeling; `salary` from `status` classification).
2. **Preserve `salary` missingness** in analytics/database tables (`NaN`/`NULL` for `'Not Placed'`); do **not** impute `0` or mean `salary` globally into unplaced rows during EDA/SQL salary averages, as that would distort salary statistics.
3. **Target encoding:** Map `status` (`Placed -> 1`, `Not Placed -> 0`).
4. **Feature encoding inside a `ColumnTransformer`:**
   - Binary/nominal categorical columns (`gender`, `ssc_b`, `hsc_b`, `hsc_s`, `degree_t`, `workex`, `specialisation`): `OneHotEncoder(drop="first", handle_unknown="ignore")` (or clean binary mapping + one-hot for 3-class columns `hsc_s` and `degree_t`).
5. **Feature scaling inside a Scikit-learn `Pipeline`:**
   - Apply `StandardScaler` to numerical features (`ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `mba_p`) fitted **only on the training split** (critical for Logistic Regression convergence and coefficient comparability; safe for tree-based models as well).
6. **Stratified splitting:** Use `train_test_split(..., stratify=y, random_state=42)` so class proportions are preserved across train and test sets.
