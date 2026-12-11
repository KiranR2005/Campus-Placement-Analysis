# Machine Learning Model Comparison Report

**Project:** Project 1 — Campus Placement Data Analytics  
**Dataset:** `data/processed/cleaned_placement_data.csv` (`215` rows × `14` columns)  
**Training & Evaluation Modules:** `src/ml/train_models.py`, `src/ml/evaluate_models.py`, `src/ml/predict.py`  
**Notebook:** `notebooks/03_machine_learning.ipynb`  
**Saved Pipelines:** `models/*.joblib` and `models/model_metadata.json`

---

## 1. Dataset, Features & Train-Test Split

- **Target Column (`status`):** Binary classification (`Placed` = `1` [`148` rows, `68.84%`]; `Not Placed` = `0` [`67` rows, `31.16%`]).
- **Predictor Features (`12` columns):**
  - **Numerical (`5`, percentages—not CGPA):** `ssc_p`, `hsc_p`, `degree_p`, `etest_p` (employability test score, not direct technical skills), `mba_p`.
  - **Categorical (`7`):** `gender`, `ssc_b`, `hsc_b`, `hsc_s`, `degree_t`, `workex` (prior work experience, not specifically internships), `specialisation`.
- **Excluded Columns (Leakage & Identifier Protection):**
  - `salary` — excluded from all training, cross-validation, evaluation, and inference inputs (observed strictly post-placement).
  - `sl_no` — removed sequential row identifier.
- **Stratified Split (`80%` Train / `20%` Test, `random_state = 42`):**
  - **Training set:** `172` records (`118` `Placed`, `54` `Not Placed`).
  - **Hold-out test set:** `43` records (`30` `Placed`, `13` `Not Placed`).
- **Preprocessing Pipeline (`src/preprocessing/ml_preprocessor.py`):**
  - `StandardScaler()` on the `5` numerical features and `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on the `7` categorical features inside a `ColumnTransformer` (`21` encoded features).
  - Fitted strictly on training folds (both for final training and inside every fold of 5-fold CV) to guarantee zero preprocessing leakage.

---

## 2. Model Configurations

All three classifiers use `class_weight="balanced"` to address the `68.84%` / `31.16%` class imbalance and `random_state=42` for reproducibility. No hyperparameters were tuned on the hold-out test set.

| Model | Key Configuration | Rationale |
|---|---|---|
| **Logistic Regression** | `max_iter=1000`, `class_weight="balanced"`, `random_state=42` | Linear baseline suited to small tabular datasets (`n = 172` train) with scaled numerical predictors. |
| **Decision Tree** | `max_depth=4`, `min_samples_leaf=5`, `class_weight="balanced"`, `random_state=42` | Depth and leaf regularization prevent complete memorization and keep the tree readable. |
| **Random Forest** | `n_estimators=200`, `max_depth=6`, `min_samples_leaf=3`, `class_weight="balanced"`, `random_state=42` | Ensembled trees reduce single-tree variance while limiting leaf depth on small data. |

---

## 3. Hold-Out Test & Training Fit Comparison (`n = 43` Test, Positive Class = `Placed`)

| Model | Train Accuracy | Test Accuracy | Test Precision (`Placed`) | Test Recall (`Placed`) | Test F1 (`Placed`) | Test ROC-AUC | Overfitting Gap (`Train - Test`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.8895 | 0.8605 | **0.9615** | 0.8333 | 0.8929 | 0.9385 | **0.0291** |
| **Decision Tree** | 0.8547 | 0.7674 | 0.9545 | 0.7000 | 0.8077 | 0.8744 | 0.0872 |
| **Random Forest** | 0.9826 | **0.8837** | 0.8788 | **0.9667** | **0.9206** | **0.9513** | 0.0988 |

### Why Accuracy Alone Is Insufficient

- Because **`68.84%`** of students are `Placed` (`30 / 43` in the test split), a trivial majority-class baseline predicting `"Placed"` for everyone already achieves `69.77%` test accuracy while failing completely (`0%` recall) on `Not Placed` students.
- Accuracy also hides asymmetric error trade-offs: Random Forest achieves higher overall test accuracy (`0.8837`) by capturing `29/30` Placed students (`96.67%` recall), whereas Logistic Regression achieves higher precision on `Placed` (`0.9615`) and higher recall on `Not Placed` (`12/13 = 92.31%` vs `9/13 = 69.23%` for Random Forest). Precision, Recall, F1-score, ROC-AUC, and per-class confusion matrices are therefore essential.

---

## 4. 5-Fold Stratified Cross-Validation Results (Training Split Only, `n = 172`)

| Model | CV Accuracy (Mean ± Std) | CV Precision (`Placed`) | CV Recall (`Placed`) | CV F1 (Mean ± Std) | CV ROC-AUC (Mean ± Std) |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.8484 ± 0.0640** | **0.9204** | 0.8551 | **0.8834 ± 0.0534** | **0.9386 ± 0.0456** |
| **Decision Tree** | 0.7551 ± 0.0756 | 0.8510 | 0.7783 | 0.8099 ± 0.0717 | 0.8248 ± 0.1151 |
| **Random Forest** | 0.8313 ± 0.1050 | 0.8781 | **0.8804** | 0.8729 ± 0.0900 | 0.9172 ± 0.0698 |

---

## 5. Confusion Matrices & False Positive / False Negative Interpretation (`n = 43`)

Rows = Actual (`Not Placed`, `Placed`), Columns = Predicted (`Not Placed`, `Placed`):

- **Logistic Regression:** `[[12, 1], [5, 25]]`
  - `TN = 12`, `FP = 1`, `FN = 5`, `TP = 25`
  - `Not Placed` metrics: Precision `0.7059`, Recall `0.9231`, F1 `0.8000`
  - `Placed` metrics: Precision `0.9615`, Recall `0.8333`, F1 `0.8929`
- **Decision Tree:** `[[12, 1], [9, 21]]`
  - `TN = 12`, `FP = 1`, `FN = 9`, `TP = 21`
  - `Not Placed` metrics: Precision `0.5714`, Recall `0.9231`, F1 `0.7059`
  - `Placed` metrics: Precision `0.9545`, Recall `0.7000`, F1 `0.8077`
- **Random Forest:** `[[9, 4], [1, 29]]`
  - `TN = 9`, `FP = 4`, `FN = 1`, `TP = 29`
  - `Not Placed` metrics: Precision `0.9000`, Recall `0.6923`, F1 `0.7826`
  - `Placed` metrics: Precision `0.8788`, Recall `0.9667`, F1 `0.9206`

### Error Interpretation

- **False Positive (`FP`: Actual `Not Placed`, Predicted `Placed`):** A student who did not secure placement is predicted to be placed. In a campus advisory context, a false positive risks overconfidence and missed early career intervention or skill-building support. Logistic Regression and Decision Tree kept `FP = 1`, whereas Random Forest produced `FP = 4`.
- **False Negative (`FN`: Actual `Placed`, Predicted `Not Placed`):** A student who actually secured placement is flagged as at-risk (`Not Placed`). While extra preparation is lower-risk than missed support, excessive false negatives (`FN = 9` in Decision Tree, `FN = 5` in Logistic Regression) can trigger unnecessary interventions. Random Forest minimized false negatives (`FN = 1`).

---

## 6. Top Random Forest Feature Importances

The top predictors ranked by Random Forest Gini importance align closely with Phase 5 EDA findings:

1. `ssc_p` (`0.2631`)
2. `degree_p` (`0.2316`)
3. `hsc_p` (`0.1478`)
4. `mba_p` (`0.0827`)
5. `etest_p` (`0.0556`)
6. `specialisation_Mkt&HR` (`0.0314`), `workex_No` (`0.0301`), `workex_Yes` (`0.0272`), `specialisation_Mkt&Fin` (`0.0217`), `gender_F` (`0.0205`)

---

## 7. Best Model Selection & Justification

**Selected Default Model:** **Logistic Regression** (`logistic_regression`)

- **Justification (based strictly on leak-free training-set 5-fold Stratified CV, without choosing models on the test set):**
  1. Highest 5-fold CV ROC-AUC (`0.9386` vs `0.9172` for Random Forest and `0.8248` for Decision Tree).
  2. Highest 5-fold CV Accuracy (`0.8484`) and CV F1 (`0.8834`) with the lowest cross-fold variance (`±0.0456` ROC-AUC, `±0.0640` Accuracy).
  3. Smallest training-to-test overfitting gap (`0.0291`, compared with `0.0988` for Random Forest and `0.0872` for Decision Tree).
  4. Strong minority-class (`Not Placed`) recall (`92.31%`), minimizing false-positive predictions (`FP = 1`).
- **Note on Random Forest:** On the single `43`-sample hold-out test set, Random Forest achieved the highest Test Accuracy (`0.8837`), Test F1 (`0.9206`), and Test ROC-AUC (`0.9513`). All three saved pipelines remain available in `models/` and selectable in `src/ml/predict.py`.

---

## 8. Limitations & Risk of Overfitting

1. **Small Dataset Size (`n = 215` total, `n = 43` test):** With only `43` test samples (`13` `Not Placed`), changing even `1`–`2` predictions shifts test accuracy by `2.3%`–`4.7%` and `Not Placed` recall by `7.7%`–`15.4%`.
2. **Overfitting Risk in Tree Ensembles:** Random Forest reached `98.26%` training accuracy vs `88.37%` test accuracy (`0.0988` gap) and `±0.1050` CV accuracy std, confirming sensitivity to fold sampling on small datasets.
3. **No Real-World Placement Guarantee:** Predictions reflect historical patterns inside a single cohort (`215` records) and **cannot guarantee real-world placement outcomes**, which depend on market hiring cycles, interview performance, soft skills, and company criteria absent from the dataset.
4. **Feature Proxy Limitations:** `workex` reflects prior work experience (not specifically internships), `etest_p` is an employability test score (not direct technical skills), and academic scores are percentages (not CGPA).

---

## 9. Generated ML Visualizations (`reports/figures/`)

1. `14_ml_accuracy_comparison.png` — 5-fold CV Accuracy vs Hold-Out Test Accuracy across all 3 models.
2. `15_ml_precision_recall_f1_comparison.png` — Hold-out test Precision, Recall, and F1-score comparison (`Placed`).
3. `16_ml_confusion_matrices.png` — Side-by-side confusion matrix heatmaps on the `43`-sample test set.
4. `17_ml_roc_curves.png` — ROC curves with AUC scores for all 3 models.
5. `18_ml_random_forest_feature_importance.png` — Top 15 Random Forest feature importances.
6. `19_ml_decision_tree_visualization.png` — Full readable Decision Tree diagram (`max_depth = 4`).
