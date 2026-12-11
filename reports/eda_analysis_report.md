# Exploratory Data Analysis (EDA) Report

**Project:** Project 1 — Campus Placement Data Analytics  
**Dataset:** `data/processed/cleaned_placement_data.csv` (`215` rows × `14` columns)  
**EDA Module:** `src/analytics/eda.py`  
**EDA Notebook:** `notebooks/02_exploratory_data_analysis.ipynb`  
**Figures Directory:** `reports/figures/` (`13` figures)

---

## 1. Introduction

This Exploratory Data Analysis examines which student profile factors in the cleaned Campus Recruitment dataset are associated with placement status (`Placed` vs `Not Placed`) and offered salary (`salary` among placed students). Consistent with project data governance:

- All **215** cleaned student records are analyzed (`148` Placed, `67` Not Placed).
- Academic scores (`ssc_p`, `hsc_p`, `degree_p`, `mba_p`) represent **percentage grades**, not CGPA.
- `workex` captures **prior work experience** (`Yes`/`No`), not specifically internships.
- `etest_p` captures an **employability test score**, not a direct technical skills checklist.
- `salary` is strictly excluded from placement classification predictors and all `67` `Not Placed` records (`NaN` salary) are excluded from salary calculations.

---

## 2. Dataset Overview & Missing Value Analysis

- **Dimensions:** `215` rows × `14` columns (`0` duplicate records)
- **Overall Placement Distribution:**
  - **Placed:** `148` students (**`68.84%`**)
  - **Not Placed:** `67` students (**`31.16%`**)

### Missing Value Summary

| Column(s) | Dtype | Non-Null | Missing | Missing % | Note |
|---|---|---:|---:|---:|---|
| `ssc_p`, `hsc_p`, `degree_p`, `etest_p`, `mba_p` | `float64` | 215 | 0 | 0.00% | Complete across all records |
| `gender`, `ssc_b`, `hsc_b`, `hsc_s`, `degree_t`, `workex`, `specialisation`, `status` | `object` | 215 | 0 | 0.00% | Complete across all records |
| `salary` | `float64` | 148 | 67 | 31.16% | Missing strictly for all `67` `Not Placed` rows |

---

## 3. Descriptive Statistics

### Overall Numerical Summary

| Feature | Count | Mean | Median | Std | Min | Q25 | Q75 | IQR | Max | Skewness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ssc_p` | 215 | 67.3034 | 67.00 | 10.8272 | 40.89 | 60.600 | 75.700 | 15.10 | 89.40 | -0.1326 |
| `hsc_p` | 215 | 66.3332 | 65.00 | 10.8975 | 37.00 | 60.900 | 73.000 | 12.10 | 97.70 | 0.1636 |
| `degree_p` | 215 | 66.3702 | 66.00 | 7.3587 | 50.00 | 61.000 | 72.000 | 11.00 | 91.00 | 0.2449 |
| `etest_p` | 215 | 72.1006 | 71.00 | 13.2760 | 50.00 | 60.000 | 83.500 | 23.50 | 98.00 | 0.2823 |
| `mba_p` | 215 | 62.2782 | 62.00 | 5.8334 | 51.21 | 57.945 | 66.255 | 8.31 | 77.89 | 0.3136 |
| `salary` *(Placed only)* | 148 | 288,655.4054 | 265,000.00 | 93,457.4524 | 200,000.00 | 240,000.000 | 300,000.000 | 60,000.00 | 940,000.00 | 3.5697 |

---

## 4. Major Findings & Statistical Comparisons

### A. Numerical Scores by Placement Status

| Feature | Placed Mean (Median) | Not Placed Mean (Median) | Mean Diff | Welch's t (p-value) | Mann-Whitney U (p-value) | Cohen's d |
|---|---:|---:|---:|---|---|---:|
| `ssc_p` | 71.72 (72.50) | 57.54 (56.28) | +14.18 | 11.3332 (`3.25e-21`) | 8665.0 (`1.69e-18`) | 1.6453 |
| `hsc_p` | 69.93 (68.00) | 58.40 (60.33) | +11.53 | 8.0437 (`6.78e-13`) | 7822.0 (`1.20e-11`) | 1.2120 |
| `degree_p` | 68.74 (68.00) | 61.13 (61.00) | +7.61 | 8.0542 (`4.41e-13`) | 8017.0 (`4.30e-13`) | 1.1754 |
| `etest_p` | 73.24 (72.00) | 69.59 (67.00) | +3.65 | 1.9801 (`0.0496`) | 5662.5 (`0.0955`) | 0.2766 |
| `mba_p` | 62.58 (62.25) | 61.61 (60.69) | +0.97 | 1.1392 (`0.2567`) | 5349.5 (`0.3547`) | 0.1658 |

**Key Observations:**
- Prior academic performance (`ssc_p`, `hsc_p`, `degree_p`) exhibits large effect sizes (`Cohen's d > 1.17`) and strong statistical differences between `Placed` and `Not Placed` students.
- `etest_p` shows a modest difference (`+3.65` percentage points; Welch $p = 0.0496$, Mann-Whitney $p = 0.0955$).
- `mba_p` shows little separation between groups (`+0.97` percentage points; $p = 0.2567$).

### B. Categorical Factors & Placement Rates

| Factor | Category Breakdown (Placed / Total = Placement %) | Chi-Square ($\chi^2$) | p-value | Cramér's V | Note |
|---|---|---:|---:|---:|---|
| `workex` | `Yes`: 64/74 (**86.49%**) \| `No`: 84/141 (**59.57%**) | 15.1544 | `0.000099` | 0.2655 | Strongest categorical association |
| `specialisation` | `Mkt&Fin`: 95/120 (**79.17%**) \| `Mkt&HR`: 53/95 (**55.79%**) | 12.4402 | `0.000420` | 0.2405 | Strong association |
| `gender` | `M`: 100/139 (**71.94%**) \| `F`: 48/76 (**63.16%**) | 1.3818 | `0.2398` | 0.0802 | Not statistically significant |
| `degree_t` | `Comm&Mgmt`: 102/145 (**70.34%**) \| `Sci&Tech`: 41/59 (**69.49%**) \| `Others`: 5/11 (**45.45%**) | 2.9690 | `0.2266` | 0.1175 | Min expected cell `3.43 < 5` |
| `hsc_s` | `Commerce`: 79/113 (**69.91%**) \| `Science`: 63/91 (**69.23%**) \| `Arts`: 6/11 (**54.55%**) | 1.1147 | `0.5727` | 0.0720 | Min expected cell `3.43 < 5` |
| `ssc_b` | `Others`: 70/99 (**70.71%**) \| `Central`: 78/116 (**67.24%**) | 0.1593 | `0.6898` | 0.0272 | No meaningful difference |
| `hsc_b` | `Others`: 91/131 (**69.47%**) \| `Central`: 57/84 (**67.86%**) | 0.0095 | `0.9223` | 0.0067 | No meaningful difference |

### C. Correlation & Placed-Only Salary Analysis (`n = 148`)

- **Score Correlations (All 215 Students):** `ssc_p`, `hsc_p`, and `degree_p` are moderately correlated with each other (`r = 0.43` to `0.54`) and moderately correlated with `mba_p` (`r = 0.35` to `0.40`). `etest_p` correlates more weakly (`r = 0.22` to `0.26`).
- **Salary Distribution (Placed Students Only, `n = 148`):**
  - **Mean:** `288,655.41` | **Median:** `265,000.00` | **IQR:** `60,000.00` (`240,000`–`300,000`) | **Range:** `200,000.00`–`940,000.00` | **Skewness:** `3.5697` (right-skewed by high-salary outliers).
  - **By `specialisation`:** `Mkt&Fin` (`n=95`, mean `298,852.63`, median `270,000.00`) vs `Mkt&HR` (`n=53`, mean `270,377.36`, median `255,000.00`).
  - **By `degree_t`:** `Sci&Tech` (`n=41`, mean `314,609.76`, median `275,000.00`), `Others` (`n=5`, mean `280,400.00`, median `252,000.00`), `Comm&Mgmt` (`n=102`, mean `278,627.45`, median `260,000.00`).
  - **By `workex`:** `Yes` (`n=64`, mean `303,265.62`, median `267,500.00`) vs `No` (`n=84`, mean `277,523.81`, median `262,000.00`).
  - **By `gender`:** `M` (`n=100`, mean `298,910.00`, median `270,000.00`) vs `F` (`n=48`, mean `267,291.67`, median `250,000.00`).
  - **Correlations with `salary` (`n = 148`):** Weak linear correlations across numerical scores (`etest_p`: `0.1783`, `mba_p`: `0.1750`, `hsc_p`: `0.0768`, `ssc_p`: `0.0353`, `degree_p`: `-0.0193`).

---

## 5. Visualization Guide (`reports/figures/`)

1. **`01_overall_placement_distribution.png`**: Shows the class balance (`148` Placed [`68.84%`] vs `67` Not Placed [`31.16%`]), indicating moderate class imbalance relevant to ML evaluation.
2. **`02_gender_vs_placement.png`**: Displays higher sample representation for male students (`139` vs `76`) and placement rates of `71.94%` vs `63.16%` (difference not statistically significant, $p = 0.2398$).
3. **`03_ssc_p_by_placement.png`**: Shows a clear upward shift in `ssc_p` for Placed students (median `72.50%` vs `56.28%`), with minimal overlap in lower quartiles.
4. **`04_hsc_p_by_placement.png`**: Illustrates higher `hsc_p` scores among Placed students (median `68.00%` vs `60.33%`).
5. **`05_degree_p_by_placement.png`**: Shows Placed graduates hold consistently higher undergraduate scores (median `68.00%` vs `61.00%`).
6. **`06_etest_p_vs_placement.png`**: Shows substantial distribution overlap between groups, with a slightly higher median for Placed students (`72.00%` vs `67.00%`).
7. **`07_mba_p_vs_placement.png`**: Demonstrates heavily overlapping `mba_p` distributions (`62.25%` vs `60.69%` medians), confirming weak univariate separation.
8. **`08_workex_vs_placement.png`**: Highlights the sharp placement rate gap between students with work experience (`86.49%`) and without (`59.57%`).
9. **`09_degree_t_vs_placement.png`**: Compares `Comm&Mgmt` (`70.34%`) and `Sci&Tech` (`69.49%`) against the small `Others` group (`45.45%`, `n = 11`).
10. **`10_specialisation_vs_placement.png`**: Shows `Mkt&Fin` achieving a `79.17%` placement rate compared to `55.79%` for `Mkt&HR`.
11. **`11_numerical_correlation_heatmap.png`**: Compares predictor correlations across all `215` students against placed-only correlations including `salary` (`n = 148`), illustrating moderate inter-academic correlations and weak linear correlation with `salary`.
12. **`12_salary_distribution_placed.png`**: Visualizes the right-skewed salary distribution among the `148` placed students (mean `288,655` vs median `265,000`, tail up to `940,000`) and boxplots by `specialisation`.
13. **`13_avg_academic_percentages_by_status.png`**: Summarizes mean scores side by side across all five numerical assessments, visually highlighting the largest gaps in `ssc_p`, `hsc_p`, and `degree_p`.

---

## 6. Limitations & Methodological Caveats

1. **No Causation:** All findings are observational associations; statistical tests do **not** establish causal effects (e.g., `workex` or `specialisation` may correlate with unmeasured student traits or recruiter demand).
2. **Sample Size & Subgroup Sparsity:** Total sample size is `215`, and subgroups such as `degree_t == 'Others'` (`n = 11`) and `hsc_s == 'Arts'` (`n = 11`) have expected Chi-square cell counts `< 5` (`3.43`), reducing test reliability for those categories.
3. **Construct Proxies:** `workex` is a binary indicator rather than internship duration/count, `etest_p` is a single test score rather than specific technical skills, and academic performance is percentage-based rather than CGPA.
4. **Right-Skewed Salary Outliers:** Salary mean (`288,655.41`) is pulled upward relative to median (`265,000.00`) by high-end offers up to `940,000.00` (skewness `3.57`).

---

## 7. Conclusion

Across the `215` student records, prior academic consistency (`ssc_p`, `hsc_p`, `degree_p`), prior work experience (`workex`), and MBA specialisation (`specialisation`) show the strongest observed associations with placement status. Among the `148` placed graduates, median compensation is `265,000` INR (mean `288,655.41`), with weak linear correlation against raw percentage scores. These verified findings directly inform feature interpretation ahead of Phase 6 (Machine Learning classification on the 12 non-leakage predictors).
