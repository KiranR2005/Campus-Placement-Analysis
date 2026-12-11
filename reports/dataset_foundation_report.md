# Dataset Foundation Report (Phase 1)

**Generated Dataset:** `data/synthetic/campus_placement_synthetic_9000.csv`  
**Data Dictionary:** `data/schemas/placement_data_dictionary.json`  
**Preserved Original Kaggle Dataset:** `data/raw/Placement_Data_Full_Class.csv` (`215 × 15`, unchanged)  
**Provenance Status:** **SYNTHETIC (Reproducible `seed=42`) — Explicitly labeled synthetic; never presented as genuine student records.**

---

## 1. Why This Dataset Was Created

- The official report (`CAMPUS PLACEMENT ANALYTICS -hvk.pdf`, Section 8.2) specifies **9,000 student records across 21 attributes** including `cgpa`, `branch`, `college_tier`, `coding_score`, `communication_score`, `aptitude_score`, `resume_score`, `backlogs`, `internships`, `projects`, `skills`, `target_role`, `company_type`, `company_name`, and `salary_lpa`.
- The original Kaggle dataset (`215 × 15`) lacks CGPA, internships, skills, college tier, role, and company columns and has too few rows (`148` placed) for reliable salary regression or skill-gap benchmarking.
- Both datasets are preserved separately in the workspace: the original 215-record Kaggle CSV remains untouched, while the reproducible 9,000-record synthetic dataset powers the full CampusPlacementAI specification.

---

## 2. Verified Dataset Summary

| Metric | Measured Value |
|---|---:|
| Total Records | 9,000 |
| Total Attributes | 21 |
| Duplicate Rows | 0 |
| Unique `student_id`s | 9,000 |
| Placed Records | 5,497 (61.08%) |
| Not Placed Records | 3,503 (38.92%) |
| Average CGPA | 7.34 |
| Average Coding Score | 59.29 |
| Placed Mean / Median Salary (LPA) | 9.77 / 9.19 LPA |
| `salary_lpa` Nulls (Strictly Not Placed) | 3,503 |

---

## 3. Limitations

1. Because no genuine 9,000-row public institutional dataset with these exact 21 attributes exists locally, distributions and correlations reflect documented synthetic generation rules (`seed=42`) rather than real university records.
2. Findings and predictive models trained on this dataset demonstrate end-to-end engineering methodology and should not be interpreted as empirical hiring statistics from a real institution.
