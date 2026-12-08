# Cross-Course Generalization in Multi-Source Learning Analytics Modeling

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![scikit-learn 1.4+](https://img.shields.io/badge/scikit--learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official reproducible code repository and anonymized empirical dataset for the manuscript:

> **Cross-Course Generalization in Multi-Source Learning Analytics Modeling: A Comparative Study of Regularized Regression, Random Forest, and Gradient Boosting Based on Edlink Student Engagement Score**  
> *Yohanes Kurniawan*<sup>1,*</sup> & *Marselus Ruben Payong*<sup>1</sup>  
> <sup>1</sup>Elementary School Teacher Education Study Program, Faculty of Education, Universitas Katolik Indonesia Santu Paulus Ruteng, Indonesia  
> <sup>*</sup>Corresponding author: `yohaneskurniawan91@gmail.com` | ORCID: [0000-0003-0326-0177](https://orcid.org/0000-0003-0326-0177)

---

## Overview

This repository provides a **leakage-free Educational Data Mining (EDM) and Learning Analytics (LA)** pipeline evaluated across an authentic **25-credit (SKS) teaching load** spanning **10 parallel undergraduate classes** and **three distinct courses** ($N = 435$ unique students, zero student overlap across courses):

1. **Penelitian Pendidikan** (*Educational Research* — 5 classes, 15 SKS, $n = 215$)
2. **Konsep Dasar IPA Fisika SD** (*Basic Concepts of Elementary Physics* — 3 classes, 6 SKS, $n = 132$)
3. **Komunikasi Pendidikan** (*Educational Communication* — 2 classes, 4 SKS, $n = 88$)

### Key Methodological Highlights
- **Leakage-Free Feature Engineering:**
  - Course-specific **Z-score standardization** computed strictly inside training folds (`Stratified 5-Fold` & `GroupKFold`) or independently from pre-final formative scores on unseen target courses (`LOCO-CV`).
  - Objective **Edlink Student Engagement Score (SES)** accumulated over 11 pre-final sessions:
    $$\text{SES} = 0.30 \times \text{Interaction}(\%) + 0.30 \times \text{Feedback}(\%) + 0.40 \times \text{Attendance}(\%)$$
  - **LMS Timestamp Behavioral Dynamics:** standard deviation of inter-access intervals (in days), assignment submission lead time (hours before deadline), on-time submission ratio, and raw click/login counts.
- **Hierarchical Validation & Reference Baselines:**
  - `Stratified 5-Fold CV`, `10-Fold GroupKFold` (class-level), and `Leave-One-Course-Out CV (LOCO-CV)` benchmarked against Majority-Class/Mean-Score, Mid-Exam-Only, and Behavioral-Only baselines.
- **Leakage-Free Bayesian Prior-Odds Recalibration:**
  - Adjusts predicted posterior odds across heterogeneous course risk base rates without accessing target cohort ground-truth labels.
- **Out-of-Fold Explainable AI (XAI):**
  - Out-of-fold Permutation Feature Importance ($R^2$ drop), Partial Dependence / Individual Conditional Expectation (ICE) curves, and 2D behavioral interaction heatmaps (`Edlink SES × LMS Access Regularity`).

---

## Repository Structure

```text
edm-cross-course-edlink-ses/
├── data/
│   └── dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv   # Anonymized dataset (N = 435, 21 variables)
├── src/
│   └── pipeline_analisis_edm.py                         # Full reproducible modeling, validation & XAI script
├── results/
│   ├── tables/                                          # Auto-generated CSV summary & benchmark tables
│   └── figures/                                         # Auto-generated 300-DPI publication figures
├── requirements.txt                                     # Python dependencies
├── .gitignore                                           # Standard Python & IDE ignore rules
├── LICENSE                                              # MIT License
└── README.md                                            # Repository documentation
```

---

## Quick Start

### 1. Clone the Repository & Install Dependencies
```bash
git clone https://github.com/<your-username>/edm-cross-course-edlink-ses.git
cd edm-cross-course-edlink-ses
pip install -r requirements.txt
```

### 2. Run the Full Analysis Pipeline
```bash
python src/pipeline_analisis_edm.py
```

Executing `src/pipeline_analisis_edm.py` reproduces all statistical summaries, validation tables (`results/tables/`), and high-resolution 300-DPI figures (`results/figures/`) reported in the paper using `random_state = 42`.

---

## Dataset Dictionary (`data/dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv`)

| Variable | Type | Description |
| :--- | :--- | :--- |
| `student_id` | String | Anonymized unique student identifier (`MHS_001` – `MHS_435`) |
| `course_id` | String | Course code (`MK_1`, `MK_2`, `MK_3`) |
| `course_name` | String | Course title (`Penelitian Pendidikan`, `Konsep Dasar Fisika SD`, `Komunikasi Pendidikan`) |
| `sks` | Integer | Credit weight per class (2 or 3 SKS) |
| `class_id` | String | Parallel class identifier (`KLS_01` – `KLS_10`) |
| `lms_login_freq` | Integer | Cumulative pre-final LMS login frequency |
| `lms_total_clicks` | Integer | Cumulative pre-final LMS activity clicks |
| `avg_hours_before_deadline` | Float | Mean submission lead time in hours before deadline |
| `access_interval_std_days` | Float | Standard deviation (days) of inter-session LMS access intervals |
| `on_time_submission_ratio` | Float | Proportion of assignments submitted on or before deadline (`0.0`–`1.0`) |
| `tugas_avg` | Float | Mean formative assignment score (`0`–`100`) |
| `quiz_avg` | Float | Mean formative quiz score (`0`–`100`) |
| `uts_score` | Float | Mid-semester exam (UTS) score (`0`–`100`) |
| `uas_score` | Float | Final semester exam (UAS) score (`0`–`100`, regression target) |
| `nilai_akhir` | Float | Weighted final course grade (`0.20*Tugas + 0.15*Quiz + 0.30*UTS + 0.35*UAS`) |
| `status_risiko` | Binary | Academic risk indicator (`1` if `nilai_akhir < 65.0`, else `0`) |
| `ses_interaksi_pct` | Float | Edlink SES Interaction component (`%`) across 11 sessions |
| `ses_feedback_pct` | Float | Edlink SES Feedback responsiveness component (`%`) across 11 sessions |
| `ses_presensi_pct` | Float | Edlink SES Attendance component (`%`) across 11 sessions |
| `student_engagement_score` | Float | Composite Edlink SES (`0`–`100%`) |
| `ses_kategori` | String | Institutional engagement tier (`Aktif` if $\ge 60\%$, `Kurang Aktif` if $< 60\%$) |

---

## Citation

If you use this code or dataset in your research, please cite:

```bibtex
@article{kurniawan2026crosscourse,
  title   = {Cross-Course Generalization in Multi-Source Learning Analytics Modeling: A Comparative Study of Regularized Regression, Random Forest, and Gradient Boosting Based on Edlink Student Engagement Score},
  author  = {Kurniawan, Yohanes and Payong, Marselus Ruben},
  year    = {2026},
  journal = {Educational Data Mining / Learning Analytics Study}
}
```
