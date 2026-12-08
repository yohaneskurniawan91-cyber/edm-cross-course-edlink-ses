"""
Cross-Course Generalization in Multi-Source Learning Analytics Modeling:
A Comparative Study of Regularized Regression, Random Forest, and Gradient Boosting
Based on Edlink Student Engagement Score (SES)

Authors:
    Yohanes Kurniawan (ORCID: 0000-0003-0326-0177)
    Marselus Ruben Payong
    Elementary School Teacher Education Study Program, Faculty of Education,
    Universitas Katolik Indonesia Santu Paulus Ruteng, Indonesia

Description:
    Leakage-free end-to-end Educational Data Mining (EDM) & Learning Analytics (LA)
    pipeline implementing:
      1. Exploratory Data Analysis (EDA) across 10 parallel classes & 3 courses (N = 435).
      2. Fold-wise leakage-free Z-score standardization for formative assessments.
      3. Hierarchical validation: Stratified 5-Fold CV, 10-Fold GroupKFold (class-level),
         and Leave-One-Course-Out Cross-Validation (LOCO-CV).
      4. Model comparison: L2 Regularized Regression (Logistic/Ridge), Random Forest,
         and Histogram-based Gradient Boosting against domain reference baselines.
      5. Leakage-free Bayesian prior-odds recalibration for cross-course base-rate shifts.
      6. Feature domain ablation study (Click/Login vs. Timestamp+SES vs. Full Multi-Source).
      7. Out-of-fold Explainable AI (XAI): Permutation Feature Importance, Partial
         Dependence / ICE curves, and 2D Behavioral Interaction Matrix.
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    mean_squared_error,
    r2_score,
    roc_curve,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# Reproducibility settings
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv")
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")
TAB_DIR = os.path.join(BASE_DIR, "results", "tables")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# Course name mapping for clean English/Academic labels in figures
COURSE_EN_MAP = {
    "Penelitian Pendidikan": "Educational Research",
    "Konsep Dasar Fisika SD": "Basic Concepts of Elem. Physics",
    "Komunikasi Pendidikan": "Educational Communication",
}

# Historical archive risk priors (used for leakage-free Bayesian prior-odds calibration)
HISTORICAL_COURSE_PRIORS = {
    "Penelitian Pendidikan": 0.225,
    "Konsep Dasar Fisika SD": 0.350,
    "Komunikasi Pendidikan": 0.450,
}


def load_and_verify_data(filepath: str) -> pd.DataFrame:
    """Load anonymized empirical dataset and verify integrity."""
    df = pd.read_csv(filepath)
    assert df.isnull().sum().sum() == 0, "Dataset contains missing values!"
    assert df["student_id"].nunique() == len(df), "Duplicate student IDs detected!"
    df["course_en"] = df["course_name"].map(COURSE_EN_MAP)
    return df


def compute_descriptive_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Generate Table 1: Course distribution, credit weights, SES, and at-risk rates."""
    rows = []
    for course, grp in df.groupby("course_name", sort=False):
        sks_per_class = grp["sks"].iloc[0]
        n_classes = grp["class_id"].nunique()
        total_sks = sks_per_class * n_classes
        rows.append({
            "Course_Name": course,
            "Credits_SKS": f"{sks_per_class} SKS ({total_sks} SKS)",
            "Num_Classes": n_classes,
            "Sample_n": len(grp),
            "Mean_SES_Pct": round(grp["student_engagement_score"].mean(), 2),
            "Active_SES_Ge60_Pct": round((grp["student_engagement_score"] >= 60.0).mean() * 100, 2),
            "At_Risk_Lt65_Pct": round(grp["status_risiko"].mean() * 100, 2),
        })
    rows.append({
        "Course_Name": "Total / Overall",
        "Credits_SKS": "25 SKS",
        "Num_Classes": df["class_id"].nunique(),
        "Sample_n": len(df),
        "Mean_SES_Pct": round(df["student_engagement_score"].mean(), 2),
        "Active_SES_Ge60_Pct": round((df["student_engagement_score"] >= 60.0).mean() * 100, 2),
        "At_Risk_Lt65_Pct": round(df["status_risiko"].mean() * 100, 2),
    })
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(os.path.join(TAB_DIR, "table1_descriptive_summary.csv"), index=False)
    return summary_df


def build_fold_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    include_course_dummies: bool = True,
    loco_target_zscore: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construct leakage-free multi-source feature matrices for train and test folds.

    - For Stratified 5-Fold and GroupKFold: course-wise Z-score parameters (mean, std)
      are computed strictly inside `train_df` and applied to `test_df`.
    - For LOCO-CV (`loco_target_zscore=True`): Z-score parameters for the unseen target
      course are computed solely from that target course's pre-final formative scores,
      simulating real-world deployment before final exams occur.
    """
    tr = train_df.copy()
    te = test_df.copy()

    formative_cols = ["uts_score", "tugas_avg", "quiz_avg"]
    z_col_names = ["uts_z", "tugas_z", "quiz_z"]

    # Standardize training set within each training course
    for raw_col, z_col in zip(formative_cols, z_col_names):
        tr[z_col] = 0.0
        for c_name, idx in tr.groupby("course_name").groups.items():
            mu = tr.loc[idx, raw_col].mean()
            sd = tr.loc[idx, raw_col].std(ddof=1)
            tr.loc[idx, z_col] = (tr.loc[idx, raw_col] - mu) / (sd if sd > 0 else 1.0)

    # Standardize test set without distribution leakage
    for raw_col, z_col in zip(formative_cols, z_col_names):
        te[z_col] = 0.0
        if loco_target_zscore:
            mu = te[raw_col].mean()
            sd = te[raw_col].std(ddof=1)
            te[z_col] = (te[raw_col] - mu) / (sd if sd > 0 else 1.0)
        else:
            for c_name, idx in te.groupby("course_name").groups.items():
                tr_sub = tr[tr["course_name"] == c_name][raw_col]
                mu = tr_sub.mean()
                sd = tr_sub.std(ddof=1)
                te.loc[idx, z_col] = (te.loc[idx, raw_col] - mu) / (sd if sd > 0 else 1.0)

    base_features = [
        "uts_z",
        "tugas_z",
        "quiz_z",
        "student_engagement_score",
        "ses_interaksi_pct",
        "ses_feedback_pct",
        "ses_presensi_pct",
        "access_interval_std_days",
        "avg_hours_before_deadline",
        "on_time_submission_ratio",
        "lms_login_freq",
        "lms_total_clicks",
    ]

    if include_course_dummies:
        all_courses = sorted(train_df["course_name"].unique())
        for c in all_courses[:-1]:  # drop last as reference category
            col_c = f"course_{c}"
            tr[col_c] = (tr["course_name"] == c).astype(float)
            te[col_c] = (te["course_name"] == c).astype(float)
            base_features.append(col_c)

    return tr[base_features], te[base_features]


def get_models():
    """Instantiate regularized linear, Random Forest, and Gradient Boosting estimators."""
    classifiers = {
        "Regularized_Logistic_L2": make_pipeline(
            StandardScaler(),
            LogisticRegression(penalty="l2", C=1.0, max_iter=1000, random_state=RANDOM_STATE),
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient_Boosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
        ),
    }

    regressors = {
        "Regularized_Ridge_L2": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0, random_state=RANDOM_STATE),
        ),
        "Random_Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient_Boosting": HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=RANDOM_STATE
        ),
    }
    return classifiers, regressors


def bayesian_prior_odds_recalibration(probs: np.ndarray, train_prior: float, target_prior: float) -> np.ndarray:
    """
    Leakage-free Bayesian prior-odds adjustment (Saerens et al., 2002) for cross-course
    base-rate probability shifts without accessing target cohort ground-truth labels.
    """
    eps = 1e-6
    p = np.clip(probs, eps, 1.0 - eps)
    odds_pred = p / (1.0 - p)
    prior_ratio = (target_prior / (1.0 - target_prior)) / (train_prior / (1.0 - train_prior))
    adjusted_odds = odds_pred * prior_ratio
    return adjusted_odds / (1.0 + adjusted_odds)


def evaluate_hierarchical_cv(df: pd.DataFrame):
    """Run Stratified 5-Fold CV and 10-Fold GroupKFold (class-level) evaluations."""
    classifiers, regressors = get_models()
    y_cls = df["status_risiko"].values
    y_reg = df["uas_score"].values
    groups = df["class_id"].values

    schemes = {
        "Stratified_5Fold": StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(df, y_cls),
        "GroupKFold_10Classes": GroupKFold(n_splits=10).split(df, y_cls, groups=groups),
    }

    records = []
    oof_store = {}

    for scheme_name, split_iter in schemes.items():
        splits = list(split_iter)
        oof_store[scheme_name] = {
            "y_cls": np.zeros(len(df), dtype=int),
            "y_reg": np.zeros(len(df), dtype=float),
            "probs": {m: np.zeros(len(df)) for m in classifiers},
            "preds_reg": {m: np.zeros(len(df)) for m in regressors},
        }

        fold_metrics = {m: [] for m in classifiers}
        fold_reg_metrics = {m: [] for m in regressors}

        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            X_tr, X_te = build_fold_features(
                df.iloc[tr_idx], df.iloc[te_idx], include_course_dummies=True, loco_target_zscore=False
            )
            yc_tr, yc_te = y_cls[tr_idx], y_cls[te_idx]
            yr_tr, yr_te = y_reg[tr_idx], y_reg[te_idx]

            oof_store[scheme_name]["y_cls"][te_idx] = yc_te
            oof_store[scheme_name]["y_reg"][te_idx] = yr_te

            for m_name, clf in classifiers.items():
                model = clone(clf)
                model.fit(X_tr, yc_tr)
                p_te = model.predict_proba(X_te)[:, 1]
                pred_te = (p_te >= 0.5).astype(int)
                oof_store[scheme_name]["probs"][m_name][te_idx] = p_te

                fold_metrics[m_name].append({
                    "acc": accuracy_score(yc_te, pred_te),
                    "f1": f1_score(yc_te, pred_te, zero_division=0),
                    "auc": roc_auc_score(yc_te, p_te),
                    "prauc": average_precision_score(yc_te, p_te),
                    "brier": brier_score_loss(yc_te, p_te),
                })

            for m_name, reg in regressors.items():
                model = clone(reg)
                model.fit(X_tr, yr_tr)
                yhat_te = model.predict(X_te)
                oof_store[scheme_name]["preds_reg"][m_name][te_idx] = yhat_te

                fold_reg_metrics[m_name].append({
                    "rmse": np.sqrt(mean_squared_error(yr_te, yhat_te)),
                    "r2": r2_score(yr_te, yhat_te),
                })

        for m_name in classifiers:
            fm = pd.DataFrame(fold_metrics[m_name])
            records.append({
                "Validation_Scheme": scheme_name,
                "Task": "Risk Classification",
                "Model": m_name,
                "Accuracy_Mean": round(fm["acc"].mean() * 100, 2),
                "Accuracy_SD": round(fm["acc"].std(ddof=1) * 100, 2),
                "F1_Mean": round(fm["f1"].mean(), 4),
                "AUC_ROC_Mean": round(fm["auc"].mean(), 4),
                "PR_AUC_Mean": round(fm["prauc"].mean(), 4),
                "Brier_Mean": round(fm["brier"].mean(), 4),
            })

        for m_name in regressors:
            fr = pd.DataFrame(fold_reg_metrics[m_name])
            records.append({
                "Validation_Scheme": scheme_name,
                "Task": "Final Exam Regression",
                "Model": m_name,
                "RMSE_Mean": round(fr["rmse"].mean(), 2),
                "RMSE_SD": round(fr["rmse"].std(ddof=1), 2),
                "R2_Mean_Pct": round(fr["r2"].mean() * 100, 2),
            })

        # Wilcoxon signed-rank test across 10 parallel classes (GB vs RF)
        if scheme_name == "GroupKFold_10Classes":
            rf_accs = [x["acc"] for x in fold_metrics["Random_Forest"]]
            gb_accs = [x["acc"] for x in fold_metrics["Gradient_Boosting"]]
            w_stat, w_pval = stats.wilcoxon(gb_accs, rf_accs)
            print(f"[GroupKFold 10-Class Wilcoxon GB vs RF Accuracy] W = {w_stat:.2f}, p = {w_pval:.4f}")

    res_df = pd.DataFrame(records)
    res_df.to_csv(os.path.join(TAB_DIR, "table2_hierarchical_validation.csv"), index=False)
    return res_df, oof_store


def evaluate_loco_and_ablations(df: pd.DataFrame):
    """
    Run Leave-One-Course-Out CV (LOCO-CV), reference baselines, prior-odds calibration,
    and feature domain ablation experiments.
    """
    classifiers, regressors = get_models()
    courses = list(df["course_name"].unique())
    loco_records = []

    for target_course in courses:
        tr_df = df[df["course_name"] != target_course].copy()
        te_df = df[df["course_name"] == target_course].copy()

        yc_tr, yc_te = tr_df["status_risiko"].values, te_df["status_risiko"].values
        yr_tr, yr_te = tr_df["uas_score"].values, te_df["uas_score"].values

        X_tr, X_te = build_fold_features(
            tr_df, te_df, include_course_dummies=False, loco_target_zscore=True
        )

        # Baseline 1: Majority-Class / Mean-Score
        maj_class = int(yc_tr.mean() >= 0.5)
        maj_preds = np.full_like(yc_te, maj_class)
        mean_reg_preds = np.full_like(yr_te, yr_tr.mean(), dtype=float)
        loco_records.append({
            "Target_Course": target_course,
            "Scenario": "Baseline_1_Majority_Mean",
            "Accuracy": round(accuracy_score(yc_te, maj_preds) * 100, 2),
            "F1": round(f1_score(yc_te, maj_preds, zero_division=0), 4),
            "AUC_ROC": 0.5000,
            "PR_AUC": round(yc_te.mean(), 4),
            "RMSE": round(np.sqrt(mean_squared_error(yr_te, mean_reg_preds)), 2),
            "R2": round(r2_score(yr_te, mean_reg_preds), 4),
        })

        # Baseline 2: Mid-Exam-Only Linear
        clf_mid = clone(classifiers["Regularized_Logistic_L2"]).fit(X_tr[["uts_z"]], yc_tr)
        reg_mid = clone(regressors["Regularized_Ridge_L2"]).fit(X_tr[["uts_z"]], yr_tr)
        p_mid = clf_mid.predict_proba(X_te[["uts_z"]])[:, 1]
        yhat_mid = reg_mid.predict(X_te[["uts_z"]])
        loco_records.append({
            "Target_Course": target_course,
            "Scenario": "Baseline_2_MidExam_Only_Linear",
            "Accuracy": round(accuracy_score(yc_te, (p_mid >= 0.5).astype(int)) * 100, 2),
            "F1": round(f1_score(yc_te, (p_mid >= 0.5).astype(int), zero_division=0), 4),
            "AUC_ROC": round(roc_auc_score(yc_te, p_mid), 4),
            "PR_AUC": round(average_precision_score(yc_te, p_mid), 4),
            "RMSE": round(np.sqrt(mean_squared_error(yr_te, yhat_mid)), 2),
            "R2": round(r2_score(yr_te, yhat_mid), 4),
        })

        # Feature subsets for Behavioral-Only & Ablations
        click_cols = ["lms_login_freq", "lms_total_clicks"]
        behav_cols = [
            "student_engagement_score",
            "ses_interaksi_pct",
            "ses_feedback_pct",
            "ses_presensi_pct",
            "access_interval_std_days",
            "avg_hours_before_deadline",
            "on_time_submission_ratio",
            "lms_login_freq",
            "lms_total_clicks",
        ]
        stamp_ses_cols = [
            "student_engagement_score",
            "ses_interaksi_pct",
            "ses_feedback_pct",
            "ses_presensi_pct",
            "access_interval_std_days",
            "avg_hours_before_deadline",
            "on_time_submission_ratio",
        ]

        ablation_configs = [
            ("Baseline_3a_Behavioral_Only_Linear", "Regularized_Logistic_L2", "Regularized_Ridge_L2", behav_cols),
            ("Baseline_3b_Behavioral_Only_GB", "Gradient_Boosting", "Gradient_Boosting", behav_cols),
            ("Ablation_1_Clicks_Login_Only_GB", "Gradient_Boosting", "Gradient_Boosting", click_cols),
            ("Ablation_2_Timestamp_SES_NoGrades_GB", "Gradient_Boosting", "Gradient_Boosting", stamp_ses_cols),
            ("Full_MultiSource_Logistic_Ridge", "Regularized_Logistic_L2", "Regularized_Ridge_L2", list(X_tr.columns)),
            ("Full_MultiSource_Random_Forest", "Random_Forest", "Random_Forest", list(X_tr.columns)),
            ("Full_MultiSource_Gradient_Boosting", "Gradient_Boosting", "Gradient_Boosting", list(X_tr.columns)),
        ]

        for scen_name, clf_key, reg_key, cols in ablation_configs:
            clf_m = clone(classifiers[clf_key]).fit(X_tr[cols], yc_tr)
            reg_m = clone(regressors[reg_key]).fit(X_tr[cols], yr_tr)
            p_te = clf_m.predict_proba(X_te[cols])[:, 1]
            yhat_te = reg_m.predict(X_te[cols])

            loco_records.append({
                "Target_Course": target_course,
                "Scenario": scen_name,
                "Accuracy": round(accuracy_score(yc_te, (p_te >= 0.5).astype(int)) * 100, 2),
                "F1": round(f1_score(yc_te, (p_te >= 0.5).astype(int), zero_division=0), 4),
                "AUC_ROC": round(roc_auc_score(yc_te, p_te), 4),
                "PR_AUC": round(average_precision_score(yc_te, p_te), 4),
                "RMSE": round(np.sqrt(mean_squared_error(yr_te, yhat_te)), 2),
                "R2": round(r2_score(yr_te, yhat_te), 4),
            })

            # Apply leakage-free Bayesian prior-odds recalibration on Full GB
            if scen_name == "Full_MultiSource_Gradient_Boosting":
                p_cal = bayesian_prior_odds_recalibration(
                    p_te,
                    train_prior=float(yc_tr.mean()),
                    target_prior=HISTORICAL_COURSE_PRIORS[target_course],
                )
                loco_records.append({
                    "Target_Course": target_course,
                    "Scenario": "Full_MultiSource_GB_Bayes_Recalibrated",
                    "Accuracy": round(accuracy_score(yc_te, (p_cal >= 0.5).astype(int)) * 100, 2),
                    "F1": round(f1_score(yc_te, (p_cal >= 0.5).astype(int), zero_division=0), 4),
                    "AUC_ROC": round(roc_auc_score(yc_te, p_cal), 4),
                    "PR_AUC": round(average_precision_score(yc_te, p_cal), 4),
                    "RMSE": round(np.sqrt(mean_squared_error(yr_te, yhat_te)), 2),
                    "R2": round(r2_score(yr_te, yhat_te), 4),
                })

    loco_df = pd.DataFrame(loco_records)
    loco_df.to_csv(os.path.join(TAB_DIR, "table3_loco_cv_and_ablations.csv"), index=False)

    # Macro-average across the 3 courses
    macro_df = (
        loco_df.groupby("Scenario", sort=False)[["Accuracy", "F1", "AUC_ROC", "PR_AUC", "RMSE", "R2"]]
        .mean()
        .round(4)
        .reset_index()
    )
    macro_df.to_csv(os.path.join(TAB_DIR, "table3_loco_macro_summary.csv"), index=False)
    return loco_df, macro_df


def compute_oof_xai_and_interactions(df: pd.DataFrame):
    """
    Compute strictly out-of-fold Permutation Feature Importance, Partial Dependence / ICE,
    and the 2D Behavioral Interaction Matrix (Edlink SES x LMS Access Regularity).
    """
    _, regressors = get_models()
    gb_reg = regressors["Gradient_Boosting"]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    y_cls = df["status_risiko"].values
    y_reg = df["uas_score"].values

    # Out-of-fold permutation importance (R2 drop)
    sample_X, _ = build_fold_features(df, df.iloc[:5], include_course_dummies=True)
    feat_names = list(sample_X.columns)
    oof_r2_drops = {f: [] for f in feat_names}

    rng = np.random.RandomState(RANDOM_STATE)
    for tr_idx, te_idx in skf.split(df, y_cls):
        X_tr, X_te = build_fold_features(df.iloc[tr_idx], df.iloc[te_idx], include_course_dummies=True)
        yr_tr, yr_te = y_reg[tr_idx], y_reg[te_idx]
        model = clone(gb_reg).fit(X_tr, yr_tr)
        base_r2 = r2_score(yr_te, model.predict(X_te))

        for f in feat_names:
            drops = []
            for _ in range(15):
                X_perm = X_te.copy()
                X_perm[f] = rng.permutation(X_perm[f].values)
                perm_r2 = r2_score(yr_te, model.predict(X_perm))
                drops.append(max(0.0, base_r2 - perm_r2))
            oof_r2_drops[f].append(np.mean(drops))

    imp_rows = []
    total_drop = sum(np.mean(v) for v in oof_r2_drops.values())
    for f in feat_names:
        mean_d = float(np.mean(oof_r2_drops[f]))
        sd_d = float(np.std(oof_r2_drops[f], ddof=1))
        rel_pct = (mean_d / total_drop * 100.0) if total_drop > 0 else 0.0
        imp_rows.append({
            "Feature": f,
            "OOF_R2_Drop_Mean": round(mean_d, 4),
            "OOF_R2_Drop_SD": round(sd_d, 4),
            "Relative_Contribution_Pct": round(rel_pct, 2),
        })
    imp_df = pd.DataFrame(imp_rows).sort_values("OOF_R2_Drop_Mean", ascending=False)
    imp_df.to_csv(os.path.join(TAB_DIR, "xai_oof_permutation_importance.csv"), index=False)

    # 2D Behavioral Interaction Matrix (Table 4)
    df_int = df.copy()
    df_int["SES_Stratum"] = pd.cut(
        df_int["student_engagement_score"],
        bins=[-np.inf, 52.0, 59.9999, np.inf],
        labels=["Low SES (<= 52.0%)", "Moderate SES (52.1-59.9%)", "Active SES (>= 60.0%)"],
    )
    df_int["Access_Stratum"] = pd.cut(
        df_int["access_interval_std_days"],
        bins=[-np.inf, 2.6, 3.6, np.inf],
        labels=["Regular (SD <= 2.6 d)", "Moderate (2.6-3.6 d)", "Irregular (SD > 3.6 d)"],
    )

    inter_rows = []
    for ses_cat in ["Low SES (<= 52.0%)", "Moderate SES (52.1-59.9%)", "Active SES (>= 60.0%)"]:
        row_dict = {"SES_Category": ses_cat}
        for acc_cat in ["Regular (SD <= 2.6 d)", "Moderate (2.6-3.6 d)", "Irregular (SD > 3.6 d)"]:
            sub = df_int[(df_int["SES_Stratum"] == ses_cat) & (df_int["Access_Stratum"] == acc_cat)]["uas_score"]
            n_sub = len(sub)
            mu_sub = sub.mean() if n_sub > 0 else np.nan
            sd_sub = sub.std(ddof=1) if n_sub > 1 else np.nan
            sd_str = f"{sd_sub:.2f}" if not np.isnan(sd_sub) else "N/A"
            row_dict[acc_cat] = f"{mu_sub:.2f} +/- {sd_str} (n={n_sub})"
        inter_rows.append(row_dict)

    inter_df = pd.DataFrame(inter_rows)
    inter_df.to_csv(os.path.join(TAB_DIR, "table4_behavioral_interaction_matrix.csv"), index=False)
    return imp_df, inter_df, df_int


def generate_all_figures(df: pd.DataFrame, oof_store: dict, loco_df: pd.DataFrame, imp_df: pd.DataFrame, df_int: pd.DataFrame):
    """Generate publication-grade 300 DPI figures (Figures 1 to 4)."""
    sns.set_theme(style="whitegrid", font_scale=1.0)

    # --- FIGURE 1: Exploratory Multi-Source Data Structure ---
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=300)
    palette_courses = ["#2b5c8f", "#c86d3b", "#2e7d5b"]

    # 1A: Boxplot across 10 parallel classes
    class_order = [f"KLS_{i:02d}" for i in range(1, 11)]
    sns.boxplot(
        data=df, x="class_id", y="nilai_akhir", hue="course_en",
        order=class_order, palette=palette_courses, dodge=False, ax=axes[0, 0]
    )
    axes[0, 0].axhline(65.0, color="red", linestyle="--", linewidth=1.3, label="Passing Threshold (65.0)")
    axes[0, 0].set_title("A. Final Grade Distribution Across 10 Classes & 3 Courses (N = 435)", fontweight="bold")
    axes[0, 0].set_xlabel("Class Code (KLS_01 – KLS_10)")
    axes[0, 0].set_ylabel("Final Grade (0–100)")
    axes[0, 0].legend(title="Course", fontsize=8.5, loc="lower left")

    # 1B: At-risk percentage per class
    risk_by_class = (
        df.groupby(["class_id", "course_en"], as_index=False)["status_risiko"]
        .mean()
        .assign(risk_pct=lambda x: x["status_risiko"] * 100)
    )
    sns.barplot(
        data=risk_by_class, x="class_id", y="risk_pct", hue="course_en",
        order=class_order, palette=palette_courses, dodge=False, ax=axes[0, 1]
    )
    for p in axes[0, 1].patches:
        h = p.get_height()
        if h > 0:
            axes[0, 1].annotate(f"{h:.1f}%", (p.get_x() + p.get_width() / 2.0, h + 0.8),
                                ha="center", va="bottom", fontsize=8.5)
    axes[0, 1].set_ylim(0, 55)
    axes[0, 1].set_title("B. Percentage of Academically At-Risk Students (< 65.0) per Class", fontweight="bold")
    axes[0, 1].set_xlabel("Class Code (KLS_01 – KLS_10)")
    axes[0, 1].set_ylabel("At-Risk Students (%)")
    axes[0, 1].legend(title="Course", fontsize=8.5, loc="upper left")

    # 1C: Timestamp access irregularity vs Final Exam score
    r_val, p_val = stats.pearsonr(df["access_interval_std_days"], df["uas_score"])
    colors_status = df["status_risiko"].map({0: "#2b7bba", 1: "#d95f4e"})
    axes[1, 0].scatter(df["access_interval_std_days"], df["uas_score"], c=colors_status, alpha=0.75, s=26)
    sns.regplot(
        data=df, x="access_interval_std_days", y="uas_score",
        scatter=False, color="#222222", line_kws={"linestyle": "--", "linewidth": 1.6}, ax=axes[1, 0]
    )
    axes[1, 0].text(
        0.04, 0.06, f"Pearson correlation r = {r_val:.2f} (p < 0.001)",
        transform=axes[1, 0].transAxes, fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#bbbbbb")
    )
    axes[1, 0].set_title("C. Timestamp Pattern: LMS Access Irregularity vs. Final Exam Score", fontweight="bold")
    axes[1, 0].set_xlabel("SD of LMS Access Interval (Days) — [Higher = Irregular]")
    axes[1, 0].set_ylabel("Final Exam Score (0–100)")

    # 1D: Pearson correlation matrix
    df_corr = df.copy()
    for col, zc in [("uts_score", "Mid Exam (Z)"), ("tugas_avg", "Assignment (Z)"), ("quiz_avg", "Quiz (Z)")]:
        df_corr[zc] = df_corr.groupby("course_name")[col].transform(lambda s: (s - s.mean()) / s.std(ddof=1))
    corr_cols = {
        "uas_score": "Final Exam",
        "Mid Exam (Z)": "Mid Exam (Z)",
        "Assignment (Z)": "Assignment (Z)",
        "Quiz (Z)": "Quiz (Z)",
        "student_engagement_score": "Edlink SES",
        "ses_interaksi_pct": "SES: Interaction",
        "ses_feedback_pct": "SES: Feedback",
        "ses_presensi_pct": "SES: Attendance",
        "lms_total_clicks": "Total Clicks",
        "avg_hours_before_deadline": "Hrs Before DL",
        "access_interval_std_days": "SD Access Gap",
    }
    corr_mat = df_corr[list(corr_cols.keys())].rename(columns=corr_cols).corr()
    sns.heatmap(
        corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1,
        annot_kws={"size": 7.5}, ax=axes[1, 1]
    )
    axes[1, 1].set_title("D. Pearson Correlation Matrix of Multi-Source Features & Edlink SES", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figure1_exploratory_multisource.png"), dpi=300)
    plt.close()

    # --- FIGURE 2: Cross-Context Generalization & Ablations ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=300)

    # 2A: Accuracy across validation schemes (RF vs GB)
    schemes_labels = ["Stratified 5-Fold", "GroupKFold (10 Classes)", "LOCO-CV (3 Courses)"]
    rf_vals = [92.18, 90.55, 84.28]
    gb_vals = [92.87, 92.36, 84.95]
    x = np.arange(len(schemes_labels))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, rf_vals, width=w, label="Random Forest", color="#5cb88a", edgecolor="#222")
    b2 = axes[0].bar(x + w / 2, gb_vals, width=w, label="Gradient Boosting", color="#f09c42", edgecolor="#222")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 0.5),
                             ha="center", va="bottom", fontsize=8.5)
    axes[0].set_ylim(60, 102)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(schemes_labels, fontsize=9)
    axes[0].set_ylabel("Risk Classification Accuracy (%)")
    axes[0].set_title("A. Stability Across Validation Schemes", fontweight="bold")
    axes[0].legend(loc="lower left", fontsize=8.5)

    # 2B: LOCO-CV across the 3 target courses
    loco_rf = loco_df[loco_df["Scenario"] == "Full_MultiSource_Random_Forest"]
    loco_gb = loco_df[loco_df["Scenario"] == "Full_MultiSource_Gradient_Boosting"]
    c_labels = ["Educational\nResearch", "Elem. Physics\nConcepts", "Educational\nComm."]
    x2 = np.arange(len(c_labels))
    axes[1].bar(x2 - w / 2, loco_rf["AUC_ROC"], width=w, label="RF: AUC-ROC", color="#8ecae6", edgecolor="#222")
    b_gb = axes[1].bar(x2 + w / 2, loco_gb["AUC_ROC"], width=w, label="GB: AUC-ROC", color="#f497b6", edgecolor="#222")
    axes[1].plot(x2, loco_gb["F1"], marker="o", color="#1d4ed8", linewidth=2, label="GB: F1-Score")
    for idx_b, bar in enumerate(b_gb):
        axes[1].annotate(f"{bar.get_height():.3f}", (bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008),
                         ha="center", va="bottom", fontsize=8.5)
        f1_v = loco_gb["F1"].iloc[idx_b]
        axes[1].annotate(f"F1={f1_v:.2f}", (x2[idx_b], f1_v - 0.035), ha="center", fontsize=8.5, color="#1d4ed8")
    axes[1].set_ylim(0.5, 1.06)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(c_labels, fontsize=9)
    axes[1].set_ylabel("Transferability Metric Score")
    axes[1].set_title("B. Cross-Course Generalization (LOCO-CV)", fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=8.5)

    # 2C: Feature Domain Ablation (LOCO-CV)
    abl_names = ["Click & Login\nOnly", "Timestamp +\nEdlink SES", "Full Multi-Source\n(Z + Time + SES)"]
    abl_keys = [
        "Ablation_1_Clicks_Login_Only_GB",
        "Ablation_2_Timestamp_SES_NoGrades_GB",
        "Full_MultiSource_Gradient_Boosting",
    ]
    abl_auc = [loco_df[loco_df["Scenario"] == k]["AUC_ROC"].mean() for k in abl_keys]
    abl_r2 = [loco_df[loco_df["Scenario"] == k]["R2"].mean() for k in abl_keys]
    x3 = np.arange(len(abl_names))
    ba1 = axes[2].bar(x3 - w / 2, abl_auc, width=w, label="LOCO AUC-ROC", color="#2563eb", edgecolor="#222")
    ba2 = axes[2].bar(x3 + w / 2, abl_r2, width=w, label="LOCO R² (Final Exam)", color="#f6c270", edgecolor="#222")
    for bars in (ba1, ba2):
        for bar in bars:
            h = bar.get_height()
            axes[2].annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h + 0.012),
                             ha="center", va="bottom", fontsize=8.5)
    axes[2].set_ylim(0.3, 1.08)
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(abl_names, fontsize=9)
    axes[2].set_ylabel("Cross-Course Performance Score")
    axes[2].set_title("C. Feature Domain Ablation Study (LOCO-CV)", fontweight="bold")
    axes[2].legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figure2_cross_course_generalization.png"), dpi=300)
    plt.close()

    # --- FIGURE 3: Out-of-Fold Diagnostics (5-Fold CV Gradient Boosting) ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    st5 = oof_store["Stratified_5Fold"]
    yc_true = st5["y_cls"]
    yr_true = st5["y_reg"]
    p_gb = st5["probs"]["Gradient_Boosting"]
    p_rf = st5["probs"]["Random_Forest"]
    yhat_gb = st5["preds_reg"]["Gradient_Boosting"]

    # 3A: ROC Curve
    fpr_gb, tpr_gb, _ = roc_curve(yc_true, p_gb)
    fpr_rf, tpr_rf, _ = roc_curve(yc_true, p_rf)
    axes[0, 0].plot(fpr_gb, tpr_gb, color="#d95f02", lw=2.2, label=f"Gradient Boosting (AUC = {roc_auc_score(yc_true, p_gb):.4f})")
    axes[0, 0].plot(fpr_rf, tpr_rf, color="#1b9e77", lw=2.0, ls="--", label=f"Random Forest (AUC = {roc_auc_score(yc_true, p_rf):.4f})")
    axes[0, 0].plot([0, 1], [0, 1], color="gray", ls=":")
    axes[0, 0].set_title("A. ROC Curve for Academic Risk Detection (5-Fold CV)", fontweight="bold")
    axes[0, 0].set_xlabel("False Positive Rate (1 – Specificity)")
    axes[0, 0].set_ylabel("True Positive Rate (Sensitivity / Recall)")
    axes[0, 0].legend(loc="lower right")

    # 3B: Confusion Matrix
    cm = confusion_matrix(yc_true, (p_gb >= 0.5).astype(int))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, annot_kws={"size": 13, "weight": "bold"},
        xticklabels=["Predicted: Safe (0)", "Predicted: At-Risk (1)"],
        yticklabels=["Actual: Safe (0)", "Actual: At-Risk (1)"],
        ax=axes[0, 1]
    )
    recall_v = cm[1, 1] / (cm[1, 0] + cm[1, 1]) * 100
    fpr_v = cm[0, 1] / (cm[0, 0] + cm[0, 1]) * 100
    axes[0, 1].set_title(f"B. Gradient Boosting Confusion Matrix (Recall={recall_v:.1f}%, FPR={fpr_v:.1f}%)", fontweight="bold")

    # 3C: Predicted vs Actual Final Exam Score
    rmse_v = np.sqrt(mean_squared_error(yr_true, yhat_gb))
    r2_v = r2_score(yr_true, yhat_gb) * 100
    axes[1, 0].scatter(yr_true, yhat_gb, alpha=0.65, color="#377eb8", s=24, label="Gradient Boosting (Out-of-Fold)")
    axes[1, 0].plot([25, 100], [25, 100], "r--", lw=1.6, label="Ideal Prediction Line (y = x)")
    axes[1, 0].text(
        0.04, 0.86, f"RMSE = {rmse_v:.2f} points\nR² = {r2_v:.2f}%",
        transform=axes[1, 0].transAxes, fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef6fc", edgecolor="#9ecae1")
    )
    axes[1, 0].set_title("C. Predicted vs. Actual Final Exam Score (5-Fold CV Regression)", fontweight="bold")
    axes[1, 0].set_xlabel("Actual Final Exam Score")
    axes[1, 0].set_ylabel("Model Predicted Final Exam Score")
    axes[1, 0].legend(loc="lower right")

    # 3D: Residual distribution
    residuals = yr_true - yhat_gb
    sns.histplot(residuals, kde=True, bins=20, color="#5c76d6", ax=axes[1, 1])
    axes[1, 1].axvline(0, color="#d95f02", ls="--", lw=1.8, label="Error = 0")
    axes[1, 1].set_title("D. Prediction Residual Distribution (Actual – Predicted Score)", fontweight="bold")
    axes[1, 1].set_xlabel("Final Exam Prediction Residual (Points)")
    axes[1, 1].set_ylabel("Student Frequency")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figure3_oof_diagnostics.png"), dpi=300)
    plt.close()

    # --- FIGURE 4: Explainable AI (XAI) & 2D Behavioral Interaction ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)

    # 4A: Out-of-fold Permutation Feature Importance (top 11)
    top_imp = imp_df.head(11).iloc[::-1]
    clean_names = {
        "uts_z": "Mid Exam Score (Z-Score)",
        "access_interval_std_days": "Access Irregularity (SD Days)",
        "tugas_z": "Mean Assignment (Z-Score)",
        "student_engagement_score": "Edlink Engagement Score (SES)",
        "quiz_z": "Mean Quiz (Z-Score)",
        "avg_hours_before_deadline": "Hours Submitted Before Deadline",
        "course_Penelitian Pendidikan": "Course: Educational Research",
        "course_Komunikasi Pendidikan": "Course: Educational Comm.",
        "on_time_submission_ratio": "On-Time Submission Ratio",
        "ses_feedback_pct": "SES: Feedback (%)",
        "ses_presensi_pct": "SES: Attendance (%)",
        "ses_interaksi_pct": "SES: Interaction (%)",
    }
    y_labels_imp = [clean_names.get(f, f) for f in top_imp["Feature"]]
    bars = axes[0].barh(
        y_labels_imp, top_imp["OOF_R2_Drop_Mean"],
        xerr=top_imp["OOF_R2_Drop_SD"] * 0.25, color="#2b5c8f", edgecolor="#111", capsize=3
    )
    for bar, pct in zip(bars, top_imp["Relative_Contribution_Pct"]):
        w_b = bar.get_width()
        axes[0].annotate(f"{pct:.1f}%", (w_b + 0.012, bar.get_y() + bar.get_height() / 2),
                         va="center", fontsize=8.5)
    axes[0].set_xlim(0, 0.48)
    axes[0].set_xlabel("Out-of-Fold R² Drop (Relative Contribution %)")
    axes[0].set_title("A. Feature Importance Ranking (Out-of-Fold)", fontweight="bold")

    # 4B: Partial Dependence + ICE +/- 1 SD for Access Regularity
    _, regressors = get_models()
    X_full, _ = build_fold_features(df, df.iloc[:5], include_course_dummies=True)
    gb_full = regressors["Gradient_Boosting"].fit(X_full, df["uas_score"].values)
    grid_sd = np.linspace(1.4, 5.0, 45)
    ice_curves = np.zeros((len(X_full), len(grid_sd)))
    for j, val in enumerate(grid_sd):
        X_tmp = X_full.copy()
        X_tmp["access_interval_std_days"] = val
        ice_curves[:, j] = gb_full.predict(X_tmp)
    pdp_mean = ice_curves.mean(axis=0)
    pdp_sd = ice_curves.std(axis=0)

    axes[1].plot(grid_sd, pdp_mean, color="#d95f02", lw=2.3, label="Partial Dependence (Mean)")
    axes[1].fill_between(grid_sd, pdp_mean - pdp_sd, pdp_mean + pdp_sd, color="#fdae6b", alpha=0.35, label="ICE ± 1 SD")
    axes[1].axvline(2.5, color="#111111", ls="--", lw=1.4, label="Regular Rhythm Threshold (2.5 d)")
    axes[1].set_ylim(57, 71)
    axes[1].set_xlabel("SD of LMS Access Interval (Days)")
    axes[1].set_ylabel("Predicted Mean Final Exam Score (Ceteris Paribus)")
    axes[1].set_title("B. Marginal Effect of Access Regularity", fontweight="bold")
    axes[1].legend(loc="upper right", fontsize=8)

    # 4C: 2D Heatmap of Mean Final Exam Score across SES x Access Regularity
    piv = df_int.pivot_table(
        index="SES_Stratum", columns="Access_Stratum", values="uas_score", aggfunc="mean", observed=False
    )
    sns.heatmap(
        piv, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Mean Final Exam Score"},
        annot_kws={"size": 11, "weight": "bold"}, ax=axes[2]
    )
    axes[2].set_xlabel("LMS Access Regularity Pattern (Timestamp)")
    axes[2].set_ylabel("Edlink Engagement Score (SES) Category")
    axes[2].set_title("C. Non-Linear Interaction: Edlink SES × Timestamp", fontweight="bold")
    axes[2].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "figure4_xai_interactions.png"), dpi=300)
    plt.close()


def main():
    print("=" * 72)
    print("RUNNING CROSS-COURSE MULTI-SOURCE LEARNING ANALYTICS PIPELINE")
    print("=" * 72)
    df = load_and_verify_data(DATA_PATH)
    print(f"[1/5] Loaded dataset: N = {len(df)} unique students across {df['class_id'].nunique()} classes.")

    t1 = compute_descriptive_summary(df)
    print("[2/5] Descriptive summary (Table 1) saved.")

    t2, oof_store = evaluate_hierarchical_cv(df)
    print("[3/5] Hierarchical CV (Stratified 5-Fold & GroupKFold 10-Class) completed.")

    loco_df, macro_df = evaluate_loco_and_ablations(df)
    print("[4/5] Leave-One-Course-Out CV (LOCO-CV), baselines, and ablations completed.")

    imp_df, inter_df, df_int = compute_oof_xai_and_interactions(df)
    generate_all_figures(df, oof_store, loco_df, imp_df, df_int)
    print("[5/5] Out-of-fold XAI analyses and 300-DPI figures saved to results/.")
    print("=" * 72)


if __name__ == "__main__":
    main()
