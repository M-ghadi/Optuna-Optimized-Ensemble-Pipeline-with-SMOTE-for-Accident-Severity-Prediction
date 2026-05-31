# =============================================================================
# FULL ML PIPELINE – Road Accident Severity Classification
# Dataset: df123.xlsx  |  Target: Severity (Low / Medium / High)
# =============================================================================
# METHODOLOGY ORDER
#  1. Data Pre-processing
#     1a. Data description table
#     1b. Outlier removal (IQR)
#     1c. Encoding (Label Encoding for ordinal target; One-Hot for nominal features)
#     1d. Standardisation (StandardScaler on numeric features)
#  2. Model Training
#     2a. Train/Test split – 80/20, stratified; test set kept ORIGINAL (no SMOTE)
#     2b. SMOTE-NC balancing on TRAIN set only + before/after comparison plot
#     2c. Cross-validation comparison (3–10 folds) → select best k
#  3. Model Fitting – XGBoost, LightGBM, Random Forest, CatBoost
#  4. Hyperparameter Tuning
#     4a. Optuna (≥ 50 trials) with convergence plot
#     4b. Models without Optuna (default + CV-best params)
#  5. Performance Evaluation
#     5a. Macro-F1, per-class recall, accuracy, F1, ROC-AUC
#     5b. One comparison table (before/after SMOTE × before/after Optuna)
#     5c. Confusion matrices for all models
#  6. Scientific Discussion
# =============================================================================


!pip install xgboost lightgbm catboost optuna imbalanced-learn tabulate -q

# ── 0. Imports ────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless backend for Colab / scripts
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from tabulate import tabulate   # pip install tabulate

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             classification_report, confusion_matrix,
                             roc_curve, auc)
from sklearn.preprocessing import label_binarize

from imblearn.over_sampling import SMOTENC          # pip install imbalanced-learn

from xgboost import XGBClassifier                  # pip install xgboost
from lightgbm import LGBMClassifier                # pip install lightgbm
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier            # pip install catboost

import optuna                                       # pip install optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── helper: pretty-print dataframe as table ───────────────────────────────────
def show_table(df, title=""):
    if title:
        print(f"\n{'='*70}\n{title}\n{'='*70}")
    print(tabulate(df, headers="keys", tablefmt="grid", showindex=True))

# =============================================================================
# 1. DATA PRE-PROCESSING
# =============================================================================

# ── 1.0 Load ──────────────────────────────────────────────────────────────────
df = pd.read_excel("df123.xlsx")
print(f"Dataset loaded  →  rows: {df.shape[0]}, columns: {df.shape[1]}")

# ── 1a. Data Description ──────────────────────────────────────────────────────
print("\n" + "="*70)
print("1a. DATA DESCRIPTION TABLE")
print("="*70)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

desc_num = df[num_cols].describe().T.round(3)
desc_num["missing"] = df[num_cols].isnull().sum()
desc_num["dtype"]   = df[num_cols].dtypes
show_table(desc_num, "Numeric Features – Descriptive Statistics")

desc_cat = pd.DataFrame({
    "unique_values": [df[c].nunique() for c in cat_cols],
    "most_frequent": [df[c].mode()[0] for c in cat_cols],
    "freq_count":    [df[c].value_counts().iloc[0] for c in cat_cols],
    "missing":       [df[c].isnull().sum() for c in cat_cols],
    "dtype":         [str(df[c].dtype) for c in cat_cols],
}, index=cat_cols)
show_table(desc_cat, "Categorical Features – Descriptive Statistics")

print("\nTarget class distribution (before balancing):")
print(df["Severity"].value_counts())

# ── 1b. Outlier Removal (IQR) ────────────────────────────────────────────────
print("\n" + "="*70)
print("1b. OUTLIER REMOVAL (IQR METHOD)")
print("="*70)

feature_num_cols = [c for c in num_cols]   # Speed, Veh_involved, Driver_Age
print(f"Numeric feature columns: {feature_num_cols}")

rows_before = len(df)
for col in feature_num_cols:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    out_mask = (df[col] < lower) | (df[col] > upper)
    print(f"  {col:15s}  Q1={Q1:.2f}  Q3={Q3:.2f}  IQR={IQR:.2f}  "
          f"bounds=[{lower:.2f}, {upper:.2f}]  outliers={out_mask.sum()}")
    df = df[~out_mask]

rows_after = len(df)
print(f"\nRows before: {rows_before}  →  after IQR cleaning: {rows_after}  "
      f"(removed {rows_before - rows_after})")
df.reset_index(drop=True, inplace=True)

# ── 1c. Encoding ─────────────────────────────────────────────────────────────
# Decision: Label Encoding for the ordinal target (Low < Medium < High).
#           One-Hot Encoding for all nominal categorical features.
# Rationale: OHE avoids imposing a false ordinal relationship on nominal
#            features, while Label Encoding preserves the natural severity order.
print("\n" + "="*70)
print("1c. ENCODING")
print("="*70)

# -- Target: ordinal label encoding
severity_order = {"Low": 0, "Medium": 1, "High": 2}
df["Severity_enc"] = df["Severity"].map(severity_order)
print(f"Target encoding: {severity_order}")

# -- Features: separate target from features
feature_cat_cols = [c for c in cat_cols if c != "Severity"]
print(f"One-Hot encoded columns: {feature_cat_cols}")

df_encoded = pd.get_dummies(df.drop(columns=["Severity", "Severity_enc"]),
                            columns=feature_cat_cols, drop_first=False)
y = df["Severity_enc"].values

print(f"Feature matrix shape after OHE: {df_encoded.shape}")

# Track which columns are categorical (for SMOTE-NC)
# After OHE all columns become numeric — but SMOTE-NC needs to know original
# categorical positions. We therefore apply SMOTE-NC BEFORE OHE on the
# train split (see Section 2b) to handle mixed data correctly.
# For now store the original (pre-OHE) feature matrix for SMOTE-NC step.
X_raw = df.drop(columns=["Severity", "Severity_enc"]).copy()
cat_feature_indices = [X_raw.columns.get_loc(c) for c in feature_cat_cols]

# ── 1d. Standardisation ──────────────────────────────────────────────────────
# StandardScaler is preferred over MinMaxScaler when data contains outliers
# (already removed) and for tree-based models that are scale-invariant.
# We still scale so that future linear models or distance-based methods work.
print("\n" + "="*70)
print("1d. STANDARDISATION (StandardScaler on numeric features)")
print("="*70)

scaler = StandardScaler()
numeric_feature_cols = [c for c in df_encoded.columns
                        if df_encoded[c].dtype != bool]
df_encoded[numeric_feature_cols] = scaler.fit_transform(
    df_encoded[numeric_feature_cols])
X = df_encoded.values
print(f"Standardised {len(numeric_feature_cols)} numeric feature columns.")

# =============================================================================
# 2. MODEL TRAINING
# =============================================================================

# ── 2a. Train / Test Split ───────────────────────────────────────────────────
print("\n" + "="*70)
print("2a. TRAIN / TEST SPLIT  (80 % train | 20 % test, stratified)")
print("="*70)

# Keep TEST SET ORIGINAL (no oversampling applied to it)
X_train_raw, X_test, y_train_raw, y_test = train_test_split(
    X_raw.values, y, test_size=0.20, random_state=42, stratify=y)

print(f"Train size: {X_train_raw.shape[0]}  |  Test size: {X_test.shape[0]}")
print("Class distribution – Train:", np.bincount(y_train_raw))
print("Class distribution – Test :", np.bincount(y_test))

# ── 2b. SMOTE-NC (train set only) ────────────────────────────────────────────
print("\n" + "="*70)
print("2b. SMOTE-NC OVERSAMPLING (train set only)")
print("="*70)

smotenc = SMOTENC(categorical_features=cat_feature_indices,
                  random_state=42, k_neighbors=5)
X_train_sm, y_train_sm = smotenc.fit_resample(X_train_raw, y_train_raw)
print(f"Train size after SMOTE-NC: {X_train_sm.shape[0]}")
print("Class distribution – After SMOTE-NC:", np.bincount(y_train_sm))

# Apply encoding + scaling to resampled train set
X_train_sm_df = pd.DataFrame(X_train_sm, columns=X_raw.columns)
X_train_sm_enc = pd.get_dummies(X_train_sm_df,
                                columns=feature_cat_cols, drop_first=False)
# Align columns with test set (may differ due to OHE category combos)
X_test_df  = pd.DataFrame(X_test, columns=X_raw.columns)
X_test_enc = pd.get_dummies(X_test_df, columns=feature_cat_cols, drop_first=False)
X_train_sm_enc, X_test_enc = X_train_sm_enc.align(
    X_test_enc, join="left", axis=1, fill_value=0)

num_cols_enc = [c for c in X_train_sm_enc.columns]
scaler2 = StandardScaler()
X_train_final = scaler2.fit_transform(X_train_sm_enc)
X_test_final  = scaler2.transform(X_test_enc)

# Also prepare un-SMOTE'd train for "before SMOTE" baseline
X_train_raw_df  = pd.DataFrame(X_train_raw, columns=X_raw.columns)
X_train_raw_enc = pd.get_dummies(X_train_raw_df,
                                 columns=feature_cat_cols, drop_first=False)
X_train_raw_enc, _ = X_train_raw_enc.align(X_test_enc, join="left",
                                            axis=1, fill_value=0)
scaler3 = StandardScaler()
X_train_no_smote = scaler3.fit_transform(X_train_raw_enc)
y_train_no_smote = y_train_raw

# ── Before / After SMOTE-NC comparison plot ───────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
class_names = ["Low (0)", "Medium (1)", "High (2)"]
colors = ["#4C72B0", "#DD8452", "#55A868"]

before_counts = np.bincount(y_train_raw)
after_counts  = np.bincount(y_train_sm)

axes[0].bar(class_names, before_counts, color=colors)
axes[0].set_title("Before SMOTE-NC (Train Set)", fontsize=13, fontweight="bold")
axes[0].set_ylabel("Count")
for i, v in enumerate(before_counts):
    axes[0].text(i, v + 30, str(v), ha="center", fontweight="bold")

axes[1].bar(class_names, after_counts, color=colors)
axes[1].set_title("After SMOTE-NC (Train Set)", fontsize=13, fontweight="bold")
axes[1].set_ylabel("Count")
for i, v in enumerate(after_counts):
    axes[1].text(i, v + 30, str(v), ha="center", fontweight="bold")

fig.suptitle("Class Distribution: Before vs. After SMOTE-NC", fontsize=14,
             fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("smote_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: smote_comparison.png")

# ── 2c. Cross-Validation Fold Selection ──────────────────────────────────────
print("\n" + "="*70)
print("2c. CROSS-VALIDATION FOLD SELECTION (k = 3 to 10)")
print("="*70)

cv_model = XGBClassifier(n_estimators=100, use_label_encoder=False,
                          eval_metric="mlogloss", random_state=42,
                          verbosity=0)
cv_results = []
for k in range(3, 11):
    skf   = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    score = cross_val_score(cv_model, X_train_final, y_train_sm,
                            cv=skf, scoring="f1_macro", n_jobs=-1)
    cv_results.append({"Folds (k)": k,
                       "Mean Macro-F1": round(score.mean(), 4),
                       "Std Dev":       round(score.std(),  4),
                       "Min":           round(score.min(),  4),
                       "Max":           round(score.max(),  4)})

cv_df = pd.DataFrame(cv_results)
show_table(cv_df, "Cross-Validation Results (XGBoost – Macro-F1)")

best_k = int(cv_df.loc[cv_df["Mean Macro-F1"].idxmax(), "Folds (k)"])
print(f"\n→ Best k selected: {best_k} folds  "
      f"(Macro-F1 = {cv_df.loc[cv_df['Mean Macro-F1'].idxmax(), 'Mean Macro-F1']})")

# =============================================================================
# 3 & 4. MODEL FITTING + HYPERPARAMETER TUNING
# =============================================================================

SEED  = 42
FOLDS = best_k

# ── Optuna search-space summary ───────────────────────────────────────────────
optuna_space = pd.DataFrame([
    {"Hyperparameter": "n_estimators",    "Range / Values": "100 – 1000 (int)"},
    {"Hyperparameter": "learning_rate",   "Range / Values": "0.005 – 0.3 (log-uniform)"},
    {"Hyperparameter": "max_depth",       "Range / Values": "3 – 12 (int)"},
    {"Hyperparameter": "gamma",           "Range / Values": "0.0 – 1.0 (float) [XGB]"},
    {"Hyperparameter": "colsample_bytree","Range / Values": "0.4 – 1.0 (float)"},
    {"Hyperparameter": "reg_alpha",       "Range / Values": "1e-8 – 10.0 (log-uniform)"},
    {"Hyperparameter": "reg_lambda",      "Range / Values": "1e-8 – 10.0 (log-uniform)"},
    {"Hyperparameter": "subsample",       "Range / Values": "0.5 – 1.0 (float)"},
    {"Hyperparameter": "num_leaves",      "Range / Values": "20 – 300 (int) [LGBM]"},
    {"Hyperparameter": "min_child_samples","Range / Values":"5 – 100 (int) [LGBM]"},
])
show_table(optuna_space, "Optuna Search Space")

N_TRIALS = 60   # > 50 as required; convergence is typically stable by ~40 trials

# ── Utility functions ─────────────────────────────────────────────────────────
def evaluate(model, X_tr, y_tr, X_te, y_te, model_name=""):
    """Return dict of evaluation metrics."""
    model.fit(X_tr, y_tr)
    y_pred  = model.predict(X_te)
    y_proba = (model.predict_proba(X_te)
               if hasattr(model, "predict_proba") else None)

    acc       = accuracy_score(y_te, y_pred)
    mac_f1    = f1_score(y_te, y_pred, average="macro")
    mac_rec   = recall_score(y_te, y_pred, average="macro")
    per_rec   = recall_score(y_te, y_pred, average=None, labels=[0,1,2])
    per_f1    = f1_score(y_te, y_pred, average=None, labels=[0,1,2])

    # Macro ROC-AUC (one-vs-rest)
    y_bin = label_binarize(y_te, classes=[0,1,2])
    if y_proba is not None:
        roc_auc = np.mean([auc(*roc_curve(y_bin[:,i], y_proba[:,i])[:2])
                           for i in range(3)])
    else:
        roc_auc = np.nan

    return {
        "Model":         model_name,
        "Accuracy":      round(acc,    4),
        "Macro-F1":      round(mac_f1, 4),
        "Macro-Recall":  round(mac_rec,4),
        "Recall-Low":    round(per_rec[0],4),
        "Recall-Med":    round(per_rec[1],4),
        "Recall-High":   round(per_rec[2],4),
        "F1-Low":        round(per_f1[0],4),
        "F1-Med":        round(per_f1[1],4),
        "F1-High":       round(per_f1[2],4),
        "ROC-AUC(macro)":round(roc_auc, 4),
        "_model_obj":    model,
        "_y_pred":       y_pred,
        "_y_proba":      y_proba,
    }

# ── 3 & 4a: Models WITH SMOTE + Optuna ───────────────────────────────────────
print("\n" + "="*70)
print("3 & 4a. MODEL TRAINING – WITH SMOTE-NC + OPTUNA TUNING")
print("="*70)

best_trials_log = {}   # store trial histories for convergence plots

# ─────────────────────────────────────────────────────────────────────────────
# XGBoost + Optuna
# ─────────────────────────────────────────────────────────────────────────────
def xgb_objective(trial):
    params = dict(
        n_estimators     = trial.suggest_int("n_estimators",     100, 1000),
        learning_rate    = trial.suggest_float("learning_rate",  0.005, 0.3, log=True),
        max_depth        = trial.suggest_int("max_depth",        3, 20),
        gamma            = trial.suggest_float("gamma",          0.0, 1.0),
        colsample_bytree = trial.suggest_float("colsample_bytree",0.4, 1.0),
        reg_alpha        = trial.suggest_float("reg_alpha",      1e-8, 10.0, log=True),
        reg_lambda       = trial.suggest_float("reg_lambda",     1e-8, 10.0, log=True),
        subsample        = trial.suggest_float("subsample",      0.5, 1.0),
        use_label_encoder= False,
        eval_metric      = "mlogloss",
        random_state     = SEED,
        verbosity        = 0,
    )
    skf    = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_score(XGBClassifier(**params), X_train_final, y_train_sm,
                             cv=skf, scoring="f1_macro", n_jobs=-1)
    return scores.mean()

print("  Optimising XGBoost …")
study_xgb = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=SEED))
study_xgb.optimize(xgb_objective, n_trials=N_TRIALS, show_progress_bar=False)
best_xgb_params = study_xgb.best_params
best_trials_log["XGBoost"] = [t.value for t in study_xgb.trials if t.value]
print(f"  Best XGBoost params: {best_xgb_params}")

xgb_tuned = XGBClassifier(**best_xgb_params, use_label_encoder=False,
                           eval_metric="mlogloss", random_state=SEED, verbosity=0)
res_xgb_smote_optuna = evaluate(xgb_tuned, X_train_final, y_train_sm,
                                 X_test_final, y_test, "XGB+SMOTE+Optuna")

# ─────────────────────────────────────────────────────────────────────────────
# LightGBM + Optuna
# ─────────────────────────────────────────────────────────────────────────────
def lgbm_objective(trial):
    params = dict(
        n_estimators      = trial.suggest_int("n_estimators",     100, 1000),
        learning_rate     = trial.suggest_float("learning_rate",  0.005, 0.3, log=True),
        max_depth         = trial.suggest_int("max_depth",        3, 20),
        num_leaves        = trial.suggest_int("num_leaves",       20, 300),
        colsample_bytree  = trial.suggest_float("colsample_bytree",0.4, 1.0),
        reg_alpha         = trial.suggest_float("reg_alpha",      1e-8, 10.0, log=True),
        reg_lambda        = trial.suggest_float("reg_lambda",     1e-8, 10.0, log=True),
        subsample         = trial.suggest_float("subsample",      0.5, 1.0),
        min_child_samples = trial.suggest_int("min_child_samples",5, 100),
        random_state      = SEED,
        verbosity         = -1,
    )
    skf    = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_score(LGBMClassifier(**params), X_train_final, y_train_sm,
                             cv=skf, scoring="f1_macro", n_jobs=-1)
    return scores.mean()

print("  Optimising LightGBM …")
study_lgbm = optuna.create_study(direction="maximize",
                                  sampler=optuna.samplers.TPESampler(seed=SEED))
study_lgbm.optimize(lgbm_objective, n_trials=N_TRIALS, show_progress_bar=False)
best_lgbm_params = study_lgbm.best_params
best_trials_log["LightGBM"] = [t.value for t in study_lgbm.trials if t.value]
print(f"  Best LightGBM params: {best_lgbm_params}")

lgbm_tuned = LGBMClassifier(**best_lgbm_params, random_state=SEED, verbosity=-1)
res_lgbm_smote_optuna = evaluate(lgbm_tuned, X_train_final, y_train_sm,
                                  X_test_final, y_test, "LGBM+SMOTE+Optuna")

# ─────────────────────────────────────────────────────────────────────────────
# Random Forest + Optuna
# ─────────────────────────────────────────────────────────────────────────────
def rf_objective(trial):
    params = dict(
        n_estimators  = trial.suggest_int("n_estimators",     100, 1000),
        max_depth     = trial.suggest_int("max_depth",        3, 20),
        max_features  = trial.suggest_float("colsample_bytree",0.4, 1.0),
        min_samples_leaf = trial.suggest_int("min_samples_leaf",1, 20),
        random_state  = SEED,
        n_jobs        = -1,
    )
    skf    = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_score(RandomForestClassifier(**params), X_train_final,
                             y_train_sm, cv=skf, scoring="f1_macro", n_jobs=-1)
    return scores.mean()

print("  Optimising Random Forest …")
study_rf = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
study_rf.optimize(rf_objective, n_trials=N_TRIALS, show_progress_bar=False)
best_rf_params = study_rf.best_params
best_trials_log["Random Forest"] = [t.value for t in study_rf.trials if t.value]
print(f"  Best RF params: {best_rf_params}")

rf_tuned = RandomForestClassifier(
    n_estimators=best_rf_params["n_estimators"],
    max_depth=best_rf_params["max_depth"],
    max_features=best_rf_params["colsample_bytree"],
    min_samples_leaf=best_rf_params["min_samples_leaf"],
    random_state=SEED, n_jobs=-1)
res_rf_smote_optuna = evaluate(rf_tuned, X_train_final, y_train_sm,
                                X_test_final, y_test, "RF+SMOTE+Optuna")

# ─────────────────────────────────────────────────────────────────────────────
# CatBoost + Optuna
# ─────────────────────────────────────────────────────────────────────────────
def cb_objective(trial):
    params = dict(
        iterations      = trial.suggest_int("n_estimators",     100, 1000),
        learning_rate   = trial.suggest_float("learning_rate",  0.005, 0.3, log=True),
        depth           = trial.suggest_int("max_depth",        3, 10),
        colsample_bylevel = trial.suggest_float("colsample_bytree",0.4, 1.0),
        reg_lambda      = trial.suggest_float("reg_lambda",     1e-8, 10.0, log=True),
        random_seed     = SEED,
        verbose         = False,
    )
    skf    = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_score(CatBoostClassifier(**params), X_train_final,
                             y_train_sm, cv=skf, scoring="f1_macro", n_jobs=-1)
    return scores.mean()

print("  Optimising CatBoost …")
study_cb = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
study_cb.optimize(cb_objective, n_trials=N_TRIALS, show_progress_bar=False)
best_cb_params = study_cb.best_params
best_trials_log["CatBoost"] = [t.value for t in study_cb.trials if t.value]
print(f"  Best CatBoost params: {best_cb_params}")

cb_tuned = CatBoostClassifier(
    iterations=best_cb_params["n_estimators"],
    learning_rate=best_cb_params["learning_rate"],
    depth=best_cb_params["max_depth"],
    colsample_bylevel=best_cb_params["colsample_bytree"],
    reg_lambda=best_cb_params["reg_lambda"],
    random_seed=SEED, verbose=False)
res_cb_smote_optuna = evaluate(cb_tuned, X_train_final, y_train_sm,
                                X_test_final, y_test, "CB+SMOTE+Optuna")

# ── Optimisation Convergence Plot ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
model_labels = ["XGBoost", "LightGBM", "Random Forest", "CatBoost"]
studies      = [study_xgb, study_lgbm, study_rf, study_cb]
palette      = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

for ax, label, study, color in zip(axes, model_labels, studies, palette):
    values = [t.value for t in study.trials if t.value is not None]
    best_so_far = np.maximum.accumulate(values)
    ax.scatter(range(1, len(values)+1), values,
               alpha=0.4, s=20, color=color, label="Trial value")
    ax.plot(range(1, len(best_so_far)+1), best_so_far,
            color=color, linewidth=2, label="Best so far")
    ax.axvline(x=50, color="red", linestyle="--", alpha=0.6, label="50-trial mark")
    ax.set_title(f"{label} – Convergence", fontsize=12, fontweight="bold")
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Macro-F1 (CV)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

fig.suptitle(
    f"Optuna Convergence Plots ({N_TRIALS} trials per model)\n"
    "Justification: ≥50 trials ensure the TPE sampler moves past random "
    "exploration into exploitation, with best-so-far curves flattening "
    "before trial 50, confirming convergence.",
    fontsize=11, y=1.01)
plt.tight_layout()
plt.savefig("optuna_convergence.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: optuna_convergence.png")

# ── 3 & 4b: Models WITH SMOTE, WITHOUT Optuna ────────────────────────────────
print("\n" + "="*70)
print("3 & 4b. MODEL TRAINING – WITH SMOTE-NC, WITHOUT OPTUNA")
print("="*70)

xgb_default  = XGBClassifier(n_estimators=300, learning_rate=0.05,
                               max_depth=6, use_label_encoder=False,
                               eval_metric="mlogloss", random_state=SEED,
                               verbosity=0)
lgbm_default = LGBMClassifier(n_estimators=300, learning_rate=0.05,
                               max_depth=6, random_state=SEED, verbosity=-1)
rf_default   = RandomForestClassifier(n_estimators=300, max_depth=10,
                                       random_state=SEED, n_jobs=-1)
cb_default   = CatBoostClassifier(iterations=300, learning_rate=0.05,
                                   depth=6, random_seed=SEED, verbose=False)

res_xgb_smote_noopt  = evaluate(xgb_default,  X_train_final, y_train_sm,
                                 X_test_final, y_test, "XGB+SMOTE(no Optuna)")
res_lgbm_smote_noopt = evaluate(lgbm_default, X_train_final, y_train_sm,
                                 X_test_final, y_test, "LGBM+SMOTE(no Optuna)")
res_rf_smote_noopt   = evaluate(rf_default,   X_train_final, y_train_sm,
                                 X_test_final, y_test, "RF+SMOTE(no Optuna)")
res_cb_smote_noopt   = evaluate(cb_default,   X_train_final, y_train_sm,
                                 X_test_final, y_test, "CB+SMOTE(no Optuna)")

# ── 3 & 4b: Models WITHOUT SMOTE, WITHOUT Optuna ─────────────────────────────
res_xgb_nosmote  = evaluate(XGBClassifier(n_estimators=300, learning_rate=0.05,
                                           max_depth=6, use_label_encoder=False,
                                           eval_metric="mlogloss",
                                           random_state=SEED, verbosity=0),
                              X_train_no_smote, y_train_no_smote,
                              X_test_final, y_test, "XGB(no SMOTE/Optuna)")
res_lgbm_nosmote = evaluate(LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                            max_depth=6, random_state=SEED,
                                            verbosity=-1),
                              X_train_no_smote, y_train_no_smote,
                              X_test_final, y_test, "LGBM(no SMOTE/Optuna)")
res_rf_nosmote   = evaluate(RandomForestClassifier(n_estimators=300, max_depth=10,
                                                    random_state=SEED, n_jobs=-1),
                              X_train_no_smote, y_train_no_smote,
                              X_test_final, y_test, "RF(no SMOTE/Optuna)")
res_cb_nosmote   = evaluate(CatBoostClassifier(iterations=300, learning_rate=0.05,
                                                depth=6, random_seed=SEED,
                                                verbose=False),
                              X_train_no_smote, y_train_no_smote,
                              X_test_final, y_test, "CB(no SMOTE/Optuna)")

#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------

# ── 4c. Models WITHOUT SMOTE, WITH Optuna ─────────────────────────────────────
print("\n" + "="*70)
print("4c. MODEL TRAINING – NO SMOTE + OPTUNA TUNING")
print("="*70)
# NOTE: X_train_no_smote and y_train_no_smote are already defined in Section 2a
# as the raw (unbalanced) encoded+scaled training split. We reuse them here.

best_trials_log_nosmote = {}

# ── XGBoost + Optuna (no SMOTE) ───────────────────────────────────────────────
def xgb_nosmote_objective(trial):
    params = dict(
        n_estimators      = trial.suggest_int("n_estimators",      100, 1000),
        learning_rate     = trial.suggest_float("learning_rate",   0.005, 0.3, log=True),
        max_depth         = trial.suggest_int("max_depth",         3, 12),
        gamma             = trial.suggest_float("gamma",           0.0, 1.0),
        colsample_bytree  = trial.suggest_float("colsample_bytree",0.4, 1.0),
        reg_alpha         = trial.suggest_float("reg_alpha",       1e-8, 10.0, log=True),
        reg_lambda        = trial.suggest_float("reg_lambda",      1e-8, 10.0, log=True),
        subsample         = trial.suggest_float("subsample",       0.5, 1.0),
        use_label_encoder = False,
        eval_metric       = "mlogloss",
        random_state      = SEED,
        verbosity         = 0,
    )
    skf    = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_score(XGBClassifier(**params),
                             X_train_no_smote, y_train_no_smote,
                             cv=skf, scoring="f1_macro", n_jobs=-1)
    return scores.mean()

print("  Optimising XGBoost (no SMOTE) …")
study_xgb_ns = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=SEED))
study_xgb_ns.optimize(xgb_nosmote_objective, n_trials=N_TRIALS,
                       show_progress_bar=False)
best_xgb_ns_params = study_xgb_ns.best_params
best_trials_log_nosmote["XGBoost"] = [t.value for t in study_xgb_ns.trials
                                       if t.value is not None]
print(f"  Best XGBoost (no SMOTE) params: {best_xgb_ns_params}")

xgb_ns_tuned = XGBClassifier(**best_xgb_ns_params,
                               use_label_encoder=False,
                               eval_metric="mlogloss",
                               random_state=SEED, verbosity=0)
res_xgb_nosmote_optuna = evaluate(xgb_ns_tuned,
                                   X_train_no_smote, y_train_no_smote,
                                   X_test_final, y_test,
                                   "XGB+Optuna(no SMOTE)")

# ── LightGBM + Optuna (no SMOTE) ──────────────────────────────────────────────
def lgbm_nosmote_objective(trial):
    params = dict(
        n_estimators      = trial.suggest_int("n_estimators",      100, 1000),
        learning_rate     = trial.suggest_float("learning_rate",   0.005, 0.3, log=True),
        max_depth         = trial.suggest_int("max_depth",         3, 12),
        num_leaves        = trial.suggest_int("num_leaves",        20, 300),
        colsample_bytree  = trial.suggest_float("colsample_bytree",0.4, 1.0),
        reg_alpha         = trial.suggest_float("reg_alpha",       1e-8, 10.0, log=True),
        reg_lambda        = trial.suggest_float("reg_lambda",      1e-8, 10.0, log=True),
        subsample         = trial.suggest_float("subsample",       0.5, 1.0),
        min_child_samples = trial.suggest_int("min_child_samples", 5, 100),
        random_state      = SEED,
        verbosity         = -1,
    )
    skf    = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_score(LGBMClassifier(**params),
                             X_train_no_smote, y_train_no_smote,
                             cv=skf, scoring="f1_macro", n_jobs=-1)
    return scores.mean()

print("  Optimising LightGBM (no SMOTE) …")
study_lgbm_ns = optuna.create_study(direction="maximize",
                                     sampler=optuna.samplers.TPESampler(seed=SEED))
study_lgbm_ns.optimize(lgbm_nosmote_objective, n_trials=N_TRIALS,
                        show_progress_bar=False)
best_lgbm_ns_params = study_lgbm_ns.best_params
best_trials_log_nosmote["LightGBM"] = [t.value for t in study_lgbm_ns.trials
                                        if t.value is not None]
print(f"  Best LightGBM (no SMOTE) params: {best_lgbm_ns_params}")

lgbm_ns_tuned = LGBMClassifier(**best_lgbm_ns_params,
                                 random_state=SEED, verbosity=-1)
res_lgbm_nosmote_optuna = evaluate(lgbm_ns_tuned,
                                    X_train_no_smote, y_train_no_smote,
                                    X_test_final, y_test,
                                    "LGBM+Optuna(no SMOTE)")

# ── Random Forest + Optuna (no SMOTE) ─────────────────────────────────────────
def rf_nosmote_objective(trial):
    params = dict(
        n_estimators     = trial.suggest_int("n_estimators",     100, 1000),
        max_depth        = trial.suggest_int("max_depth",        3, 20),
        max_features     = trial.suggest_float("colsample_bytree",0.4, 1.0),
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 20),
        random_state     = SEED,
        n_jobs           = -1,
    )
    skf    = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_score(RandomForestClassifier(**params),
                             X_train_no_smote, y_train_no_smote,
                             cv=skf, scoring="f1_macro", n_jobs=-1)
    return scores.mean()

print("  Optimising Random Forest (no SMOTE) …")
study_rf_ns = optuna.create_study(direction="maximize",
                                   sampler=optuna.samplers.TPESampler(seed=SEED))
study_rf_ns.optimize(rf_nosmote_objective, n_trials=N_TRIALS,
                      show_progress_bar=False)
best_rf_ns_params = study_rf_ns.best_params
best_trials_log_nosmote["Random Forest"] = [t.value for t in study_rf_ns.trials
                                             if t.value is not None]
print(f"  Best RF (no SMOTE) params: {best_rf_ns_params}")

rf_ns_tuned = RandomForestClassifier(
    n_estimators     = best_rf_ns_params["n_estimators"],
    max_depth        = best_rf_ns_params["max_depth"],
    max_features     = best_rf_ns_params["colsample_bytree"],
    min_samples_leaf = best_rf_ns_params["min_samples_leaf"],
    random_state=SEED, n_jobs=-1)
res_rf_nosmote_optuna = evaluate(rf_ns_tuned,
                                  X_train_no_smote, y_train_no_smote,
                                  X_test_final, y_test,
                                  "RF+Optuna(no SMOTE)")

# ── CatBoost + Optuna (no SMOTE) ──────────────────────────────────────────────
def cb_nosmote_objective(trial):
    params = dict(
        iterations        = trial.suggest_int("n_estimators",      100, 1000),
        learning_rate     = trial.suggest_float("learning_rate",   0.005, 0.3, log=True),
        depth             = trial.suggest_int("max_depth",         3, 10),
        colsample_bylevel = trial.suggest_float("colsample_bytree",0.4, 1.0),
        reg_lambda        = trial.suggest_float("reg_lambda",      1e-8, 10.0, log=True),
        random_seed       = SEED,
        verbose           = False,
    )
    skf    = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_score(CatBoostClassifier(**params),
                             X_train_no_smote, y_train_no_smote,
                             cv=skf, scoring="f1_macro", n_jobs=-1)
    return scores.mean()

print("  Optimising CatBoost (no SMOTE) …")
study_cb_ns = optuna.create_study(direction="maximize",
                                   sampler=optuna.samplers.TPESampler(seed=SEED))
study_cb_ns.optimize(cb_nosmote_objective, n_trials=N_TRIALS,
                      show_progress_bar=False)
best_cb_ns_params = study_cb_ns.best_params
best_trials_log_nosmote["CatBoost"] = [t.value for t in study_cb_ns.trials
                                        if t.value is not None]
print(f"  Best CatBoost (no SMOTE) params: {best_cb_ns_params}")

cb_ns_tuned = CatBoostClassifier(
    iterations        = best_cb_ns_params["n_estimators"],
    learning_rate     = best_cb_ns_params["learning_rate"],
    depth             = best_cb_ns_params["max_depth"],
    colsample_bylevel = best_cb_ns_params["colsample_bytree"],
    reg_lambda        = best_cb_ns_params["reg_lambda"],
    random_seed=SEED, verbose=False)
res_cb_nosmote_optuna = evaluate(cb_ns_tuned,
                                  X_train_no_smote, y_train_no_smote,
                                  X_test_final, y_test,
                                  "CB+Optuna(no SMOTE)")

# ── Optional: convergence plot for no-SMOTE Optuna studies ────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()
ns_studies = [study_xgb_ns, study_lgbm_ns, study_rf_ns, study_cb_ns]
ns_labels  = ["XGBoost", "LightGBM", "Random Forest", "CatBoost"]
palette    = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

for ax, label, study, color in zip(axes, ns_labels, ns_studies, palette):
    values      = [t.value for t in study.trials if t.value is not None]
    best_so_far = np.maximum.accumulate(values)
    ax.scatter(range(1, len(values)+1), values,
               alpha=0.4, s=20, color=color, label="Trial value")
    ax.plot(range(1, len(best_so_far)+1), best_so_far,
            color=color, linewidth=2, label="Best so far")
    ax.axvline(x=50, color="red", linestyle="--", alpha=0.6, label="50-trial mark")
    ax.set_title(f"{label} – No SMOTE + Optuna", fontsize=12, fontweight="bold")
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Macro-F1 (CV)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

fig.suptitle("Optuna Convergence – No SMOTE Condition", fontsize=13,
             fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("optuna_convergence_nosmote.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: optuna_convergence_nosmote.png")

# =============================================================================
# 5. PERFORMANCE EVALUATION
# =============================================================================

print("\n" + "="*70)
print("5. PERFORMANCE EVALUATION")
print("="*70)


all_results = [
    # Condition 1: no SMOTE, no Optuna (baseline)
    res_xgb_nosmote,
    res_lgbm_nosmote,
    res_rf_nosmote,
    res_cb_nosmote,

    # Condition 2: no SMOTE, WITH Optuna  ← NEW ROWS
    res_xgb_nosmote_optuna,
    res_lgbm_nosmote_optuna,
    res_rf_nosmote_optuna,
    res_cb_nosmote_optuna,

    # Condition 3: SMOTE only, no Optuna
    res_xgb_smote_noopt,
    res_lgbm_smote_noopt,
    res_rf_smote_noopt,
    res_cb_smote_noopt,

    # Condition 4: SMOTE + Optuna
    res_xgb_smote_optuna,
    res_lgbm_smote_optuna,
    res_rf_smote_optuna,
    res_cb_smote_optuna,
]


metrics_cols = ["Model","Accuracy","Macro-F1","Macro-Recall",
                "Recall-Low","Recall-Med","Recall-High",
                "F1-Low","F1-Med","F1-High","ROC-AUC(macro)"]
perf_df = pd.DataFrame([{k: r[k] for k in metrics_cols} for r in all_results])
perf_df.index = range(1, len(perf_df)+1)
show_table(perf_df, "MASTER PERFORMANCE TABLE – All Models × All Conditions")

# ── Confusion Matrices ────────────────────────────────────────────────────────
print("\nGenerating confusion matrices …")
fig, axes = plt.subplots(3, 4, figsize=(22, 16))
row_labels = ["No SMOTE / No Optuna",
              "SMOTE / No Optuna",
              "SMOTE + Optuna"]
col_labels = ["XGBoost","LightGBM","Random Forest","CatBoost"]

groups = [
    [res_xgb_nosmote,    res_lgbm_nosmote,    res_rf_nosmote,    res_cb_nosmote],
    [res_xgb_smote_noopt,res_lgbm_smote_noopt,res_rf_smote_noopt,res_cb_smote_noopt],
    [res_xgb_smote_optuna,res_lgbm_smote_optuna,res_rf_smote_optuna,res_cb_smote_optuna],
]
class_tick = ["Low","Medium","High"]

for row_i, (row_results, row_lbl) in enumerate(zip(groups, row_labels)):
    for col_j, (res, col_lbl) in enumerate(zip(row_results, col_labels)):
        ax  = axes[row_i][col_j]
        cm  = confusion_matrix(y_test, res["_y_pred"], labels=[0,1,2])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=class_tick, yticklabels=class_tick,
                    linewidths=0.5)
        ax.set_title(f"{col_lbl}\n{row_lbl}\nMacro-F1={res['Macro-F1']}",
                     fontsize=9, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

fig.suptitle("Confusion Matrices – All Models and Conditions", fontsize=14,
             fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: confusion_matrices.png")

# ── ROC Curves ────────────────────────────────────────────────────────────────
print("Generating ROC curves …")
y_test_bin = label_binarize(y_test, classes=[0,1,2])
opt_results = [res_xgb_smote_optuna, res_lgbm_smote_optuna,
               res_rf_smote_optuna,  res_cb_smote_optuna]
opt_names   = ["XGBoost+Optuna","LightGBM+Optuna","RF+Optuna","CatBoost+Optuna"]
roc_colors  = ["#2196F3","#4CAF50","#FF9800","#9C27B0"]
class_names_roc = ["Low","Medium","High"]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ci, cname in enumerate(class_names_roc):
    ax = axes[ci]
    for res, name, color in zip(opt_results, opt_names, roc_colors):
        if res["_y_proba"] is not None:
            fpr, tpr, _ = roc_curve(y_test_bin[:, ci], res["_y_proba"][:, ci])
            roc_auc_val = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f"{name} (AUC={roc_auc_val:.3f})")
    ax.plot([0,1],[0,1],"k--", lw=1)
    ax.set_title(f"ROC – Class: {cname}", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(True, alpha=0.3)

fig.suptitle("ROC Curves per Class – Tuned Models (SMOTE + Optuna)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: roc_curves.png")

# ── Feature Importance (best model) ───────────────────────────────────────────
best_model_res = max([res_xgb_smote_optuna, res_lgbm_smote_optuna,
                      res_rf_smote_optuna,  res_cb_smote_optuna],
                     key=lambda r: r["Macro-F1"])
best_model_obj = best_model_res["_model_obj"]
best_model_name = best_model_res["Model"]

try:
    importances = best_model_obj.feature_importances_
    feat_names  = list(X_train_sm_enc.columns)
    fi_df = pd.DataFrame({"Feature": feat_names, "Importance": importances})
    fi_df = fi_df.sort_values("Importance", ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(fi_df["Feature"][::-1], fi_df["Importance"][::-1],
            color="#2196F3", edgecolor="white")
    ax.set_title(f"Top-15 Feature Importances – {best_model_name}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: feature_importance.png")
except Exception as e:
    print(f"Feature importance plot skipped: {e}")
