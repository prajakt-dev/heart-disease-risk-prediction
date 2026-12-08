# %% [markdown]
# # Heart Disease Risk Prediction (CDC BRFSS 2020 survey)
# End-to-end project: cleaning -> EDA -> modelling -> threshold tuning -> explainability -> saved model.
# Run top to bottom, or cell by cell in VS Code (the `# %%` markers create notebook-style cells).

# %%
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")           # remove this line if you want plots to pop up in VS Code
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, confusion_matrix, fbeta_score,
                             precision_score, recall_score, brier_score_loss)
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

sys.path.append(str(Path(__file__).resolve().parent))
from pipeline import *

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
SEED = 42

# %% [markdown]
# ## 1. Load & clean
# The "cleaned" CSV still has duplicate rows. In a survey dataset these are mostly different people with
# identical answers, but they can leak across train/test and inflate scores, so I drop them.

# %%
raw = pd.read_csv(ROOT / "data/raw/heart_2020_cleaned.csv")
df = load_clean(ROOT / "data/raw/heart_2020_cleaned.csv")
print(f"raw rows: {len(raw):,} | after dropping duplicates: {len(df):,}")
print(f"missing values: {int(df.isna().sum().sum())}")
print(f"heart disease prevalence: {df[TARGET].mean():.2%}")

# %% [markdown]
# ## 2. Exploratory data analysis

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
df[TARGET].map({0: "No", 1: "Yes"}).value_counts().plot.bar(ax=ax[0], color=["#4C72B0", "#C44E52"], rot=0)
ax[0].set_title("Class balance (heavily imbalanced)")
for i, v in enumerate(df[TARGET].map({0: "No", 1: "Yes"}).value_counts().values):
    ax[0].text(i, v, f"{v:,}", ha="center", va="bottom")
rate_age = df.groupby("AgeCategory")[TARGET].mean().reindex(AGE_ORDER) * 100
rate_age.plot.bar(ax=ax[1], color="#C44E52"); ax[1].set_title("Heart disease rate by age group (%)")
ax[1].set_xlabel(""); plt.tight_layout(); plt.savefig(FIG / "01_target_and_age.png", dpi=140); plt.close()

# %%
cats = BINARY_COLS + ["Sex", "Diabetic", "GenHealth", "Race"]
fig, axes = plt.subplots(3, 4, figsize=(18, 11))
for ax, c in zip(axes.ravel(), cats):
    r = (df.groupby(c)[TARGET].mean() * 100).sort_values()
    sns.barplot(x=r.values, y=r.index, ax=ax, color="#4C72B0"); ax.set_title(f"{c}  (% with heart disease)")
    ax.set_ylabel(""); ax.set_xlabel("")
plt.tight_layout(); plt.savefig(FIG / "02_rate_by_category.png", dpi=140); plt.close()

# %%
fig, axes = plt.subplots(1, 4, figsize=(18, 4))
for ax, c in zip(axes, NUMERIC_COLS):
    sns.boxplot(data=df, x=TARGET, y=c, ax=ax, hue=TARGET, palette=["#4C72B0", "#C44E52"],
                showfliers=False, legend=False)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No", "Yes"]); ax.set_title(c)
plt.tight_layout(); plt.savefig(FIG / "03_numeric_vs_target.png", dpi=140); plt.close()

corr_df = df[NUMERIC_COLS + [TARGET]].copy()
for c in BINARY_COLS: corr_df[c] = (df[c] == "Yes").astype(int)
corr_df["AgeCategory"] = df["AgeCategory"].map({a: i for i, a in enumerate(AGE_ORDER)})
corr_df["GenHealth"] = df["GenHealth"].map({a: i for i, a in enumerate(HEALTH_ORDER)})
corr_df["Male"] = (df["Sex"] == "Male").astype(int)
plt.figure(figsize=(11, 9))
sns.heatmap(corr_df.corr(), cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7})
plt.title("Correlation matrix"); plt.tight_layout(); plt.savefig(FIG / "04_correlation.png", dpi=140); plt.close()
top_corr = corr_df.corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).head(6)
print(top_corr.round(3))

# %% [markdown]
# ## 3. Train / validation / test split (stratified)
# - **train (70%)** fit models
# - **validation (15%)** choose the decision threshold
# - **test (15%)** touched once, for final honest numbers

# %%
X, y = df[FEATURES], df[TARGET]
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
print(len(X_tr), len(X_val), len(X_te))

# %% [markdown]
# ## 4. Model comparison
# Accuracy is useless here (always predicting "No" gives ~91%). I use **ROC-AUC** and **PR-AUC**
# (the baseline PR-AUC equals the prevalence), then tune the threshold for recall.

# %%
def best_threshold(y_true, p, beta=2.0):
    grid = np.linspace(0.02, 0.60, 117)
    scores = [fbeta_score(y_true, p >= t, beta=beta) for t in grid]
    return float(grid[int(np.argmax(scores))])

results, fitted, val_prob, test_prob = {}, {}, {}, {}
for name, m in get_models().items():
    pipe = build(m).fit(X_tr, y_tr)
    pv, pt = pipe.predict_proba(X_val)[:, 1], pipe.predict_proba(X_te)[:, 1]
    thr = best_threshold(y_val, pv)
    pred = pt >= thr
    results[name] = dict(
        roc_auc=roc_auc_score(y_te, pt), pr_auc=average_precision_score(y_te, pt),
        threshold=thr, recall=recall_score(y_te, pred), precision=precision_score(y_te, pred),
        f2=fbeta_score(y_te, pred, beta=2), brier=brier_score_loss(y_te, pt))
    fitted[name], val_prob[name], test_prob[name] = pipe, pv, pt
    print(name, {k: round(v, 4) for k, v in results[name].items()})

res_df = pd.DataFrame(results).T.round(4)
res_df.to_csv(ROOT / "reports" / "model_comparison.csv")
res_df

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for n, p in test_prob.items():
    fpr, tpr, _ = roc_curve(y_te, p); ax[0].plot(fpr, tpr, label=f"{n} (AUC {results[n]['roc_auc']:.3f})")
    pr, rc, _ = precision_recall_curve(y_te, p); ax[1].plot(rc, pr, label=f"{n} (AP {results[n]['pr_auc']:.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_title("ROC curve")
ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate")
ax[1].axhline(y_te.mean(), color="k", ls="--", lw=.8, label="Baseline (prevalence)")
ax[1].set_title("Precision-Recall curve"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
ax[0].legend(); ax[1].legend(); plt.tight_layout(); plt.savefig(FIG / "05_roc_pr_curves.png", dpi=140); plt.close()

# %% [markdown]
# ## 5. Pick the best model and evaluate on the test set

# %%
# The three models are statistically tied (differences ~0.001-0.003), so I select on ROC-AUC and
# prefer the compact boosted model: tiny file, fast inference, easy to deploy (the Random Forest is ~70 MB).
best_name = max(results, key=lambda n: results[n]["roc_auc"])
best, thr = fitted[best_name], results[best_name]["threshold"]
p_te = test_prob[best_name]; pred = (p_te >= thr).astype(int)
cm = confusion_matrix(y_te, pred)
print("best model:", best_name, "| threshold:", round(thr, 3)); print(cm)

plt.figure(figsize=(5, 4.2))
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", xticklabels=["No HD", "HD"], yticklabels=["No HD", "HD"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"{best_name}\nthreshold = {thr:.2f}")
plt.tight_layout(); plt.savefig(FIG / "06_confusion_matrix.png", dpi=140); plt.close()

# Calibration: do predicted probabilities match reality?
frac, mean_pred = calibration_curve(y_te, p_te, n_bins=10, strategy="quantile")
plt.figure(figsize=(5, 5)); plt.plot(mean_pred, frac, "o-", label=best_name)
plt.plot([0, .5], [0, .5], "k--", lw=.8, label="Perfect")
plt.xlabel("Mean predicted probability"); plt.ylabel("Observed fraction"); plt.title("Calibration"); plt.legend()
plt.tight_layout(); plt.savefig(FIG / "07_calibration.png", dpi=140); plt.close()

# Gains: if we screen the highest-risk 10/20/30/50% of people, how many cases do we catch?
order = np.argsort(-p_te); y_sorted = np.asarray(y_te)[order]
gains = {f"top_{k}pct": float(y_sorted[: int(len(y_sorted) * k / 100)].sum() / y_sorted.sum()) for k in (10, 20, 30, 50)}
print({k: f"{v:.1%}" for k, v in gains.items()})

# %% [markdown]
# ## 6. Explainability: what drives the predictions?

# %%
rng = np.random.RandomState(SEED); idx = rng.choice(len(X_te), 25000, replace=False)
pi = permutation_importance(best, X_te.iloc[idx], y_te.iloc[idx], scoring="roc_auc",
                            n_repeats=5, random_state=SEED, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
plt.figure(figsize=(8, 6)); imp.plot.barh(color="#4C72B0"); plt.xlabel("Drop in ROC-AUC when feature is shuffled")
plt.title(f"Permutation importance ({best_name})"); plt.tight_layout()
plt.savefig(FIG / "08_permutation_importance.png", dpi=140); plt.close()
print(imp.sort_values(ascending=False).head(8).round(4))

# Odds ratios from the (interpretable) logistic regression
lr = fitted["Logistic Regression"]
names = lr.named_steps["prep"].get_feature_names_out()
odds = pd.Series(np.exp(lr.named_steps["model"].coef_[0]), index=[n.split("__")[1] for n in names]).sort_values()
plt.figure(figsize=(8, 8)); odds.plot.barh(color=np.where(odds > 1, "#C44E52", "#4C72B0")); plt.axvline(1, color="k", lw=.8)
plt.xlabel("Odds ratio (per 1 SD for numeric, per level for categorical)"); plt.title("Logistic regression odds ratios")
plt.tight_layout(); plt.savefig(FIG / "09_odds_ratios.png", dpi=140); plt.close()

# %% [markdown]
# ## 7. Save the final model (refit on train+val) and the metrics

# %%
final = build(get_models()[best_name]).fit(pd.concat([X_tr, X_val]), pd.concat([y_tr, y_val]))
joblib.dump({"model": final, "threshold": thr, "features": FEATURES, "model_name": best_name},
            ROOT / "models" / "heart_risk_model.joblib")
summary = dict(rows_after_dedupe=len(df), prevalence=float(y.mean()), best_model=best_name, threshold=thr,
               test_metrics=results[best_name], all_models=results, gains=gains,
               confusion_matrix=cm.tolist(),
               top_permutation_features=imp.sort_values(ascending=False).head(8).round(4).to_dict())
(ROOT / "reports" / "metrics.json").write_text(json.dumps(summary, indent=2))
print("saved model + metrics")
