# Heart Disease Risk Prediction (CDC BRFSS 2020)

End-to-end machine learning project: data cleaning → EDA → model comparison → threshold tuning for an imbalanced target → explainability → saved model → Streamlit demo app.

> **Disclaimer:** educational project built on self-reported survey data. It is not a medical device and not a diagnosis tool.

## 1. Problem statement
Given a person's lifestyle, demographics and self-reported health conditions, estimate the probability that they have been diagnosed with coronary heart disease or a heart attack, and flag high-risk people for screening.

## 2. Data
- Source: [Personal Key Indicators of Heart Disease (Kaggle)](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease), derived from the CDC Behavioral Risk Factor Surveillance System 2020.
- 319,795 rows, 17 features + target `HeartDisease`. No missing values.
- **18,078 duplicate rows** removed → 301,717 rows used.
- Target is **imbalanced**: 9.0% positive. Always predicting "No" gives 91% accuracy, so accuracy is not used.

## 3. Method
| Step | What I did | Why |
|---|---|---|
| Split | Stratified 70 / 15 / 15 (train / validation / test) | Threshold is chosen on validation, test is touched once |
| Encoding | Ordinal for `AgeCategory` and `GenHealth`, binary for Yes/No, one-hot for `Race`, `Diabetic`, `Sex`, scaling for numerics | Preserves natural order of age and health |
| Models | Logistic Regression, Random Forest, Histogram Gradient Boosting | Linear baseline vs tree ensembles |
| Imbalance | **Threshold tuning** (maximise F2 on validation) instead of class weights | Keeps predicted probabilities calibrated; F2 weights recall higher, which suits screening |
| Metrics | ROC-AUC, PR-AUC, recall, precision, Brier score, calibration, gains | Appropriate for a 9% positive class |
| Explainability | Permutation importance + logistic-regression odds ratios | Model-agnostic and interpretable |

## 4. Results (held-out test set, 45,258 rows)
| Model | ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|---|
| Logistic Regression | 0.831 | 0.348 | 0.79 | 0.22 |
| Random Forest | 0.834 | 0.349 | 0.76 | 0.23 |
| **Hist Gradient Boosting (final)** | **0.835** | 0.347 | **0.79** | 0.22 |

- PR-AUC baseline (random guessing) is 0.09, so the model is about **3.8x better than chance**.
- At the chosen threshold (0.09) the model catches **79% of heart-disease cases**, with 22% precision (about 2.4x the 9% base rate). That trade-off is deliberate for a screening use case.
- **Gains:** screening only the highest-risk 20% of people finds **62%** of all cases; the top 30% finds **77%**.
- The three models are statistically tied. I chose Gradient Boosting because it is tiny (0.4 MB vs ~70 MB for the Random Forest) and fast. Calibration plot shows predicted probabilities track observed rates.

## 5. Key insights
- **Age is the dominant driver.** Heart disease prevalence rises from 0.7% (18-24) to 23.2% (80+). It is the top permutation-importance feature by a wide margin.
- **Self-rated general health is the second strongest signal**: 34.1% prevalence for "Poor" vs 2.5% for "Excellent".
- Prior **stroke** (36.4% vs 7.9%), **kidney disease** (29.3% vs 8.2%), **diabetes** (22.0% vs 6.9%) and **difficulty walking** (22.6% vs 6.7%) are strongly associated.
- Men report heart disease more often than women (11.3% vs 7.0%).
- BMI and sleep time show only weak differences between groups.
- Several features (e.g. `AlcoholDrinking`, `PhysicalActivity`, `SkinCancer`) add almost no predictive value once the others are known.

## 6. Limitations (read before presenting)
- **Self-reported, cross-sectional survey data.** The model finds associations in people who already report disease; it does not predict future events and says nothing about causation.
- Some features (general health, difficulty walking, physical-health days) may partly be *consequences* of heart disease, not only risk factors.
- Low precision means many false alarms; real deployment would need clinical validation.
- `Sex` and `Race` appear in the data; any real use would require a fairness audit.
- Ceiling is ~0.83-0.84 ROC-AUC with these 17 features; all three model families land there, which suggests the limit is the data, not the algorithm.

## 7. How to run
```bash
python -m venv .venv && .venv\Scripts\activate        # Windows (use source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
# put the CSV at data/raw/heart_2020_cleaned.csv
python src/train.py          # ~2 min: figures -> reports/figures, model -> models/, metrics -> reports/metrics.json
streamlit run app.py         # interactive demo
```
`src/train.py` uses `# %%` cell markers, so in VS Code you can also run it cell by cell like a notebook.

## 8. Project structure
```
data/raw/            dataset (not committed)
src/pipeline.py      preprocessing + model definitions
src/train.py         EDA, training, evaluation, explainability, saving
app.py               Streamlit demo
models/              saved sklearn pipeline + tuned threshold
reports/             metrics.json, model_comparison.csv, figures/
```

## 9. Ideas to extend (good talking points)
- Add XGBoost / LightGBM and Optuna hyper-parameter tuning.
- SHAP explanations for individual predictions.
- Subgroup fairness analysis (by sex, race, age).
- Deploy on Streamlit Community Cloud and link it in the README.
- Cost-sensitive threshold: choose the cut-off from an assumed cost of a missed case vs a false alarm.
