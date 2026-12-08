# Heart Disease Risk Prediction

**Can a few simple answers about your age, health and lifestyle tell us who is more likely to have heart disease?**

This is an end-to-end machine learning project built on a real CDC health survey with over 300,000 responses. It goes from messy data to a trained model and a small web app where you can try it yourself.

> This is a learning project built on self-reported survey data. It is **not** a medical tool and it does not diagnose anything.

---

## What this project does

I took the CDC's 2020 health survey (BRFSS) and asked one question: given someone's answers, can we estimate whether they have been told they have heart disease?

Along the way I:

- cleaned the data (and found 18,078 duplicate rows hiding in the "cleaned" file)
- explored what actually separates people with and without heart disease
- trained and compared three models
- dealt with a very unbalanced target (only about 9% of people have heart disease)
- checked *why* the model makes its predictions, not just how accurate it is
- wrapped the final model in a simple Streamlit app

## The tricky part: imbalanced data

Only 9 out of every 100 people in the data have heart disease. A model that just says "no heart disease" for everybody would be 91% accurate and completely useless.

So I ignored accuracy and looked at ROC-AUC, precision-recall and recall instead. I also tuned the decision threshold on a separate validation set, aiming to catch as many real cases as possible, the way a screening test would.

## Results

Tested on 45,258 people the model had never seen:

| Model | ROC-AUC | Recall | Precision |
|---|---|---|---|
| Logistic Regression | 0.831 | 0.79 | 0.22 |
| Random Forest | 0.834 | 0.76 | 0.23 |
| **Gradient Boosting (final)** | **0.835** | **0.79** | **0.22** |

In plain words:

- The final model catches about **79% of people who have heart disease**.
- The price is false alarms. Only about 1 in 5 people it flags actually has heart disease (still about 2.4 times better than picking people at random).
- If you screened only the **top 20% highest-risk people**, you would find about **62% of all cases**.
- All three models score almost the same, which tells me the limit is the information in the survey, not the algorithm. I picked Gradient Boosting because its saved file is tiny (0.4 MB, versus about 70 MB for the Random Forest).

![ROC and precision-recall curves](reports/figures/05_roc_pr_curves.png)

## What I found in the data

- **Age matters most.** Heart disease goes from under 1% of people aged 18-24 to over 23% of people aged 80 and above.
- **How people rate their own health is a strong signal.** 34% of people who say their health is "Poor" have heart disease, compared with 2.5% of those who say "Excellent".
- Past **stroke**, **kidney disease**, **diabetes** and **difficulty walking** are all strongly linked to heart disease.
- Men report heart disease more often than women (11.3% vs 7.0%).
- BMI and hours of sleep barely differ between the two groups.

![Heart disease rate by age and class balance](reports/figures/01_target_and_age.png)

![What the model relies on most](reports/figures/08_permutation_importance.png)

## Things to keep in mind

I want to be upfront about what this model can and can't say:

- The data is **self-reported** and taken at a single point in time. The model finds patterns in people who already report heart disease. It does not predict who will get it in the future, and it does not prove causes.
- Some features, like "difficulty walking" or "days of poor physical health", may partly be *results* of heart disease rather than causes.
- With 22% precision, many flagged people would be false alarms. Real use would need medical validation.
- The data includes sex and race. Anything real would need a proper fairness check first.

## Run it yourself

1. Clone this repo and download the dataset from [Kaggle](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease).
2. Put the CSV at `data/raw/heart_2020_cleaned.csv`.
3. Open a terminal in the project folder and run:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac / Linux

pip install -r requirements.txt
python src/train.py             # takes about 2 minutes
streamlit run app.py            # opens the demo app
```

`src/train.py` is split into `# %%` cells, so in VS Code you can also run it step by step like a notebook.

## Project structure

```
src/pipeline.py     data cleaning, encoding and model definitions
src/train.py        EDA, training, evaluation and explainability
app.py              Streamlit demo app
models/             saved model and tuned threshold
reports/            metrics and all the charts
data/raw/           put the dataset here (not included in the repo)
```

## Tools used

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Streamlit

## What I would add next

- XGBoost or LightGBM with Optuna for hyperparameter tuning
- SHAP explanations for individual predictions
- A fairness check across sex, race and age groups
- Deploying the app online

## About me

I'm Prajakt Wele, a B.Tech student in Artificial Intelligence and Data Science.
GitHub: [prajakt-dev](https://github.com/prajakt-dev) | LinkedIn: [prajakt-wele](https://www.linkedin.com/in/prajakt-wele)

Feedback and suggestions are welcome.