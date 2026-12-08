"""Shared preprocessing + model definitions (sklearn only, so the saved model
can be loaded anywhere without custom code)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

TARGET = "HeartDisease"

AGE_ORDER = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
             "55-59", "60-64", "65-69", "70-74", "75-79", "80 or older"]
HEALTH_ORDER = ["Poor", "Fair", "Good", "Very good", "Excellent"]

BINARY_COLS = ["Smoking", "AlcoholDrinking", "Stroke", "DiffWalking",
               "PhysicalActivity", "Asthma", "KidneyDisease", "SkinCancer"]
NUMERIC_COLS = ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"]
NOMINAL_COLS = ["Sex", "Race", "Diabetic"]
FEATURES = NUMERIC_COLS + BINARY_COLS + ["AgeCategory", "GenHealth"] + NOMINAL_COLS


def load_clean(path):
    df = pd.read_csv(path)
    df = df.drop_duplicates().reset_index(drop=True)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df


def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("bin", OrdinalEncoder(categories=[["No", "Yes"]] * len(BINARY_COLS)), BINARY_COLS),
        ("age", OrdinalEncoder(categories=[AGE_ORDER]), ["AgeCategory"]),
        ("health", OrdinalEncoder(categories=[HEALTH_ORDER]), ["GenHealth"]),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL_COLS),
    ])


def get_models():
    # No class_weight on purpose: keeps predicted probabilities calibrated.
    # The class imbalance is handled by tuning the decision threshold instead.
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=25, max_features="sqrt",
            n_jobs=-1, random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            learning_rate=0.06, max_iter=400, max_leaf_nodes=24,
            l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=20, random_state=42),
    }


def build(model):
    return Pipeline([("prep", make_preprocessor()), ("model", model)])
