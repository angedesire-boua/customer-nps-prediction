"""Baseline disciplinée : régression logistique multinomiale (poids de classe)
dans un Pipeline scikit-learn de bout en bout (zéro leakage procédural).

Protocole : entraînement sur les 15% "répondants", évaluation sur les 85%
"silencieux" (dont on connaît la vraie cible ici, luxe du dataset fictif).
On compare split aléatoire vs split biaisé pour mesurer le coût du biais
de non-réponse.

Usage : python -m src.train_baseline
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             cohen_kappa_score, f1_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import LEAKAGE_BLACKLIST, TARGET, CLASS_ORDER, SEED

ID_COLS = ["Customer ID"]
TARGET_COLS = [TARGET, "nps_baseline", "nps_lenient_3", "nps_generous_4",
               "Satisfaction Score"]
GEO_RAW = ["Zip Code", "Latitude", "Longitude", "City"]  # traités plus tard (features géo dérivées + question fairness)


def get_xy(df: pd.DataFrame):
    X = df.drop(columns=[c for c in ID_COLS + TARGET_COLS + GEO_RAW
                         + LEAKAGE_BLACKLIST if c in df.columns])
    y = df[TARGET]
    return X, y


def make_pipeline(X: pd.DataFrame) -> Pipeline:
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced",
                             random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def evaluate(y_true, y_pred) -> dict:
    y_ord = pd.Categorical(y_true, categories=CLASS_ORDER, ordered=True).codes
    p_ord = pd.Categorical(y_pred, categories=CLASS_ORDER, ordered=True).codes
    return {
        "macro_F1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "balanced_acc": round(balanced_accuracy_score(y_true, y_pred), 4),
        "QWK": round(cohen_kappa_score(y_ord, p_ord, weights="quadratic"), 4),
        "recall_Detractor": round(
            recall_score(y_true, y_pred, labels=["Detractor"],
                         average=None)[0], 4),
    }


def run():
    df = pd.read_parquet("data/processed/telco_nps.parquet")
    splits = pd.read_parquet("data/processed/splits.parquet")
    df = df.merge(splits, on="Customer ID", validate="1:1")

    results = {}
    for split in ["split_random", "split_biased"]:
        train = df[df[split] == "respondent"]
        test = df[df[split] == "silent"]
        X_tr, y_tr = get_xy(train)
        X_te, y_te = get_xy(test)
        pipe = make_pipeline(X_tr).fit(X_tr, y_tr)
        results[split] = evaluate(y_te, pipe.predict(X_te))
        if split == "split_biased":
            print(f"\n=== Rapport détaillé ({split}, éval. sur silencieux) ===")
            print(classification_report(y_te, pipe.predict(X_te)))

    res = pd.DataFrame(results).T
    res.to_csv("reports/baseline_results.csv")
    print("\n=== Baseline (régression logistique, éval. base silencieuse) ===")
    print(res)
    return res


if __name__ == "__main__":
    run()
