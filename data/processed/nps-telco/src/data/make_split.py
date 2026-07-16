"""Simule le biais de non-réponse à l'enquête NPS.

Problème business : le modèle est entraîné sur les ~15% de répondants et
appliqué aux 85% silencieux. Les répondants ne sont PAS un échantillon
aléatoire. Hypothèses de biais (littérature enquêtes CX) :
  - l'engagement augmente la propension à répondre (tenure, paperless,
    contrat long, autopay),
  - les opinions extrêmes sur-répondent (très mécontents + fans).

On produit DEUX splits pour quantifier l'effet :
  1. `random`  : 15% stratifié classique (référence optimiste)
  2. `biased`  : 15% tiré selon un score de propension à répondre

Usage : python -m src.data.make_split
Sortie : data/processed/splits.parquet (Customer ID, split_random, split_biased)
"""
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import SEED, RESPONSE_RATE, TARGET


def response_propensity(df: pd.DataFrame) -> np.ndarray:
    """Score de propension à répondre, borné, puis normalisé en probabilité."""
    z = np.zeros(len(df))
    z += 0.8 * (df["Tenure Months"] / df["Tenure Months"].max())      # ancienneté
    z += 0.4 * (df["Paperless Billing"] == "Yes")                      # engagement digital
    z += 0.4 * df["Contract"].map({"Month-to-Month": 0.0,
                                   "One Year": 0.5, "Two Year": 1.0})  # engagement contractuel
    assert not np.isnan(z).any(), "Valeurs de Contract/Paperless inattendues"
    z += 0.5 * df["Satisfaction Score"].isin([1, 5])                   # opinions extrêmes
    # -> probabilité calibrée pour un taux de réponse global de 15%
    p = np.exp(z) / np.exp(z).sum()
    return p


def build(save: bool = True) -> pd.DataFrame:
    df = pd.read_parquet("data/processed/telco_nps.parquet")
    rng = np.random.default_rng(SEED)
    n_resp = int(RESPONSE_RATE * len(df))

    # Split 1 : aléatoire stratifié sur la cible
    idx_random = (
        df.groupby(TARGET, group_keys=False)
          .apply(lambda g: g.sample(frac=RESPONSE_RATE, random_state=SEED),
                 include_groups=False)
          .index
    )

    # Split 2 : biaisé par propension à répondre
    p = response_propensity(df)
    idx_biased = rng.choice(df.index, size=n_resp, replace=False, p=p)

    out = pd.DataFrame({
        "Customer ID": df["Customer ID"],
        "split_random": np.where(df.index.isin(idx_random), "respondent", "silent"),
        "split_biased": np.where(df.index.isin(idx_biased), "respondent", "silent"),
    })

    if save:
        out.to_parquet("data/processed/splits.parquet", index=False)
        # Diagnostic : le biais déforme-t-il la distribution de la cible ?
        for s in ["split_random", "split_biased"]:
            m = out[s] == "respondent"
            print(f"\n{s} — répondants n={m.sum()}")
            print("  cible :", df.loc[m, TARGET].value_counts(normalize=True)
                  .round(3).to_dict())
            print("  tenure moyen répondants vs silencieux :",
                  round(df.loc[m, 'Tenure Months'].mean(), 1), "vs",
                  round(df.loc[~m, 'Tenure Months'].mean(), 1))
    return out


if __name__ == "__main__":
    build()
