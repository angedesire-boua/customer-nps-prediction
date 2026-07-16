"""Construit le dataset analytique : jointure des 5 tables IBM 11.1.3,
nettoyage, construction de la cible NPS. Déterministe et rejouable.

Usage : python -m src.data.make_dataset
Sortie : data/processed/telco_nps.parquet + data/processed/target_sensitivity.csv
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import (RAW_FILES, LEAKAGE_BLACKLIST, DROP_COLS,
                        NPS_MAPPINGS, MAIN_MAPPING, TARGET, SEED)


def load_raw() -> dict:
    return {k: pd.read_excel(v) for k, v in RAW_FILES.items()}


def build(save: bool = True) -> pd.DataFrame:
    t = load_raw()

    # --- Jointures sur Customer ID (population se joint via Zip Code) -----
    df = (
        t["demographics"]
        .merge(t["location"].drop(columns=["Count"]), on="Customer ID", validate="1:1")
        .merge(t["services"].drop(columns=["Count"]), on="Customer ID", validate="1:1")
        .merge(t["status"][["Customer ID", "Satisfaction Score"]],
               on="Customer ID", validate="1:1")
        .merge(t["population"][["Zip Code", "Population"]], on="Zip Code", how="left")
    )
    assert len(df) == 7043, f"Jointure incorrecte : {len(df)} lignes"

    # --- Cible NPS : fonction du SEUL Satisfaction Score (mapping pur) ----
    # Justification : injecter Churn/tenure dans la cible rendrait toute
    # feature corrélée au churn circulaire. Voir write-up §cible.
    for name, mapping in NPS_MAPPINGS.items():
        df[f"nps_{name}"] = df["Satisfaction Score"].map(mapping)
    df[TARGET] = df[f"nps_{MAIN_MAPPING}"]

    # --- Nettoyage -------------------------------------------------------
    # Total Charges : blancs pour tenure=0 (clients tout juste arrivés).
    # Imputation métier : 0 mois facturé => 0 facturé à date.
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce").fillna(0.0)

    # Population manquante pour zips absents de la table population
    df["Population"] = df["Population"].fillna(df["Population"].median())

    # Harmonisation Yes/No -> bool lisible, "No internet service" conservé
    # tel quel (information distincte de "No")
    df = df.rename(columns={"Tenure in Months": "Tenure Months",
                            "Monthly Charge": "Monthly Charges"})

    # --- Suppressions documentées -----------------------------------------
    drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=drop)
    # La blacklist leakage n'est PAS droppée ici : Satisfaction Score sert
    # à la sensibilité, et les colonnes churn ne sont pas dans ces tables
    # (volontairement jointes sans elles). Vérification :
    leaked = [c for c in LEAKAGE_BLACKLIST if c in df.columns
              and c != "Satisfaction Score"]
    assert not leaked, f"Colonnes leakage présentes : {leaked}"

    if save:
        out = Path("data/processed")
        out.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out / "telco_nps.parquet", index=False)

        # Table de sensibilité du mapping : distribution par variante
        sens = pd.DataFrame({
            name: df[f"nps_{name}"].value_counts(normalize=True).round(4)
            for name in NPS_MAPPINGS
        })
        sens.to_csv(out / "target_sensitivity.csv")
        print(f"OK -> {out/'telco_nps.parquet'} ({df.shape})")
        print(sens)
    return df


if __name__ == "__main__":
    build()
