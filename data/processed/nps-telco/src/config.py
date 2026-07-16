"""Configuration centrale : schéma, liste noire de leakage, mappings NPS.

Toute décision de périmètre est documentée ici pour être auditable.
"""

SEED = 42

RAW_FILES = {
    "demographics": "data/raw/demographics.xlsx",
    "location": "data/raw/location.xlsx",
    "population": "data/raw/population.xlsx",
    "services": "data/raw/services.xlsx",
    "status": "data/raw/status.xlsx",
}

# ---------------------------------------------------------------------------
# LEAKAGE — colonnes interdites comme features.
# Règle : une feature doit exister AVANT que le client réponde (ou non) à
# l'enquête, et ne doit pas dériver du churn ni de la satisfaction.
# Preuve empirique (audit) : Satisfaction 1-2 => 100% churn, 4-5 => 0% churn.
# Toute variable churn révèle donc quasi directement la cible.
# ---------------------------------------------------------------------------
LEAKAGE_BLACKLIST = [
    "Satisfaction Score",   # source de la cible
    "Churn Label",
    "Churn Value",
    "Churn Score",          # score d'un modèle IBM ayant vu la satisfaction
    "Churn Category",       # renseigné après le départ
    "Churn Reason",         # renseigné après le départ
    "Customer Status",      # Churned/Stayed/Joined = churn reformulé
    "CLTV",                 # formule IBM non documentée, corrélée au churn -> exclu par prudence
]

# Colonnes techniques sans valeur prédictive
DROP_COLS = ["Count", "Quarter", "Country", "State", "Lat Long", "ID"]

# ---------------------------------------------------------------------------
# CIBLE NPS — mapping principal (pur : fonction du seul Satisfaction Score)
# et variantes pour l'analyse de sensibilité.
# ---------------------------------------------------------------------------
NPS_MAPPINGS = {
    # Mapping principal : proposé par l'énoncé, seuils NPS standards
    "baseline": {1: "Detractor", 2: "Detractor", 3: "Detractor",
                 4: "Passive", 5: "Promoter"},
    # Variante stricte : seul 5 = Promoteur, 3 devient Passif
    # (hypothèse : sur une échelle 1-5, le 3 est un neutre, pas un mécontent)
    "lenient_3": {1: "Detractor", 2: "Detractor", 3: "Passive",
                  4: "Passive", 5: "Promoter"},
    # Variante sévère : 4 devient Détracteur ? Non-sens NPS. À la place :
    # 4 rejoint Promoteur (frontière Passif/Promoteur descendue)
    "generous_4": {1: "Detractor", 2: "Detractor", 3: "Detractor",
                   4: "Promoter", 5: "Promoter"},
}
MAIN_MAPPING = "baseline"

TARGET = "nps_category"
CLASS_ORDER = ["Detractor", "Passive", "Promoter"]  # ordinal

# ---------------------------------------------------------------------------
# SPLIT — simulation du biais de non-réponse (15% répondants / 85% silencieux)
# La probabilité de répondre à l'enquête croît avec l'engagement :
# tenure long, paperless billing, contrat long. Les scores extrêmes
# sur-répondent aussi (mécontents motivés + fans).
# ---------------------------------------------------------------------------
RESPONSE_RATE = 0.15
