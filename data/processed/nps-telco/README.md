# Prédiction NPS Client — Take-Home Challenge Artefact

Système ML prédisant la catégorie NPS (Détracteur / Passif / Promoteur) des
clients d'un opérateur télécom, pour prioriser la rétention proactive.

## Données

Dataset **IBM Telco Customer Churn v11.1.3** — les 5 tables officielles
(demographics, location, population, services, status), jointes sur
`Customer ID`. Source : échantillons IBM Cognos Analytics
([documentation IBM, blog S. Macko 2019](https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113)),
miroir Kaggle `ylchang/telco-customer-churn-1113`.

⚠️ Le lien Kaggle `blastchar/telco-customer-churn` cité dans l'énoncé pointe
vers l'ancienne version (21 colonnes, sans `Satisfaction Score`) et ne permet
pas de construire la cible. De même, le fichier consolidé
`Telco_customer_churn.xlsx` (33 colonnes) ne contient pas le Satisfaction
Score : il faut la table `status` de la v11.1.3.

Placer les 5 fichiers dans `data/raw/` (voir `src/config.py`).

## Pipeline

```bash
pip install -r requirements.txt
python -m src.data.make_dataset   # jointure + nettoyage + cible NPS
python -m src.data.make_split     # splits 15/85 (aléatoire vs biaisé)
python -m src.train_baseline      # baseline régression logistique
```

## Décisions clés (résumé — détail dans le write-up)

- **Cible** : mapping pur `Satisfaction Score -> NPS` (5→Promoteur,
  4→Passif, ≤3→Détracteur). Variantes en analyse de sensibilité
  (`data/processed/target_sensitivity.csv`). Aucun signal churn dans la
  cible pour éviter la circularité.
- **Leakage** : l'audit montre une relation quasi déterministe
  satisfaction↔churn (sat 1-2 ⇒ 100% churn, sat 4-5 ⇒ 0%). Toutes les
  colonnes churn (+ `CLTV`, `Customer Status`) sont sur liste noire
  (`src/config.py::LEAKAGE_BLACKLIST`).
- **Split** : simulation du biais de non-réponse — 15% "répondants" tirés
  selon une propension à répondre (tenure, engagement, opinions extrêmes),
  évaluation sur les 85% "silencieux". Comparé au split aléatoire pour
  quantifier le coût du biais.
- **Métriques** : QWK (nature ordinale) + rappel Détracteur (coût business)
  en principal ; macro-F1, balanced accuracy en support. L'accuracy seule
  est rejetée (classe majoritaire à 58%).

## État d'avancement

- [x] Audit des données, jointure des 5 tables, nettoyage documenté
- [x] Construction de la cible + sensibilité du mapping
- [x] Splits répondants/silencieux (aléatoire et biaisé)
- [x] Baseline régression logistique (pipeline sans leakage)
- [ ] Feature engineering + gradient boosting + ajustement de seuil
- [ ] TabPFN (bonus), verbatims synthétiques (bonus)
- [ ] SHAP, audit fairness, app Streamlit, write-up
