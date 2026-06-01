"""
config.py — Chemins centralisés pour tout le projet BTP Madagascar
Importez ce fichier dans chaque script au lieu de répéter les chemins.
"""

import os

# ── Racine du projet ──────────────────────────────────────────
ROOT = r"D:\PFE"

# ── Projet Analyse Plan ───────────────────────────────────────
DIR_PLANS          = os.path.join(ROOT, "Projet_Analyse_Plan",  "Donnees", "plans")
FICHIER_ANALYSE    = os.path.join(DIR_PLANS, "resultat_analyse.json")
FICHIER_PRETRAITE  = os.path.join(DIR_PLANS, "plan_pretraite.png")

# ── Projet Prédiction Prix ────────────────────────────────────
DIR_MODELE         = os.path.join(ROOT, "Projet_Prediction_Prix_Materiaux", "Modele")
MODELE_H5          = os.path.join(DIR_MODELE, "modele_prix_materiaux.h5")
SCALER_X           = os.path.join(DIR_MODELE, "scaler_X.pkl")
ENC_MATERIAU       = os.path.join(DIR_MODELE, "encodeur_materiau.pkl")
ENC_REGION         = os.path.join(DIR_MODELE, "encodeur_region.pkl")
ENC_CATEGORIE      = os.path.join(DIR_MODELE, "encodeur_categorie.pkl")
LISTE_FEATURES     = os.path.join(DIR_MODELE, "liste_features.pkl")

# ── Projet Pipeline Devis ─────────────────────────────────────
DIR_SORTIES        = os.path.join(ROOT, "Projet_Pipeline", "Sorties")
FICHIER_DEVIS      = os.path.join(DIR_SORTIES, "devis_complet.json")

# Création automatique des dossiers si absents
for d in [DIR_PLANS, DIR_MODELE, DIR_SORTIES]:
    os.makedirs(d, exist_ok=True)