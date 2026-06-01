import numpy as np
import tensorflow as tf
import joblib
import os

# =========================================================
# CHEMIN MODELE (LOCAL UNIQUEMENT)
# =========================================================

BASE_DIR = r"D:\PFE\Projet_Prediction_Prix_Materiaux\Modele"

# =========================================================
# CHARGEMENT DU MODELE KERAS
# =========================================================

model_path = os.path.join(BASE_DIR, "modele_prix_materiaux.h5")

modele = tf.keras.models.load_model(
    model_path,
    compile=False   # IMPORTANT pour éviter erreurs loss/metrics
)

# =========================================================
# CHARGEMENT SCALER + ENCODEURS
# =========================================================

scaler_X           = joblib.load(os.path.join(BASE_DIR, "scaler_X.pkl"))
encodeur_materiau  = joblib.load(os.path.join(BASE_DIR, "encodeur_materiau.pkl"))
encodeur_region    = joblib.load(os.path.join(BASE_DIR, "encodeur_region.pkl"))
encodeur_categorie = joblib.load(os.path.join(BASE_DIR, "encodeur_categorie.pkl"))
liste_features     = joblib.load(os.path.join(BASE_DIR, "liste_features.pkl"))

# =========================================================
# AFFICHER LES VALEURS DISPONIBLES
# =========================================================

print("\n===== VALEURS DISPONIBLES =====")

print("\nMatériaux disponibles :")
print(encodeur_materiau.classes_)

print("\nRégions disponibles :")
print(encodeur_region.classes_)

print("\nCatégories disponibles :")
print(encodeur_categorie.classes_)

# =========================================================
# PRIX DE RÉFÉRENCE 2024 — ANTANANARIVO (calibrés)
# Source : dataset recalibré sur prix réels malgaches
# =========================================================

REFERENCE_PRIX_2024 = {
    "Acier galvanisé"    :  57_177,
    "Bois de charpente"  : 885_610,
    "Bois de coffrage"   : 488_399,
    "Brique rouge"       :     546,
    "Carrelage premium"  : 113_067,
    "Carrelage standard" :  40_314,
    "Ciment CEM I"       :  49_307,
    "Ciment CEM II"      :  42_776,
    "Colle carrelage"    :  24_829,
    "Câble électrique"   :  10_247,
    "Enduit de façade"   :  32_484,
    "Fenêtre aluminium"  :1_481_818,
    "Fer à béton 10mm"   : 168_173,
    "Fer à béton 12mm"   : 207_886,
    "Fer à béton 8mm"    : 140_690,
    "Gravier 15/25"      : 203_799,
    "Gravier 5/15"       : 189_450,
    "PVC Ø110 (6m)"      :  84_415,
    "Parpaing creux"     :   2_806,
    "Peinture extérieure":  98_946,
    "Peinture glycéro"   : 129_711,
    "Peinture intérieure":  79_147,
    "Plâtre en sac"      :  29_494,
    "Porte en bois"      : 641_541,
    "Robinet standard"   :  64_615,
    "Sable de mer"       :  64_776,
    "Sable rivière"      :  93_091,
    "Tuile béton"        :   5_201,
    "Tôle ondulée 3m"    : 120_602,
    "Tôle ondulée 6m"    : 217_858,
}

# =========================================================
# DONNÉES À PRÉDIRE
# =========================================================
# Modifier ces valeurs pour prédire le prix futur

MATERIAU  = "Ciment CEM I"
REGION    = "Antananarivo"
CATEGORIE = "Gros œuvre"

ANNEE_FUTURE         = 2026
MOIS_FUTUR           = 6

INFLATION_OFFICIELLE = 7.8      # inflation 2025-2026 Madagascar
TENDANCE             = 0.085    # tendance haussière estimée
CHOC_ECONOMIQUE      = 0.0      # 0.0 = pas de choc
SAISON_TRAVAUX       = 1        # 1 = saison sèche (mai-oct)

# =========================================================
# CALCUL AUTOMATIQUE DES LAGS DEPUIS RÉFÉRENCE 2024
# =========================================================
# Progression mensuelle réaliste (+0.7% par mois ≈ 8.5%/an)

ref = REFERENCE_PRIX_2024.get(MATERIAU, 50_000)

# On simule 12 mois de progression depuis fin 2024 → début 2026
PRIX_MOIS_3 = int(ref * (1 + TENDANCE) ** (10/12))   # octobre 2025
PRIX_MOIS_2 = int(ref * (1 + TENDANCE) ** (11/12))   # novembre 2025
PRIX_MOIS_1 = int(ref * (1 + TENDANCE) ** (12/12))   # décembre 2025

PRIX_BASE_2010 = int(ref / ((1 + TENDANCE) ** 14))

VARIATION_MENSUELLE = round(
    (PRIX_MOIS_1 - PRIX_MOIS_2) / max(PRIX_MOIS_2, 1) * 100, 2
)

# =========================================================
# ENCODAGE
# =========================================================

materiau_encode  = encodeur_materiau.transform([MATERIAU])[0]
region_encode    = encodeur_region.transform([REGION])[0]
categorie_encode = encodeur_categorie.transform([CATEGORIE])[0]

# =========================================================
# CRÉATION DU VECTEUR D'ENTRÉE
# =========================================================

entree = np.array([[
    ANNEE_FUTURE,
    MOIS_FUTUR,
    SAISON_TRAVAUX,
    INFLATION_OFFICIELLE,
    TENDANCE,
    VARIATION_MENSUELLE,
    CHOC_ECONOMIQUE,
    PRIX_MOIS_1,
    PRIX_MOIS_2,
    PRIX_MOIS_3,
    PRIX_BASE_2010,
    materiau_encode,
    region_encode,
    categorie_encode,
]])

# =========================================================
# NORMALISATION
# =========================================================

entree_scaled = scaler_X.transform(entree)

# =========================================================
# PRÉDICTION
# =========================================================

prediction = modele.predict(entree_scaled)
prix_predit = prediction[0][0]

# =========================================================
# RÉSULTAT
# =========================================================

print("\n===== PRÉDICTION =====")
print(f"{'Matériau':<25}: {MATERIAU}")
print(f"{'Région':<25}: {REGION}")
print(f"{'Catégorie':<25}: {CATEGORIE}")
print(f"{'Période cible':<25}: {MOIS_FUTUR:02d}/{ANNEE_FUTURE}")
print(f"{'Inflation prévue':<25}: {INFLATION_OFFICIELLE} %")
print(f"{'Tendance annuelle':<25}: {TENDANCE * 100:.1f} %")
print(f"{'Choc économique':<25}: {CHOC_ECONOMIQUE * 100:.0f} %")
print(f"{'Saison travaux':<25}: {'Oui (saison sèche)' if SAISON_TRAVAUX else 'Non (saison pluies)'}")

print(f"\n--- Historique simulé (depuis prix réel 2024) ---")
print(f"  Oct 2025 (mois -3) : {PRIX_MOIS_3:>12,.0f} Ar")
print(f"  Nov 2025 (mois -2) : {PRIX_MOIS_2:>12,.0f} Ar")
print(f"  Déc 2025 (mois -1) : {PRIX_MOIS_1:>12,.0f} Ar")
print(f"  Prix moyen 2024    : {ref:>12,.0f} Ar")
print(f"  Prix base 2010     : {PRIX_BASE_2010:>12,.0f} Ar")

print(f"\n{'─'*48}")
print(f"  Prix futur estimé  : {prix_predit:>12,.0f} Ar")
print(f"{'─'*48}")

# =========================================================
# VARIATION PAR RAPPORT AU MOIS PRÉCÉDENT
# =========================================================

variation = ((prix_predit - PRIX_MOIS_1) / max(PRIX_MOIS_1, 1)) * 100

if variation > 3:
    label = f"⬆  Hausse   (+{variation:.1f} %)"
elif variation > 0:
    label = f"↗  Légère hausse  (+{variation:.1f} %)"
elif variation > -3:
    label = f"↘  Légère baisse  ({variation:.1f} %)"
else:
    label = f"⬇  Baisse   ({variation:.1f} %)"

print(f"  Variation / déc 2025 :  {label}")
print(f"{'─'*48}")

# =========================================================
# COMPARAISON AVEC 2024
# =========================================================

variation_annuelle = ((prix_predit - ref) / max(ref, 1)) * 100
print(f"  Hausse vs 2024       :  +{variation_annuelle:.1f} % ({int(prix_predit - ref):+,.0f} Ar)")
print(f"{'─'*48}")