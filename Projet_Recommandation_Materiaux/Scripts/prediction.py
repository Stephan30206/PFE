import numpy as np
import tensorflow as tf
import joblib
import os

# =========================================================
# CHEMIN DU DOSSIER MODELE
# =========================================================

BASE_DIR = r"D:\PFE\Projet_Recommandation_Materiaux\Modele"

# =========================================================
# CHARGEMENT DU MODELE
# =========================================================

modele = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "modele_recommandation.h5")
)

# =========================================================
# CHARGEMENT SCALER + ENCODEURS + MAPPINGS
# =========================================================

scaler               = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
encodeurs_cat        = joblib.load(os.path.join(BASE_DIR, "encodeurs_cat.pkl"))
mapping_localisation = joblib.load(os.path.join(BASE_DIR, "mapping_localisation.pkl"))
toutes_features      = joblib.load(os.path.join(BASE_DIR, "liste_features.pkl"))

# =========================================================
# TABLES DES MATÉRIAUX DISPONIBLES
# =========================================================
# Prix unitaires en Ariary — données locales Madagascar

MATERIAUX_TOITURE = {
    "Chaume traité":         {"prix_m2": 25_000,  "qualite": 1, "duree_vie": 8},
    "Tôle galvanisée":       {"prix_m2": 35_000,  "qualite": 1, "duree_vie": 15},
    "Tôle pré-laquée":       {"prix_m2": 55_000,  "qualite": 2, "duree_vie": 20},
    "Bac acier":             {"prix_m2": 65_000,  "qualite": 3, "duree_vie": 25},
    "Tuile béton":           {"prix_m2": 75_000,  "qualite": 3, "duree_vie": 30},
    "Tuile céramique":       {"prix_m2": 110_000, "qualite": 4, "duree_vie": 40},
}

MATERIAUX_CARRELAGE = {
    "Carreaux ciment local":    {"prix_m2": 18_000},
    "Grès cérame standard":     {"prix_m2": 35_000},
    "Parquet flottant":         {"prix_m2": 45_000},
    "Grès cérame importé":      {"prix_m2": 65_000},
    "Grès cérame grand format": {"prix_m2": 95_000},
    "Marbre importé":           {"prix_m2": 150_000},
}

MATERIAUX_PEINTURE = {
    "Peinture locale basique": {"prix_m2": 4_000},
    "Peinture vinylique":      {"prix_m2": 8_000},
    "Peinture acrylique":      {"prix_m2": 12_000},
    "Peinture décorative":     {"prix_m2": 20_000},
    "Peinture époxy":          {"prix_m2": 28_000},
}

MATERIAUX_FONDATION = {
    "Béton cyclopéen":             {"cout_ml": 180_000, "qualite": 2},
    "Semelle isolée":              {"cout_ml": 220_000, "qualite": 3},
    "Semelle filante béton armé":  {"cout_ml": 280_000, "qualite": 4},
    "Radier général":              {"cout_ml": 350_000, "qualite": 4},
    "Pieux béton":                 {"cout_ml": 500_000, "qualite": 5},
}

# =========================================================
# AFFICHER LES VALEURS DISPONIBLES
# =========================================================

print("\n===== VALEURS DISPONIBLES =====")

print("\nLocalisations disponibles :")
print(sorted(mapping_localisation.keys()))

for nom, enc in encodeurs_cat.items():
    print(f"\n{nom} :")
    print(enc.classes_)

# =========================================================
# DONNÉES DU CLIENT À ANALYSER
# =========================================================
# Modifier ces valeurs pour tester un nouveau projet

# --- Numériques ---
SURFACE_M2           = 150        # surface bâtiment en m²
NOMBRE_CHAMBRES      = 3
NOMBRE_SALLE_BAIN    = 2
NOMBRE_ETAGES        = 1
PRESENCE_GARAGE      = 1          # 0 = non, 1 = simple, 2 = double
PRESENCE_BALCON      = 1          # 0 = non, 1 = oui
SYSTEME_SOLAIRE      = 0          # 0 = non, 1 = oui
ANNEE_PROJET         = 2024
DUREE_CONSTRUCTION   = 12         # en mois
INFLATION_MATERIAUX  = 0.12       # taux inflation (ex: 0.12 = 12%)

BUDGET_CLIENT        = 180_000_000  # budget disponible en Ariary

# --- Catégorielles ---
# Utiliser uniquement les valeurs affichées ci-dessus
LOCALISATION         = "Ivandry"
TYPE_MAISON          = "Villa standard"
NIVEAU_FINITION      = "Standard"
QUALITE_MATERIAUX    = "Standard"

# Matériaux choisis par le client
TOITURE_ACTUELLE     = "Tuile céramique"
CARRELAGE_ACTUEL     = "Grès cérame importé"
PEINTURE_ACTUELLE    = "Peinture décorative"
FONDATION_ACTUELLE   = "Semelle filante béton armé"

# =========================================================
# CALCUL DES COÛTS ACTUELS
# =========================================================

cout_toiture   = MATERIAUX_TOITURE[TOITURE_ACTUELLE]["prix_m2"]   * SURFACE_M2 * 0.6
cout_carrelage = MATERIAUX_CARRELAGE[CARRELAGE_ACTUEL]["prix_m2"] * SURFACE_M2
cout_peinture  = MATERIAUX_PEINTURE[PEINTURE_ACTUELLE]["prix_m2"] * SURFACE_M2 * 2.5
cout_fondation = MATERIAUX_FONDATION[FONDATION_ACTUELLE]["cout_ml"] * (SURFACE_M2 ** 0.5) * 4
cout_gros_oeuvre = SURFACE_M2 * 700_000  # estimation gros œuvre standard
cout_total_estime = int(cout_toiture + cout_carrelage + cout_peinture + cout_fondation + cout_gros_oeuvre)

budget_suffisant = 1 if BUDGET_CLIENT >= cout_total_estime else 0

# =========================================================
# CALCUL DES MEILLEURES ALTERNATIVES
# =========================================================

def meilleure_alternative_toiture(toiture_actuelle, surface):
    prix_actuel = MATERIAUX_TOITURE[toiture_actuelle]["prix_m2"]
    moins_cheres = {k: v for k, v in MATERIAUX_TOITURE.items()
                    if v["prix_m2"] < prix_actuel}
    if not moins_cheres:
        return toiture_actuelle, 0
    meilleure = max(moins_cheres, key=lambda k: moins_cheres[k]["prix_m2"])
    economie = (prix_actuel - moins_cheres[meilleure]["prix_m2"]) * surface * 0.6
    return meilleure, int(economie)

def meilleure_alternative_carrelage(carrelage_actuel, surface):
    prix_actuel = MATERIAUX_CARRELAGE[carrelage_actuel]["prix_m2"]
    moins_chers = {k: v for k, v in MATERIAUX_CARRELAGE.items()
                   if v["prix_m2"] < prix_actuel}
    if not moins_chers:
        return carrelage_actuel, 0
    meilleur = max(moins_chers, key=lambda k: moins_chers[k]["prix_m2"])
    economie = (prix_actuel - moins_chers[meilleur]["prix_m2"]) * surface
    return meilleur, int(economie)

def meilleure_alternative_peinture(peinture_actuelle, surface):
    prix_actuel = MATERIAUX_PEINTURE[peinture_actuelle]["prix_m2"]
    moins_cheres = {k: v for k, v in MATERIAUX_PEINTURE.items()
                    if v["prix_m2"] < prix_actuel}
    if not moins_cheres:
        return peinture_actuelle, 0
    meilleure = max(moins_cheres, key=lambda k: moins_cheres[k]["prix_m2"])
    economie = (prix_actuel - moins_cheres[meilleure]["prix_m2"]) * surface * 2.5
    return meilleure, int(economie)

def meilleure_alternative_fondation(fondation_actuelle, surface):
    cout_actuel = MATERIAUX_FONDATION[fondation_actuelle]["cout_ml"]
    moins_cheres = {k: v for k, v in MATERIAUX_FONDATION.items()
                    if v["cout_ml"] < cout_actuel}
    if not moins_cheres:
        return fondation_actuelle, 0
    meilleure = max(moins_cheres, key=lambda k: moins_cheres[k]["cout_ml"])
    economie = (cout_actuel - moins_cheres[meilleure]["cout_ml"]) * (surface ** 0.5) * 4
    return meilleure, int(economie)

alt_toiture,   eco_toiture   = meilleure_alternative_toiture(TOITURE_ACTUELLE,   SURFACE_M2)
alt_carrelage, eco_carrelage = meilleure_alternative_carrelage(CARRELAGE_ACTUEL, SURFACE_M2)
alt_peinture,  eco_peinture  = meilleure_alternative_peinture(PEINTURE_ACTUELLE, SURFACE_M2)
alt_fondation, eco_fondation = meilleure_alternative_fondation(FONDATION_ACTUELLE, SURFACE_M2)

economie_totale = eco_toiture + eco_carrelage + eco_peinture + eco_fondation

# =========================================================
# ENCODAGE
# =========================================================

# Localisation → économie moyenne du quartier
if LOCALISATION in mapping_localisation:
    localisation_encode = mapping_localisation[LOCALISATION]
else:
    localisation_encode = sum(mapping_localisation.values()) / len(mapping_localisation)
    print(f"  Localisation '{LOCALISATION}' inconnue → moyenne utilisée")

# Variables catégorielles → LabelEncoder
categories = {
    'type_maison'      : TYPE_MAISON,
    'niveau_finition'  : NIVEAU_FINITION,
    'qualite_materiaux': QUALITE_MATERIAUX,
    'toiture_actuelle' : TOITURE_ACTUELLE,
    'carrelage_actuel' : CARRELAGE_ACTUEL,
    'peinture_actuelle': PEINTURE_ACTUELLE,
    'fondation_actuelle': FONDATION_ACTUELLE,
}

cat_encodes = {}
for nom, valeur in categories.items():
    cat_encodes[nom] = encodeurs_cat[nom].transform([valeur])[0]

# =========================================================
# CONSTRUCTION DU VECTEUR D'ENTRÉE
# =========================================================
# Ordre identique à l'entraînement (liste_features.pkl)

valeurs_numeriques = [
    SURFACE_M2,
    NOMBRE_CHAMBRES,
    NOMBRE_SALLE_BAIN,
    NOMBRE_ETAGES,
    PRESENCE_GARAGE,
    PRESENCE_BALCON,
    SYSTEME_SOLAIRE,
    cout_toiture,
    cout_carrelage,
    cout_peinture,
    cout_fondation,
    cout_total_estime,
    BUDGET_CLIENT,
    budget_suffisant,
    ANNEE_PROJET,
    DUREE_CONSTRUCTION,
    INFLATION_MATERIAUX,
]

valeurs_encodees = [
    cat_encodes['type_maison'],
    cat_encodes['niveau_finition'],
    cat_encodes['qualite_materiaux'],
    cat_encodes['toiture_actuelle'],
    cat_encodes['carrelage_actuel'],
    cat_encodes['peinture_actuelle'],
    cat_encodes['fondation_actuelle'],
    localisation_encode,
]

entree = np.array([valeurs_numeriques + valeurs_encodees])

# =========================================================
# NORMALISATION
# =========================================================

entree = scaler.transform(entree)

# =========================================================
# PRÉDICTION
# =========================================================

prediction  = modele.predict(entree)
eco_predite = max(0, prediction[0][0])

# =========================================================
# RÉSULTAT
# =========================================================

print("\n===== PROFIL DU PROJET =====")
print(f"{'Localisation':<30}: {LOCALISATION}")
print(f"{'Type de maison':<30}: {TYPE_MAISON}")
print(f"{'Surface bâtiment':<30}: {SURFACE_M2} m²")
print(f"{'Nombre de chambres':<30}: {NOMBRE_CHAMBRES}")
print(f"{'Salles de bain':<30}: {NOMBRE_SALLE_BAIN}")
print(f"{'Nombre d étages':<30}: {NOMBRE_ETAGES}")
print(f"{'Garage':<30}: {PRESENCE_GARAGE}")
print(f"{'Balcon':<30}: {'Oui' if PRESENCE_BALCON else 'Non'}")
print(f"{'Système solaire':<30}: {'Oui' if SYSTEME_SOLAIRE else 'Non'}")
print(f"{'Niveau de finition':<30}: {NIVEAU_FINITION}")
print(f"{'Qualité matériaux':<30}: {QUALITE_MATERIAUX}")
print(f"{'Durée travaux':<30}: {DUREE_CONSTRUCTION} mois")
print(f"{'Inflation matériaux':<30}: {INFLATION_MATERIAUX * 100:.0f} %")

print(f"\n{'─'*55}")
print(f"  Budget client       : {BUDGET_CLIENT:>20,.0f} Ar")
print(f"  Coût total estimé   : {cout_total_estime:>20,.0f} Ar")

if budget_suffisant:
    print(f"  → Budget suffisant  ✔")
else:
    deficit = cout_total_estime - BUDGET_CLIENT
    print(f"  → Budget insuffisant — Déficit : {deficit:,.0f} Ar  ✘")

print(f"{'─'*55}")

print(f"\n===== MATÉRIAUX ACTUELS =====")
print(f"{'Toiture':<30}: {TOITURE_ACTUELLE:<35} → {cout_toiture:>15,.0f} Ar")
print(f"{'Carrelage':<30}: {CARRELAGE_ACTUEL:<35} → {cout_carrelage:>15,.0f} Ar")
print(f"{'Peinture':<30}: {PEINTURE_ACTUELLE:<35} → {cout_peinture:>15,.0f} Ar")
print(f"{'Fondation':<30}: {FONDATION_ACTUELLE:<35} → {cout_fondation:>15,.0f} Ar")

print(f"\n===== RECOMMANDATIONS IA — ALTERNATIVES MOINS CHÈRES =====")
print(f"\n{'Poste':<12} {'Matériau actuel':<35} {'Alternative proposée':<35} {'Économie'}")
print(f"{'─'*100}")
print(f"{'Toiture':<12} {TOITURE_ACTUELLE:<35} {alt_toiture:<35} {eco_toiture:>15,.0f} Ar")
print(f"{'Carrelage':<12} {CARRELAGE_ACTUEL:<35} {alt_carrelage:<35} {eco_carrelage:>15,.0f} Ar")
print(f"{'Peinture':<12} {PEINTURE_ACTUELLE:<35} {alt_peinture:<35} {eco_peinture:>15,.0f} Ar")
print(f"{'Fondation':<12} {FONDATION_ACTUELLE:<35} {alt_fondation:<35} {eco_fondation:>15,.0f} Ar")
print(f"{'─'*100}")
print(f"{'TOTAL':<12} {'':<35} {'':<35} {economie_totale:>15,.0f} Ar")

print(f"\n{'─'*55}")
print(f"  Économie réelle calculée  : {economie_totale:>15,.0f} Ar")
print(f"  Économie prédite (IA)     : {eco_predite:>15,.0f} Ar")
print(f"{'─'*55}")

# =========================================================
# INTERPRÉTATION DE L'ÉCONOMIE
# =========================================================

taux_economie = (economie_totale / cout_total_estime) * 100 if cout_total_estime > 0 else 0

if taux_economie < 5:
    niveau = "Faible potentiel d'économie    (< 5%)"
elif taux_economie < 15:
    niveau = "Économie modérée               (5 – 15%)"
elif taux_economie < 30:
    niveau = "Bonne opportunité d'économie   (15 – 30%)"
else:
    niveau = "Fort potentiel d'économie      (> 30%)"

print(f"  Taux d'économie   : {taux_economie:.1f}%")
print(f"  Niveau            : {niveau}")

# Nouveau coût après substitution
cout_apres = cout_total_estime - economie_totale
print(f"\n  Coût avant substitution : {cout_total_estime:>20,.0f} Ar")
print(f"  Coût après substitution : {cout_apres:>20,.0f} Ar")

if cout_apres <= BUDGET_CLIENT:
    print(f"  → Avec les alternatives, le budget est respecté  ✔")
else:
    nouveau_deficit = cout_apres - BUDGET_CLIENT
    print(f"  → Déficit restant après substitution : {nouveau_deficit:,.0f} Ar  ✘")

print(f"{'─'*55}")