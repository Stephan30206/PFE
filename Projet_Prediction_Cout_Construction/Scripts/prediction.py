import numpy as np
import tensorflow as tf
import joblib
import os

# =========================================================
# CHEMIN DU DOSSIER MODELE
# =========================================================

BASE_DIR = r"D:\PFE\Projet_Prediction_Cout_Construction\Modele"

# =========================================================
# CHARGEMENT DU MODELE
# =========================================================
model_path = os.path.join(BASE_DIR, "modele_cout_construction.h5")
modele = tf.keras.models.load_model(
    model_path,
    compile=False   # IMPORTANT pour éviter erreurs loss/metrics
)

# =========================================================
# CHARGEMENT SCALER + ENCODEURS + MAPPINGS
# =========================================================

scaler              = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
encodeurs_cat       = joblib.load(os.path.join(BASE_DIR, "encodeurs_cat.pkl"))
mapping_localisation = joblib.load(os.path.join(BASE_DIR, "mapping_localisation.pkl"))
toutes_features     = joblib.load(os.path.join(BASE_DIR, "liste_features.pkl"))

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
# DONNÉES À PRÉDIRE
# =========================================================
# Modifier ces valeurs pour tester un nouveau projet

# --- Numériques ---
SURFACE_M2           = 180        # surface bâtiment en m²
SURFACE_TERRAIN      = 400        # surface terrain en m²
NOMBRE_CHAMBRES      = 3
NOMBRE_SALLE_BAIN    = 2
PRESENCE_GARAGE      = 1          # 0 = non, 1 = oui, 2 = double
NOMBRE_ETAGES        = 2
DISTANCE_CENTRE      = 5000       # en mètres
ANNEE_CONSTRUCTION   = 2020
ANNEE_PROJET         = 2022
COUT_MAIN_OEUVRE     = 80_000_000 # estimation main d'œuvre en Ar
DUREE_CONSTRUCTION   = 12         # en mois
PRESENCE_BALCON      = 1          # 0 = non, 1 = oui
SYSTEME_SOLAIRE      = 1          # 0 = non, 1 = oui
INFLATION_MATERIAUX  = 0.14       # taux inflation (ex: 0.14 = 14%)

# --- Catégorielles ---
# Utiliser uniquement les valeurs affichées ci-dessus
LOCALISATION         = "Ivandry"
TYPE_CONSTRUCTION    = "Villa moderne"
QUALITE_MATERIAUX    = "Premium"
NIVEAU_FINITION      = "Haut de gamme"
TYPE_TOITURE         = "Tuile céramique"
TYPE_FONDATION       = "Semelle filante béton armé"
TYPE_SOL             = "Latéritique"
TYPE_CARRELAGE       = "Grès cérame grand format"
TYPE_PEINTURE        = "Peinture décorative"

# =========================================================
# ENCODAGE
# =========================================================

# Localisation → prix moyen du quartier
if LOCALISATION in mapping_localisation:
    localisation_encode = mapping_localisation[LOCALISATION]
else:
    localisation_encode = sum(mapping_localisation.values()) / len(mapping_localisation)
    print(f"  Localisation '{LOCALISATION}' inconnue → moyenne utilisée")

# Variables catégorielles → LabelEncoder
categories = {
    'type_construction' : TYPE_CONSTRUCTION,
    'qualite_materiaux' : QUALITE_MATERIAUX,
    'niveau_finition'   : NIVEAU_FINITION,
    'type_toiture'      : TYPE_TOITURE,
    'type_fondation'    : TYPE_FONDATION,
    'type_sol'          : TYPE_SOL,
    'type_carrelage'    : TYPE_CARRELAGE,
    'type_peinture'     : TYPE_PEINTURE,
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
    SURFACE_TERRAIN,
    NOMBRE_CHAMBRES,
    NOMBRE_SALLE_BAIN,
    PRESENCE_GARAGE,
    NOMBRE_ETAGES,
    DISTANCE_CENTRE,
    ANNEE_CONSTRUCTION,
    ANNEE_PROJET,
    COUT_MAIN_OEUVRE,
    DUREE_CONSTRUCTION,
    PRESENCE_BALCON,
    SYSTEME_SOLAIRE,
    INFLATION_MATERIAUX,
]

valeurs_encodees = [
    cat_encodes['type_construction'],
    cat_encodes['qualite_materiaux'],
    cat_encodes['niveau_finition'],
    cat_encodes['type_toiture'],
    cat_encodes['type_fondation'],
    cat_encodes['type_sol'],
    cat_encodes['type_carrelage'],
    cat_encodes['type_peinture'],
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

prediction = modele.predict(entree)
cout = prediction[0][0]

# =========================================================
# RÉSULTAT
# =========================================================

print("\n===== PRÉDICTION =====")
print(f"{'Surface bâtiment':<25}: {SURFACE_M2} m²")
print(f"{'Surface terrain':<25}: {SURFACE_TERRAIN} m²")
print(f"{'Type construction':<25}: {TYPE_CONSTRUCTION}")
print(f"{'Qualité matériaux':<25}: {QUALITE_MATERIAUX}")
print(f"{'Niveau finition':<25}: {NIVEAU_FINITION}")
print(f"{'Nombre de chambres':<25}: {NOMBRE_CHAMBRES}")
print(f"{'Salles de bain':<25}: {NOMBRE_SALLE_BAIN}")
print(f"{'Garage':<25}: {PRESENCE_GARAGE}")
print(f"{'Nombre d étages':<25}: {NOMBRE_ETAGES}")
print(f"{'Balcon':<25}: {'Oui' if PRESENCE_BALCON else 'Non'}")
print(f"{'Système solaire':<25}: {'Oui' if SYSTEME_SOLAIRE else 'Non'}")
print(f"{'Type toiture':<25}: {TYPE_TOITURE}")
print(f"{'Type fondation':<25}: {TYPE_FONDATION}")
print(f"{'Type sol':<25}: {TYPE_SOL}")
print(f"{'Type carrelage':<25}: {TYPE_CARRELAGE}")
print(f"{'Type peinture':<25}: {TYPE_PEINTURE}")
print(f"{'Localisation':<25}: {LOCALISATION}")
print(f"{'Distance centre':<25}: {DISTANCE_CENTRE / 1000:.1f} km")
print(f"{'Année construction':<25}: {ANNEE_CONSTRUCTION}")
print(f"{'Durée travaux':<25}: {DUREE_CONSTRUCTION} mois")
print(f"{'Inflation matériaux':<25}: {INFLATION_MATERIAUX * 100:.0f} %")
print(f"{'Main d œuvre estimée':<25}: {COUT_MAIN_OEUVRE:,.0f} Ar")

print(f"\n{'─'*45}")
print(f"  Coût total estimé : {cout:,.0f} Ar")
print(f"{'─'*45}")

# =========================================================
# INTERPRÉTATION DU RÉSULTAT
# =========================================================

if cout < 200_000_000:
    niveau = "Économique       (< 200 millions Ar)"
elif cout < 500_000_000:
    niveau = "Intermédiaire    (200 – 500 millions Ar)"
elif cout < 800_000_000:
    niveau = "Haut de gamme    (500 – 800 millions Ar)"
else:
    niveau = "Luxe             (> 800 millions Ar)"

print(f"  Niveau de prix    : {niveau}")
print(f"{'─'*45}")