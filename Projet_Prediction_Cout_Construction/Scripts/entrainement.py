"""
╔══════════════════════════════════════════════════════════════════╗
║   ENTRAÎNEMENT — IA 1 : PRÉDICTION COÛT CONSTRUCTION           ║
║   Dataset : dataset_madagascar_btp_final.csv                    ║
║   Projet  : Projet_Prediction_Cout_Construction                 ║
╚══════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════════
# PARAMÈTRES
# ═══════════════════════════════════════════════════════════════════

EPOCHS     = 300
BATCH_SIZE = 32
TEST_SIZE  = 0.2

BASE_DONNEES = r"D:\PFE\Projet_Prediction_Cout_Construction\Donnees"
BASE_MODELE  = r"D:\PFE\Projet_Prediction_Cout_Construction\Modele"
os.makedirs(BASE_MODELE, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 1 — CHARGEMENT
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  ÉTAPE 1 — CHARGEMENT DU DATASET")
print("="*60)

df = pd.read_csv(
    os.path.join(BASE_DONNEES, "dataset_madagascar_btp_v2.csv"),
    encoding="utf-8"
)

print(f"\nAperçu :")
print(df.head())
print(f"\nColonnes disponibles : {list(df.columns)}")
print(f"Nombre de lignes     : {len(df)}")
print(f"Valeurs manquantes   :\n{df.isnull().sum()}")

# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 2 — COLONNES DU DATASET
# ═══════════════════════════════════════════════════════════════════

# ── Cible ──
COL_CIBLE              = "cout_total"

# ── Numériques ──
COL_SURFACE            = "surface_m2"
COL_SURFACE_TERRAIN    = "surface_terrain"
COL_NB_CHAMBRES        = "nombre_chambres"
COL_NB_SDB             = "nombre_salle_bain"
COL_GARAGE             = "presence_garage"
COL_NB_ETAGES          = "nombre_etages"
COL_DISTANCE_CENTRE    = "distance_centre"
COL_ANNEE_CONSTRUCTION = "annee_construction"
COL_ANNEE_PROJET       = "annee_projet"
COL_MAIN_OEUVRE        = "cout_main_oeuvre"
COL_DUREE              = "duree_construction"
COL_BALCON             = "presence_balcon"
COL_SOLAIRE            = "systeme_solaire"
COL_INFLATION          = "inflation_materiaux"

# ── Catégorielles ──
COL_LOCALISATION       = "localisation"
COL_TYPE               = "type_construction"
COL_QUALITE            = "qualite_materiaux"
COL_FINITION           = "niveau_finition"
COL_TOITURE            = "type_toiture"
COL_FONDATION          = "type_fondation"
COL_SOL                = "type_sol"
COL_CARRELAGE          = "type_carrelage"
COL_PEINTURE           = "type_peinture"

COLS_CATEGORIELLE = [
    COL_LOCALISATION,
    COL_TYPE,
    COL_QUALITE,
    COL_FINITION,
    COL_TOITURE,
    COL_FONDATION,
    COL_SOL,
    COL_CARRELAGE,
    COL_PEINTURE,
]

COLS_NUMERIQUES = [
    COL_SURFACE,
    COL_SURFACE_TERRAIN,
    COL_NB_CHAMBRES,
    COL_NB_SDB,
    COL_GARAGE,
    COL_NB_ETAGES,
    COL_DISTANCE_CENTRE,
    COL_ANNEE_CONSTRUCTION,
    COL_ANNEE_PROJET,
    COL_MAIN_OEUVRE,
    COL_DUREE,
    COL_BALCON,
    COL_SOLAIRE,
    COL_INFLATION,
]

# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 3 — NETTOYAGE
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  ÉTAPE 3 — NETTOYAGE")
print("="*60)

cols_requises = [COL_CIBLE] + COLS_NUMERIQUES + COLS_CATEGORIELLE
df = df.dropna(subset=cols_requises).reset_index(drop=True)

# Suppression des coûts aberrants (< 1M ou > 10 milliards Ar)
avant = len(df)
df = df[df[COL_CIBLE] >= 1_000_000]
df = df[df[COL_CIBLE] <= 10_000_000_000]
apres = len(df)
print(f"Lignes supprimées (coût aberrant) : {avant - apres}")
print(f"Lignes restantes                  : {apres}")

# Afficher les valeurs uniques des catégorielles
for col in COLS_CATEGORIELLE:
    print(f"\n{col} : {sorted(df[col].unique())}")

print(f"\nStatistiques coût total (Ar) :")
print(df[COL_CIBLE].describe().apply(lambda x: f"{x:,.0f}"))

# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 4 — ENCODAGE
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  ÉTAPE 4 — ENCODAGE")
print("="*60)

enc_localisation = LabelEncoder()
enc_type         = LabelEncoder()
enc_qualite      = LabelEncoder()
enc_finition     = LabelEncoder()
enc_toiture      = LabelEncoder()
enc_fondation    = LabelEncoder()
enc_sol          = LabelEncoder()
enc_carrelage    = LabelEncoder()
enc_peinture     = LabelEncoder()

df["localisation_encode"] = enc_localisation.fit_transform(df[COL_LOCALISATION])
df["type_encode"]         = enc_type.fit_transform(df[COL_TYPE])
df["qualite_encode"]      = enc_qualite.fit_transform(df[COL_QUALITE])
df["finition_encode"]     = enc_finition.fit_transform(df[COL_FINITION])
df["toiture_encode"]      = enc_toiture.fit_transform(df[COL_TOITURE])
df["fondation_encode"]    = enc_fondation.fit_transform(df[COL_FONDATION])
df["sol_encode"]          = enc_sol.fit_transform(df[COL_SOL])
df["carrelage_encode"]    = enc_carrelage.fit_transform(df[COL_CARRELAGE])
df["peinture_encode"]     = enc_peinture.fit_transform(df[COL_PEINTURE])

print(f"Localisations enc.  : {list(enc_localisation.classes_)}")
print(f"Types encodés       : {list(enc_type.classes_)}")
print(f"Qualités encodées   : {list(enc_qualite.classes_)}")
print(f"Finitions encodées  : {list(enc_finition.classes_)}")
print(f"Toitures encodées   : {list(enc_toiture.classes_)}")
print(f"Fondations encodées : {list(enc_fondation.classes_)}")
print(f"Sols encodés        : {list(enc_sol.classes_)}")
print(f"Carrelages encodés  : {list(enc_carrelage.classes_)}")
print(f"Peintures encodées  : {list(enc_peinture.classes_)}")

# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 5 — FEATURES & CIBLE
# ═══════════════════════════════════════════════════════════════════

liste_features = [
    # ── Surfaces ──
    COL_SURFACE,
    COL_SURFACE_TERRAIN,

    # ── Pièces / niveaux ──
    COL_NB_CHAMBRES,
    COL_NB_SDB,
    COL_GARAGE,
    COL_NB_ETAGES,

    # ── Géo / temporel ──
    COL_DISTANCE_CENTRE,
    COL_ANNEE_CONSTRUCTION,
    COL_ANNEE_PROJET,

    # ── Coût & durée ──
    COL_DUREE,

    # ── Équipements ──
    COL_BALCON,
    COL_SOLAIRE,

    # ── Marché ──
    COL_INFLATION,

    # ── Catégorielles encodées ──
    "localisation_encode",
    "type_encode",
    "qualite_encode",
    "finition_encode",
    "toiture_encode",
    "fondation_encode",
    "sol_encode",
    "carrelage_encode",
    "peinture_encode",
]

X = df[liste_features].values
y = df[COL_CIBLE].values

print(f"\nFeatures ({len(liste_features)}) : {liste_features}")
print(f"X.shape : {X.shape}")
print(f"y.shape : {y.shape}")

# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 6 — SPLIT & NORMALISATION
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  ÉTAPE 6 — SPLIT & NORMALISATION")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print(f"Train : {X_train.shape[0]} exemples")
print(f"Test  : {X_test.shape[0]} exemples")

# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 7 — MODÈLE MLP
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  ÉTAPE 7 — ARCHITECTURE DU MODÈLE")
print("="*60)

modele = tf.keras.Sequential([
    tf.keras.Input(shape=(len(liste_features),)),

    layers.Dense(512, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),

    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.2),

    layers.Dense(128, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.2),

    layers.Dense(64,  activation='relu'),
    layers.Dense(32,  activation='relu'),
    layers.Dense(1)
])

modele.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)

modele.summary()

# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 8 — ENTRAÎNEMENT
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  ÉTAPE 8 — ENTRAÎNEMENT")
print("="*60)

callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=30,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=15,
        min_lr=1e-6,
        verbose=1
    ),
]

historique = modele.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

print(f"\nArrêt à l'epoch : {len(historique.history['loss'])}")

# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 9 — ÉVALUATION
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  ÉTAPE 9 — ÉVALUATION")
print("="*60)

y_pred   = modele.predict(X_test).flatten()
mae_reel = np.mean(np.abs(y_test - y_pred))
rmse     = np.sqrt(np.mean((y_test - y_pred) ** 2))
err_pct  = (mae_reel / y_test.mean()) * 100

# R² score
ss_res = np.sum((y_test - y_pred) ** 2)
ss_tot = np.sum((y_test - y_test.mean()) ** 2)
r2     = 1 - ss_res / ss_tot

print(f"\nCoût réel moyen   : {y_test.mean():>15,.0f} Ar")
print(f"Coût prédit moyen : {y_pred.mean():>15,.0f} Ar")
print(f"MAE               : {mae_reel:>15,.0f} Ar")
print(f"RMSE              : {rmse:>15,.0f} Ar")
print(f"Erreur relative   : {err_pct:.1f} %")
print(f"R²                : {r2:.4f}")

print("\n--- 10 exemples réel vs prédit ---")
for i in range(min(10, len(y_test))):
    ecart = y_pred[i] - y_test[i]
    print(
        f"  Réel : {y_test[i]:>12,.0f} Ar  |  "
        f"Prédit : {y_pred[i]:>12,.0f} Ar  |  "
        f"Écart : {ecart:>+12,.0f} Ar"
    )

# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 10 — COURBES D'APPRENTISSAGE
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  ÉTAPE 10 — COURBES D'APPRENTISSAGE")
print("="*60)

plt.figure(figsize=(18, 4))

# Loss
plt.subplot(1, 3, 1)
plt.plot(historique.history['loss'],     label='Train loss')
plt.plot(historique.history['val_loss'], label='Val loss')
plt.title('Loss (MSE)')
plt.xlabel('Epoch')
plt.legend()
plt.yscale('log')

# MAE
plt.subplot(1, 3, 2)
plt.plot(historique.history['mae'],     label='Train MAE')
plt.plot(historique.history['val_mae'], label='Val MAE')
plt.title('MAE (Ariary)')
plt.xlabel('Epoch')
plt.legend()

# Réel vs Prédit
plt.subplot(1, 3, 3)
plt.scatter(y_test / 1e6, y_pred / 1e6, alpha=0.4, s=10)
lim_min = min(y_test.min(), y_pred.min()) / 1e6
lim_max = max(y_test.max(), y_pred.max()) / 1e6
plt.plot([lim_min, lim_max], [lim_min, lim_max], 'r--', label='Idéal')
plt.xlabel('Réel (M Ar)')
plt.ylabel('Prédit (M Ar)')
plt.title(f'Réel vs Prédit  (R²={r2:.3f})')
plt.legend()

plt.tight_layout()
chemin_courbes = os.path.join(BASE_MODELE, "courbes_entrainement.png")
plt.savefig(chemin_courbes, dpi=150)
plt.close()
print(f"Courbes sauvegardées : {chemin_courbes}")

# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 11 — SAUVEGARDE
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  ÉTAPE 11 — SAUVEGARDE")
print("="*60)

modele.save(os.path.join(BASE_MODELE, "modele_cout_construction.h5"))
print("  modele_cout_construction.h5    ✓")

joblib.dump(scaler,           os.path.join(BASE_MODELE, "scaler.pkl"))
print("  scaler.pkl                     ✓")

joblib.dump(enc_localisation, os.path.join(BASE_MODELE, "encodeur_localisation.pkl"))
print("  encodeur_localisation.pkl      ✓")

joblib.dump(enc_type,         os.path.join(BASE_MODELE, "encodeur_type.pkl"))
print("  encodeur_type.pkl              ✓")

joblib.dump(enc_qualite,      os.path.join(BASE_MODELE, "encodeur_qualite.pkl"))
print("  encodeur_qualite.pkl           ✓")

joblib.dump(enc_finition,     os.path.join(BASE_MODELE, "encodeur_finition.pkl"))
print("  encodeur_finition.pkl          ✓")

joblib.dump(enc_toiture,      os.path.join(BASE_MODELE, "encodeur_toiture.pkl"))
print("  encodeur_toiture.pkl           ✓")

joblib.dump(enc_fondation,    os.path.join(BASE_MODELE, "encodeur_fondation.pkl"))
print("  encodeur_fondation.pkl         ✓")

joblib.dump(enc_sol,          os.path.join(BASE_MODELE, "encodeur_sol.pkl"))
print("  encodeur_sol.pkl               ✓")

joblib.dump(enc_carrelage,    os.path.join(BASE_MODELE, "encodeur_carrelage.pkl"))
print("  encodeur_carrelage.pkl         ✓")

joblib.dump(enc_peinture,     os.path.join(BASE_MODELE, "encodeur_peinture.pkl"))
print("  encodeur_peinture.pkl          ✓")

joblib.dump(liste_features,   os.path.join(BASE_MODELE, "liste_features.pkl"))
print("  liste_features.pkl             ✓")

# ═══════════════════════════════════════════════════════════════════
# RÉCAPITULATIF
# ═══════════════════════════════════════════════════════════════════

print("\n" + "="*60)
print("  RÉCAPITULATIF FINAL")
print("="*60)
print(f"  Dataset          : {len(df)} exemples malgaches")
print(f"  Features         : {len(liste_features)}")
print(f"  MAE              : {mae_reel:,.0f} Ar  ({err_pct:.1f}%)")
print(f"  R²               : {r2:.4f}")
print(f"  Localisations    : {list(enc_localisation.classes_)}")
print(f"  Types            : {list(enc_type.classes_)}")
print(f"  Qualités         : {list(enc_qualite.classes_)}")
print(f"  Finitions        : {list(enc_finition.classes_)}")
print(f"  Toitures         : {list(enc_toiture.classes_)}")
print(f"  Fondations       : {list(enc_fondation.classes_)}")
print(f"  Sols             : {list(enc_sol.classes_)}")
print(f"  Carrelages       : {list(enc_carrelage.classes_)}")
print(f"  Peintures        : {list(enc_peinture.classes_)}")
print("\n  → Modèle prêt pour pipeline_devis.py")
print("="*60)