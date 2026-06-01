import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

# =========================================================
# PARAMÈTRES
# =========================================================

EPOCHS     = 500   # Nombre maximum d'itérations
BATCH_SIZE = 32    # Nombre d'exemples traités en une seule fois
TEST_SIZE  = 0.2   # 20% des données pour le test

# =========================================================
# CHARGEMENT DES DONNÉES
# =========================================================

df = pd.read_csv(
    r"D:\PFE\Projet_Recommandation_Materiaux\Donnees\dataset_madagascar_recommandation.csv"
)

print("\n===== APERÇU DES DONNÉES =====")
print(df.head())
print(f"\nNombre d'exemples : {len(df)}")
print(f"Colonnes          : {df.columns.tolist()}")

# =========================================================
# NETTOYAGE
# =========================================================

df = df.dropna()
df = df[df['economie_totale'] >= 0]

print(f"Nombre d'exemples après nettoyage : {len(df)}")

# =========================================================
# ENCODAGE : TARGET ENCODING pour localisation
# =========================================================
# Remplace chaque quartier par l'économie moyenne associée
# → le modèle comprend que Ivandry ≠ Isotry en termes de potentiel

mapping_localisation = df.groupby('localisation')['economie_totale'].mean().to_dict()
df['localisation_encode'] = df['localisation'].map(mapping_localisation)

# =========================================================
# ENCODAGE : LABEL ENCODING pour variables catégorielles
# =========================================================

colonnes_cat = [
    'type_maison',
    'niveau_finition',
    'qualite_materiaux',
    'toiture_actuelle',
    'carrelage_actuel',
    'peinture_actuelle',
    'fondation_actuelle',
]

encodeurs = {}

for col in colonnes_cat:
    enc = LabelEncoder()
    df[col + '_encode'] = enc.fit_transform(df[col])
    encodeurs[col] = enc

# =========================================================
# SÉPARATION ENTRÉES / SORTIE
# =========================================================
# Cible : économie_totale (combien le client peut économiser)

features_numeriques = [
    'surface_m2',
    'nombre_chambres',
    'nombre_salle_bain',
    'nombre_etages',
    'presence_garage',
    'presence_balcon',
    'systeme_solaire',
    'cout_toiture',
    'cout_carrelage',
    'cout_peinture',
    'cout_fondation',
    'cout_total_estime',
    'budget_client',
    'budget_suffisant',
    'annee_projet',
    'duree_construction',
    'inflation_materiaux',
]

features_encodees = [col + '_encode' for col in colonnes_cat] + ['localisation_encode']

toutes_features = features_numeriques + features_encodees

X = df[toutes_features].values
y = df['economie_totale'].values

print(f"\nNombre de features  : {len(toutes_features)}")
print(f"Features utilisées  : {toutes_features}")

# =========================================================
# SÉPARATION ENTRAÎNEMENT / TEST
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=42
)

# =========================================================
# NORMALISATION
# =========================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# =========================================================
# MODÈLE : MLP (Perceptron Multicouche)
# =========================================================

nb_features = len(toutes_features)

modele = tf.keras.Sequential([

    # Couche d'entrée
    layers.Dense(
        256,
        activation='relu',
        input_shape=(nb_features,)
    ),

    # Couches cachées
    layers.Dense(128, activation='relu'),
    layers.Dense(64,  activation='relu'),
    layers.Dense(32,  activation='relu'),
    layers.Dense(16,  activation='relu'),

    # Couche de sortie : 1 valeur (économie estimée en Ariary)
    layers.Dense(1)

])

# =========================================================
# COMPILATION
# =========================================================

modele.compile(
    optimizer='adam',
    loss='mse',       # Mean Squared Error pour la régression
    metrics=['mae']   # Mean Absolute Error comme indicateur
)

# =========================================================
# RÉSUMÉ
# =========================================================

print("\n===== RÉSUMÉ DU MODÈLE =====")
modele.summary()

# =========================================================
# CALLBACKS
# =========================================================

arret_automatique = EarlyStopping(
    monitor='val_loss',
    patience=30,
    restore_best_weights=True
)

# =========================================================
# ENTRAÎNEMENT
# =========================================================

print("\n===== ENTRAÎNEMENT =====")

historique = modele.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[arret_automatique]
)

print(f"\nArrêt à l'epoch : {len(historique.history['loss'])}")

# =========================================================
# ÉVALUATION
# =========================================================

print("\n===== ÉVALUATION =====")

loss, mae = modele.evaluate(X_test, y_test)

print(f"\nLoss (MSE) : {loss:.2f}")
print(f"MAE        : {mae:,.0f} Ar")

# =========================================================
# VÉRIFICATION VISUELLE
# =========================================================

y_pred = modele.predict(X_test).flatten()

print("\n===== VÉRIFICATION =====")

print(f"Économie réelle moyenne   : {y_test.mean():,.0f} Ar")
print(f"Économie prédite moyenne  : {y_pred.mean():,.0f} Ar")
print(f"MAE                       : {mae:,.0f} Ar")
print(f"Erreur relative           : {(mae / y_test.mean()) * 100:.1f} %")

print("\n--- Exemples réel vs prédit ---")
for i in range(5):
    print(f"Réel : {y_test[i]:>15,.0f} Ar   |   Prédit : {y_pred[i]:>15,.0f} Ar")

# =========================================================
# SAUVEGARDE DU MODÈLE
# =========================================================

modele.save(
    r"D:\PFE\Projet_Recommandation_Materiaux\Modele\modele_recommandation.h5"
)

print("\nModèle sauvegardé : modele_recommandation.h5")

# =========================================================
# SAUVEGARDE SCALER, ENCODEURS, MAPPING
# =========================================================

BASE_MOD = r"D:\PFE\Projet_Recommandation_Materiaux\Modele"

joblib.dump(scaler,
    BASE_MOD + r"\scaler.pkl")

joblib.dump(encodeurs,
    BASE_MOD + r"\encodeurs_cat.pkl")

joblib.dump(mapping_localisation,
    BASE_MOD + r"\mapping_localisation.pkl")

joblib.dump(toutes_features,
    BASE_MOD + r"\liste_features.pkl")

print("Scaler, encodeurs et mappings sauvegardés.")


# =========================================================
# MÉTRIQUES COMPLÉMENTAIRES — FIABILITÉ DU MODÈLE
# =========================================================

from sklearn.metrics import r2_score, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # pas d'affichage écran, sauvegarde directe

y_pred = modele.predict(X_test).flatten()

# --- R² Score (coefficient de détermination) ---
# 1.0 = parfait, > 0.90 = excellent
r2 = r2_score(y_test, y_pred)

# --- MAPE (Mean Absolute Percentage Error) ---
# Erreur relative moyenne en pourcentage
mape = mean_absolute_percentage_error(y_test, y_pred) * 100

# --- RMSE (Root Mean Squared Error) ---
rmse = np.sqrt(((y_test - y_pred) ** 2).mean())

print("\n===== MÉTRIQUES DE FIABILITÉ =====")
print(f"R²   (coefficient de détermination) : {r2:.4f}    → idéal > 0.90")
print(f"MAE  (erreur absolue moyenne)        : {mae:,.0f} Ar")
print(f"RMSE (racine erreur quadratique)     : {rmse:,.0f} Ar")
print(f"MAPE (erreur relative moyenne)       : {mape:.2f} %  → idéal < 10%")

if r2 >= 0.95:
    fiabilite = "Excellent  (R² ≥ 0.95)"
elif r2 >= 0.90:
    fiabilite = "Très bon   (R² ≥ 0.90)"
elif r2 >= 0.80:
    fiabilite = "Bon        (R² ≥ 0.80)"
else:
    fiabilite = "À améliorer (R² < 0.80)"

print(f"\nNiveau de fiabilité : {fiabilite}")

# =========================================================
# GRAPHIQUE 1 : Réel vs Prédit
# =========================================================

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.3, s=10, color='steelblue')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--', linewidth=2, label='Prédiction parfaite')
plt.xlabel("Économie réelle (Ar)")
plt.ylabel("Économie prédite (Ar)")
plt.title(f"Réel vs Prédit — R² = {r2:.4f}")
plt.legend()
plt.tight_layout()
plt.savefig(r"D:\PFE\Projet_Recommandation_Materiaux\Modele\graphique_reel_vs_predit.png", dpi=150)
plt.close()
print("Graphique sauvegardé : graphique_reel_vs_predit.png")

# =========================================================
# GRAPHIQUE 2 : Courbe d'apprentissage (Loss)
# =========================================================

plt.figure(figsize=(8, 5))
plt.plot(historique.history['loss'],     label='Perte entraînement', color='steelblue')
plt.plot(historique.history['val_loss'], label='Perte validation',   color='orange')
plt.xlabel("Epoch")
plt.ylabel("MSE (Loss)")
plt.title("Courbe d'apprentissage")
plt.legend()
plt.tight_layout()
plt.savefig(r"D:\PFE\Projet_Recommandation_Materiaux\Modele\graphique_courbe_apprentissage.png", dpi=150)
plt.close()
print("Graphique sauvegardé : graphique_courbe_apprentissage.png")

# =========================================================
# GRAPHIQUE 3 : Distribution des erreurs
# =========================================================

erreurs = y_pred - y_test

plt.figure(figsize=(8, 5))
plt.hist(erreurs / 1_000_000, bins=60, color='steelblue', edgecolor='white')
plt.axvline(0, color='red', linestyle='--', linewidth=1.5, label='Erreur zéro')
plt.xlabel("Erreur (millions Ar)")
plt.ylabel("Fréquence")
plt.title("Distribution des erreurs de prédiction")
plt.legend()
plt.tight_layout()
plt.savefig(r"D:\PFE\Projet_Recommandation_Materiaux\Modele\graphique_distribution_erreurs.png", dpi=150)
plt.close()
print("Graphique sauvegardé : graphique_distribution_erreurs.png")