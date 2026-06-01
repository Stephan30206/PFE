import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

# =========================================================
# PARAMÈTRES
# =========================================================

EPOCHS     = 300   # Nombre maximum d'itérations
BATCH_SIZE = 64    # Nombre d'exemples traités en une seule fois
TEST_SIZE  = 0.2   # 20% des données pour le test
N_LAGS     = 3     # Nombre de mois précédents utilisés comme features

# =========================================================
# CHARGEMENT DES DONNÉES
# =========================================================

df = pd.read_csv(
    r"D:\PFE\Projet_Prediction_Prix_Materiaux\Donnees\dataset_prix_materiaux_madagascar.csv"
)

df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['materiau', 'region', 'date']).reset_index(drop=True)

print("\n===== APERÇU DES DONNÉES =====")
print(df.head())
print(f"\nNombre d'exemples   : {len(df)}")
print(f"Matériaux uniques   : {df['materiau'].nunique()}")
print(f"Régions uniques     : {df['region'].nunique()}")
print(f"Période             : {df['date'].min()} → {df['date'].max()}")

# =========================================================
# CRÉATION DES LAGS (prix des mois précédents)
# =========================================================

for lag in range(1, N_LAGS + 1):
    df[f'prix_lag_{lag}'] = df.groupby(
        ['materiau', 'region']
    )['prix'].shift(lag)

df = df.dropna().reset_index(drop=True)
print(f"Nombre d'exemples après création des lags : {len(df)}")

# =========================================================
# ENCODAGE DES VARIABLES CATÉGORIELLES
# =========================================================

encodeur_materiau  = LabelEncoder()
encodeur_region    = LabelEncoder()
encodeur_categorie = LabelEncoder()

df['materiau_encode']  = encodeur_materiau.fit_transform(df['materiau'])
df['region_encode']    = encodeur_region.fit_transform(df['region'])
df['categorie_encode'] = encodeur_categorie.fit_transform(df['categorie'])

# =========================================================
# SÉPARATION ENTRÉES / SORTIE
# =========================================================

features = [
    'annee',
    'mois',
    'saison_travaux',
    'inflation_officielle',
    'tendance',
    'variation_mensuelle',
    'choc_economique',
    'prix_lag_1',
    'prix_lag_2',
    'prix_lag_3',
    'prix_base_2010',
    'materiau_encode',
    'region_encode',
    'categorie_encode',
]

X = df[features].values
y = df['prix'].values

print(f"\nNombre de features : {len(features)}")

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

scaler_X = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
X_test  = scaler_X.transform(X_test)

# Pas de scaler sur y → MAE directement en Ariary
# =========================================================
# MODÈLE : MLP (Perceptron Multicouche)
# =========================================================

modele = tf.keras.Sequential([

    layers.Dense(
        128,
        activation='relu',
        input_shape=(len(features),)
    ),

    layers.Dense(64, activation='relu'),
    layers.Dense(32, activation='relu'),
    layers.Dense(16, activation='relu'),

    layers.Dense(1)

])

# =========================================================
# COMPILATION
# =========================================================

modele.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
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
    patience=20,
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

mae_reel    = np.mean(np.abs(y_test - y_pred))
erreur_pct  = (mae_reel / y_test.mean()) * 100

print("\n===== VÉRIFICATION =====")
print(f"Prix réel moyen     : {y_test.mean():,.0f} Ar")
print(f"Prix prédit moyen   : {y_pred.mean():,.0f} Ar")
print(f"MAE                 : {mae_reel:,.0f} Ar")
print(f"Erreur relative     : {erreur_pct:.1f} %")

print("\n--- Exemples réel vs prédit ---")
for i in range(5):
    mat = df.iloc[i]['materiau']
    print(
        f"{mat:<25} | "
        f"Réel : {y_test[i]:>12,.0f} Ar  | "
        f"Prédit : {y_pred[i]:>12,.0f} Ar"
    )

# =========================================================
# TABLEAU PRIX RÉELS 2024 — référence pour prediction.py
# =========================================================

print("\n===== PRIX RÉELS 2024 — RÉFÉRENCE POUR TESTS =====")
print("(Utiliser ces valeurs comme PRIX_MOIS_1/2/3 dans prediction.py)\n")

ref = df[df['annee'] == 2024].groupby(
    ['materiau', 'region']
)['prix'].mean().reset_index()
ref['prix'] = ref['prix'].astype(int)

# Afficher seulement Antananarivo
ref_tana = ref[ref['region'] == 'Antananarivo'][['materiau','prix']]
ref_tana.columns = ['Matériau', 'Prix moyen 2024 (Ar)']
print(ref_tana.to_string(index=False))

# =========================================================
# SAUVEGARDE DU MODÈLE
# =========================================================

modele.save(
    r"D:\PFE\Projet_Prediction_Prix_Materiaux\Modele\modele_prix_materiaux.h5"
)

print("\nModèle sauvegardé : modele_prix_materiaux.h5")

# =========================================================
# SAUVEGARDE SCALERS ET ENCODEURS
# =========================================================

BASE_MOD = r"D:\PFE\Projet_Prediction_Prix_Materiaux\Modele"

joblib.dump(scaler_X,
    BASE_MOD + r"\scaler_X.pkl")

joblib.dump(encodeur_materiau,
    BASE_MOD + r"\encodeur_materiau.pkl")

joblib.dump(encodeur_region,
    BASE_MOD + r"\encodeur_region.pkl")

joblib.dump(encodeur_categorie,
    BASE_MOD + r"\encodeur_categorie.pkl")

joblib.dump(features,
    BASE_MOD + r"\liste_features.pkl")

print("Scalers et encodeurs sauvegardés.")