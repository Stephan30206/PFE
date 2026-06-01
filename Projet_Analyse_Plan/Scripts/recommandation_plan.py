import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
import joblib
import json
import os

# =========================================================
# PARAMÈTRES
# =========================================================

BASE_DIR = r"D:\PFE\Projet_Analyse_Plan"

# =========================================================
# ÉTAPE 1 — CHARGEMENT DE LA BIBLIOTHÈQUE DE PLANS
# =========================================================

def charger_bibliotheque():

    print("\n===== ÉTAPE 1 : BIBLIOTHÈQUE DE PLANS =====")

    df = pd.read_csv(
        os.path.join(BASE_DIR, r"Donnees\bibliotheque_plans.csv")
    )

    print(f"Plans disponibles : {len(df)}")
    print(df.to_string(index=False))

    return df

# =========================================================
# ÉTAPE 2 — ENTRAÎNEMENT DU MODÈLE KNN
# =========================================================

def entrainer_modele(df):

    print("\n===== ÉTAPE 2 : ENTRAÎNEMENT KNN =====")

    # Features utilisées pour la similarité
    features = [
        'surface',
        'nombre_chambres',
        'nombre_etages',
        'nombre_sdb',
        'presence_garage',
    ]

    # Encodage du type de construction
    encodeur_type = LabelEncoder()
    df['type_encode'] = encodeur_type.fit_transform(df['type_construction'])

    features_completes = features + ['type_encode']

    X = df[features_completes].values
    y = df['id_plan'].values

    # Normalisation
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Modèle KNN
    # K=3 → recommande les 3 plans les plus proches
    modele_knn = KNeighborsClassifier(
        n_neighbors=min(3, len(df)),
        metric='euclidean'
    )

    modele_knn.fit(X_scaled, y)

    print(f"Modèle KNN entraîné sur {len(df)} plans")
    print(f"Features utilisées : {features_completes}")

    # Sauvegarde
    joblib.dump(modele_knn,    os.path.join(BASE_DIR, r"Modele\modele_knn.pkl"))
    joblib.dump(scaler,        os.path.join(BASE_DIR, r"Modele\scaler_knn.pkl"))
    joblib.dump(encodeur_type, os.path.join(BASE_DIR, r"Modele\encodeur_type_plan.pkl"))
    joblib.dump(features_completes, os.path.join(BASE_DIR, r"Modele\features_knn.pkl"))

    print("Modèle sauvegardé.")

    return modele_knn, scaler, encodeur_type, df, features_completes

# =========================================================
# ÉTAPE 3 — RECOMMANDATION DU PLAN
# =========================================================

def recommander_plan(
    surface,
    nombre_chambres,
    nombre_etages,
    nombre_sdb,
    presence_garage,
    type_construction,
    df,
    modele_knn,
    scaler,
    encodeur_type,
    features_completes
):

    print("\n===== ÉTAPE 3 : RECOMMANDATION =====")

    # Encodage du type
    if type_construction in encodeur_type.classes_:
        type_encode = encodeur_type.transform([type_construction])[0]
    else:
        type_encode = 0
        print(f"  Type '{type_construction}' inconnu → type Économique utilisé")

    # Vecteur d'entrée
    entree = np.array([[
        surface,
        nombre_chambres,
        nombre_etages,
        nombre_sdb,
        presence_garage,
        type_encode,
    ]])

    entree_scaled = scaler.transform(entree)

    # Prédiction KNN — obtenir les K voisins les plus proches
    distances, indices = modele_knn.kneighbors(entree_scaled)

    print("\n--- Plans recommandés (du plus au moins similaire) ---")

    resultats = []

    for rang, (idx, dist) in enumerate(zip(indices[0], distances[0])):
        plan = df.iloc[idx]

        # Calcul du taux de correspondance
        # Distance 0 = 100%, distance max → 0%
        dist_max = 10.0
        taux = max(0, round((1 - dist / dist_max) * 100, 1))
        taux = min(taux, 99.9)

        resultats.append({
            "rang"             : rang + 1,
            "id_plan"          : plan['id_plan'],
            "nom_plan"         : plan['nom_plan'],
            "surface"          : plan['surface'],
            "chambres"         : plan['nombre_chambres'],
            "etages"           : plan['nombre_etages'],
            "type"             : plan['type_construction'],
            "taux_correspondance": taux,
            "chemin_image"     : plan.get('chemin_image', 'N/A'),
            "chemin_pdf"       : plan.get('chemin_pdf', 'N/A'),
        })

        print(
            f"\n  #{rang+1} — {plan['id_plan']} : {plan['nom_plan']}"
            f"\n       Surface    : {plan['surface']} m²"
            f"\n       Chambres   : {plan['nombre_chambres']}"
            f"\n       Étages     : {plan['nombre_etages']}"
            f"\n       Type       : {plan['type_construction']}"
            f"\n       Correspondance : {taux} %"
        )

    return resultats

# =========================================================
# ÉTAPE 4 — AFFICHAGE DU MEILLEUR PLAN
# =========================================================

def afficher_meilleur_plan(resultats):

    print("\n===== PLAN RECOMMANDÉ =====")

    meilleur = resultats[0]

    # 🔧 Convertir les types numpy en types Python standards
    for key, value in meilleur.items():
        if hasattr(value, 'item'): 
            meilleur[key] = value.item()
        elif isinstance(value, np.ndarray):
            meilleur[key] = value.tolist()

    print(f"{'─'*48}")
    print(f"  Plan          : {meilleur['id_plan']} — {meilleur['nom_plan']}")
    print(f"  Surface       : {meilleur['surface']} m²")
    print(f"  Chambres      : {meilleur['chambres']}")
    print(f"  Étages        : {meilleur['etages']}")
    print(f"  Type          : {meilleur['type']}")
    print(f"  Correspondance: {meilleur['taux_correspondance']} %")
    print(f"  Image         : {meilleur['chemin_image']}")
    print(f"  PDF           : {meilleur['chemin_pdf']}")
    print(f"{'─'*48}")

    # Sauvegarde JSON pour transmission aux autres modules
    chemin_json = os.path.join(
        BASE_DIR, r"Donnees\plan_recommande.json"
    )
    with open(chemin_json, 'w', encoding='utf-8') as f:
        json.dump(meilleur, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nRésultat sauvegardé : {chemin_json}")
    print("\nCe plan peut maintenant être envoyé à :")
    print("  → IA Prédiction Coût Total")
    print("  → IA Analyse de Plan")
    print("  → Génération de Devis")

    return meilleur

# =========================================================
# PIPELINE PRINCIPAL
# =========================================================

def pipeline_recommandation(
    surface,
    nombre_chambres,
    nombre_etages,
    nombre_sdb,
    presence_garage,
    type_construction,
):

    print("=" * 55)
    print("  RECOMMANDATION DE PLAN — SYSTÈME IA BTP MADAGASCAR")
    print("=" * 55)

    print(f"\n--- Votre demande ---")
    print(f"  Surface         : {surface} m²")
    print(f"  Chambres        : {nombre_chambres}")
    print(f"  Étages          : {nombre_etages}")
    print(f"  Salles de bain  : {nombre_sdb}")
    print(f"  Garage          : {'Oui' if presence_garage else 'Non'}")
    print(f"  Type            : {type_construction}")

    # Charger la bibliothèque
    df = charger_bibliotheque()

    # Entraîner le modèle
    modele_knn, scaler, encodeur_type, df, features = entrainer_modele(df)

    # Recommander
    resultats = recommander_plan(
        surface, nombre_chambres, nombre_etages,
        nombre_sdb, presence_garage, type_construction,
        df, modele_knn, scaler, encodeur_type, features
    )

    # Afficher le meilleur
    meilleur = afficher_meilleur_plan(resultats)

    return meilleur

# =========================================================
# LANCEMENT — MODIFIER CES VALEURS POUR TESTER
# =========================================================

if __name__ == "__main__":

    resultat = pipeline_recommandation(
        surface          = 150,
        nombre_chambres  = 3,
        nombre_etages    = 1,
        nombre_sdb       = 2,
        presence_garage  = 1,
        type_construction= "Villa standard",
    )