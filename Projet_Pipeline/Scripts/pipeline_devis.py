"""
╔══════════════════════════════════════════════════════════════════╗
║   PIPELINE COMPLET — BTP MADAGASCAR                             ║
║                                                                  ║
║   ÉTAPE 1 : Lecture du resultat_analyse.json  (IA 4)            ║
║   ÉTAPE 2 : Prédiction coût total             (IA 1)            ║
║   ÉTAPE 3 : Calcul des quantités métrés                         ║
║   ÉTAPE 4 : Prédiction prix unitaires         (IA 2)            ║
║   ÉTAPE 5 : Génération du devis complet                         ║
╚══════════════════════════════════════════════════════════════════╝

  Modèles utilisés :
    IA 1 → modele_cout_construction.h5   (Projet_Prediction_Cout_Construction)
    IA 2 → modele_prix_materiaux.h5      (Projet_Prediction_Prix_Materiaux)

  ⚠️  COMPATIBILITÉ : ce pipeline est aligné avec entrainement.py v2
      (23 features, 9 encodeurs catégoriels)
"""

import json
import numpy as np
import tensorflow as tf
import joblib
import os
from datetime import datetime

# ═══════════════════════════════════════════════════════════════════
# CHEMINS
# ═══════════════════════════════════════════════════════════════════

BASE_ANALYSE     = r"D:\PFE\Projet_Analyse_Plan\Donnees\plans"
BASE_MODELE_COUT = r"D:\PFE\Projet_Prediction_Cout_Construction\Modele"
BASE_MODELE_PRIX = r"D:\PFE\Projet_Prediction_Prix_Materiaux\Modele"
BASE_DEVIS       = r"D:\PFE\Projet_Devis"
os.makedirs(BASE_DEVIS, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 1 — CHARGEMENT DU RÉSULTAT D'ANALYSE (IA 4)
# ═══════════════════════════════════════════════════════════════════

def charger_analyse(chemin_json: str) -> dict:
    with open(chemin_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"\n[IA 4 — ANALYSE PLAN]")
    print(f"  Surface totale  : {data['surface_totale']} m²")
    print(f"  Chambres        : {data['nombre_chambres']}")
    print(f"  Salles de bain  : {data['nombre_sdb']}")
    return data


# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 2 — IA 1 : PRÉDICTION DU COÛT TOTAL CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════

def charger_modele_cout():
    """
    Charge le modèle IA 1 et TOUS ses encodeurs (9 catégoriels).
    Aligné avec entrainement.py v2 — 23 features.
    """
    dossier = BASE_MODELE_COUT

    modele        = tf.keras.models.load_model(
        os.path.join(dossier, "modele_cout_construction.h5"), compile=False
    )
    scaler        = joblib.load(os.path.join(dossier, "scaler.pkl"))
    liste_features= joblib.load(os.path.join(dossier, "liste_features.pkl"))

    enc_localisation = joblib.load(os.path.join(dossier, "encodeur_localisation.pkl"))
    enc_type         = joblib.load(os.path.join(dossier, "encodeur_type.pkl"))
    enc_qualite      = joblib.load(os.path.join(dossier, "encodeur_qualite.pkl"))
    enc_finition     = joblib.load(os.path.join(dossier, "encodeur_finition.pkl"))
    enc_toiture      = joblib.load(os.path.join(dossier, "encodeur_toiture.pkl"))
    enc_fondation    = joblib.load(os.path.join(dossier, "encodeur_fondation.pkl"))
    enc_sol          = joblib.load(os.path.join(dossier, "encodeur_sol.pkl"))
    enc_carrelage    = joblib.load(os.path.join(dossier, "encodeur_carrelage.pkl"))
    enc_peinture     = joblib.load(os.path.join(dossier, "encodeur_peinture.pkl"))

    encodeurs = {
        "localisation" : enc_localisation,
        "type"         : enc_type,
        "qualite"      : enc_qualite,
        "finition"     : enc_finition,
        "toiture"      : enc_toiture,
        "fondation"    : enc_fondation,
        "sol"          : enc_sol,
        "carrelage"    : enc_carrelage,
        "peinture"     : enc_peinture,
    }

    print("\n[IA 1 — COÛT CONSTRUCTION] Modèle chargé.")
    print(f"  Features attendues ({len(liste_features)}) : {liste_features}")
    return modele, scaler, encodeurs, liste_features


def encode_safe(encodeur, valeur, nom_champ):
    """Encode une valeur catégorielle avec fallback sur la classe 0."""
    if valeur in encodeur.classes_:
        return int(encodeur.transform([valeur])[0])
    fallback = encodeur.classes_[0]
    print(f"  [!] '{valeur}' inconnu pour '{nom_champ}' → fallback '{fallback}'")
    return 0


def predire_cout_total(
    analyse          : dict,
    modele_cout_pack : tuple,
    # ── Paramètres projet ──────────────────────────────────────────
    type_construction : str = "Villa simple",
    localisation      : str = "Antananarivo",
    qualite_materiaux : str = "Standard",
    niveau_finition   : str = "Standard",
    type_toiture      : str = "Tôle ondulée",
    type_fondation    : str = "Semelle filante béton armé",
    type_sol          : str = "Rocheux",
    type_carrelage    : str = "Carrelage économique",
    type_peinture     : str = "Peinture acrylique",
    # ── Paramètres numériques ──────────────────────────────────────
    surface_terrain        : float = None,   # si None → 2× surface_m2
    nombre_etages          : int   = 1,
    presence_garage        : int   = 0,      # 0 ou 1
    presence_balcon        : int   = 0,      # 0 ou 1
    systeme_solaire        : int   = 0,      # 0 ou 1
    distance_centre        : float = 5000.0, # en mètres
    annee_construction     : int   = 2025,
    annee_projet           : int   = 2026,
    cout_main_oeuvre       : float = None,   # si None → 20% du coût estimé médian
    duree_construction     : int   = 8,      # en mois
    inflation_materiaux    : float = 0.078,  # 7.8%
) -> float:

    modele, scaler, encodeurs, liste_features = modele_cout_pack

    surface_m2 = float(analyse["surface_totale"])
    nb_chambres = int(analyse.get("nombre_chambres", 2))
    nb_sdb      = int(analyse.get("nombre_sdb", 1))

    # Valeurs par défaut intelligentes
    if surface_terrain is None:
        surface_terrain = surface_m2 * 2.0
    if cout_main_oeuvre is None:
        cout_main_oeuvre = surface_m2 * 500_000  # ~500k Ar/m² de MO

    # Dictionnaire complet des 23 features (mêmes noms que liste_features)
    valeurs = {
        # ── Numériques ──
        "surface_m2"            : surface_m2,
        "surface_terrain"       : surface_terrain,
        "nombre_chambres"       : nb_chambres,
        "nombre_salle_bain"     : nb_sdb,
        "presence_garage"       : presence_garage,
        "nombre_etages"         : nombre_etages,
        "distance_centre"       : distance_centre,
        "annee_construction"    : annee_construction,
        "annee_projet"          : annee_projet,
        "cout_main_oeuvre"      : cout_main_oeuvre,
        "duree_construction"    : duree_construction,
        "presence_balcon"       : presence_balcon,
        "systeme_solaire"       : systeme_solaire,
        "inflation_materiaux"   : inflation_materiaux,
        # ── Catégorielles encodées ──
        "localisation_encode"   : encode_safe(encodeurs["localisation"], localisation,      "localisation"),
        "type_encode"           : encode_safe(encodeurs["type"],         type_construction, "type_construction"),
        "qualite_encode"        : encode_safe(encodeurs["qualite"],      qualite_materiaux, "qualite_materiaux"),
        "finition_encode"       : encode_safe(encodeurs["finition"],     niveau_finition,   "niveau_finition"),
        "toiture_encode"        : encode_safe(encodeurs["toiture"],      type_toiture,      "type_toiture"),
        "fondation_encode"      : encode_safe(encodeurs["fondation"],    type_fondation,    "type_fondation"),
        "sol_encode"            : encode_safe(encodeurs["sol"],          type_sol,          "type_sol"),
        "carrelage_encode"      : encode_safe(encodeurs["carrelage"],    type_carrelage,    "type_carrelage"),
        "peinture_encode"       : encode_safe(encodeurs["peinture"],     type_peinture,     "type_peinture"),
    }

    # Construction du vecteur dans l'ordre exact de liste_features
    entree        = np.array([[valeurs[f] for f in liste_features]], dtype=float)
    entree_scaled = scaler.transform(entree)
    prediction    = modele.predict(entree_scaled, verbose=0)
    cout_total    = float(prediction[0][0])

    print(f"\n[IA 1 — RÉSULTAT]")
    print(f"  Surface m²        : {surface_m2} m²")
    print(f"  Type construction : {type_construction}")
    print(f"  Localisation      : {localisation}")
    print(f"  Qualité matériaux : {qualite_materiaux}")
    print(f"  Niveau finition   : {niveau_finition}")
    print(f"  Type toiture      : {type_toiture}")
    print(f"  Type fondation    : {type_fondation}")
    print(f"  Nombre d'étages   : {nombre_etages}")
    print(f"  ─────────────────────────────────────")
    print(f"  Coût total estimé : {cout_total:,.0f} Ar")
    print(f"  Coût / m²         : {cout_total / max(surface_m2, 1):,.0f} Ar/m²")
    return cout_total


# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 3 — CALCUL DES QUANTITÉS (métrés automatiques)
# ═══════════════════════════════════════════════════════════════════

RATIOS_PAR_M2 = {
    "Ciment CEM I"       : {"quantite": 7.0,   "unite": "sac 50kg", "categorie": "Gros œuvre"},
    "Gravier 15/25"      : {"quantite": 0.08,  "unite": "m³",       "categorie": "Gros œuvre"},
    "Sable rivière"      : {"quantite": 0.06,  "unite": "m³",       "categorie": "Gros œuvre"},
    "Parpaing creux"     : {"quantite": 12.5,  "unite": "unité",    "categorie": "Gros œuvre"},
    "Fer à béton 10mm"   : {"quantite": 2.8,   "unite": "kg",       "categorie": "Gros œuvre"},
    "Fer à béton 8mm"    : {"quantite": 1.2,   "unite": "kg",       "categorie": "Gros œuvre"},
    "Tôle ondulée 6m"    : {"quantite": 0.19,  "unite": "feuille",  "categorie": "Charpente"},
    "Bois de charpente"  : {"quantite": 0.012, "unite": "m³",       "categorie": "Charpente"},
    "Carrelage standard" : {"quantite": 1.1,   "unite": "m²",       "categorie": "Revêtement"},
    "Colle carrelage"    : {"quantite": 3.5,   "unite": "kg",       "categorie": "Revêtement"},
    "Enduit de façade"   : {"quantite": 0.6,   "unite": "kg",       "categorie": "Finitions"},
    "Peinture intérieure": {"quantite": 0.25,  "unite": "litre",    "categorie": "Finitions"},
    "Peinture extérieure": {"quantite": 0.15,  "unite": "litre",    "categorie": "Finitions"},
    "Plâtre en sac"      : {"quantite": 0.4,   "unite": "kg",       "categorie": "Finitions"},
    "Câble électrique"   : {"quantite": 0.8,   "unite": "mètre",    "categorie": "Électricité"},
    "PVC Ø110 (6m)"      : {"quantite": 0.05,  "unite": "tube",     "categorie": "Plomberie"},
}

RATIOS_PAR_PIECE = {
    "chambre": {
        "Porte en bois"     : {"quantite": 1.0, "unite": "unité", "categorie": "Menuiserie"},
        "Fenêtre aluminium" : {"quantite": 1.5, "unite": "unité", "categorie": "Menuiserie"},
    },
    "sdb": {
        "Robinet standard"  : {"quantite": 2.0, "unite": "unité", "categorie": "Plomberie"},
        "Carrelage premium" : {"quantite": 1.1, "unite": "m²",    "categorie": "Revêtement"},
        "Porte en bois"     : {"quantite": 1.0, "unite": "unité", "categorie": "Menuiserie"},
    },
}

def calculer_quantites(analyse: dict) -> list:
    S = analyse["surface_totale"]
    commandes = []

    for materiau, infos in RATIOS_PAR_M2.items():
        commandes.append({
            "materiau"  : materiau,
            "quantite"  : round(S * infos["quantite"], 2),
            "unite"     : infos["unite"],
            "categorie" : infos["categorie"],
        })

    types_pieces = {
        "chambre" : analyse.get("nombre_chambres", 0),
        "sdb"     : analyse.get("nombre_sdb", 0),
    }
    for type_piece, nb in types_pieces.items():
        if nb > 0 and type_piece in RATIOS_PAR_PIECE:
            for materiau, infos in RATIOS_PAR_PIECE[type_piece].items():
                qte      = round(nb * infos["quantite"], 2)
                existant = next((c for c in commandes if c["materiau"] == materiau), None)
                if existant:
                    existant["quantite"] = round(existant["quantite"] + qte, 2)
                else:
                    commandes.append({
                        "materiau"  : materiau,
                        "quantite"  : qte,
                        "unite"     : infos["unite"],
                        "categorie" : infos["categorie"],
                    })

    print(f"\n[MÉTRÉS] {len(commandes)} matériaux — surface : {S} m²")
    return commandes


# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 4 — IA 2 : PRÉDICTION DES PRIX UNITAIRES MATÉRIAUX
# ═══════════════════════════════════════════════════════════════════

# Prix de référence réels 2025 (Ariary, marché local Antananarivo)
# Fer à béton : ~590 USD/tonne × 4 187 Ar/USD = ~2 470 Ar/kg
# + marge revendeur 30% + transport = ~3 200 Ar/kg
REFERENCE_PRIX_2025 = {
    "Acier galvanisé"    :     57_177,
    "Bois de charpente"  :    900_000,
    "Bois de coffrage"   :    500_000,
    "Brique rouge"       :        600,
    "Carrelage premium"  :    120_000,
    "Carrelage standard" :     42_000,
    "Ciment CEM I"       :     55_000,   # ~55 000 Ar/sac 50kg
    "Ciment CEM II"      :     45_000,
    "Colle carrelage"    :     26_000,
    "Câble électrique"   :     11_000,   # Ar/m
    "Enduit de façade"   :     34_000,
    "Fenêtre aluminium"  :  1_550_000,
    "Fer à béton 10mm"   :      3_200,   # Ar/kg  (≈590$/t × 4187 Ar + 30% marge)
    "Fer à béton 12mm"   :      3_300,
    "Fer à béton 8mm"    :      3_000,
    "Gravier 15/25"      :    220_000,   # Ar/m³
    "Gravier 5/15"       :    200_000,
    "PVC Ø110 (6m)"      :     90_000,
    "Parpaing creux"     :      1_800,   # Ar/unité
    "Peinture extérieure":    105_000,
    "Peinture glycéro"   :    135_000,
    "Peinture intérieure":     83_000,
    "Plâtre en sac"      :     31_000,
    "Porte en bois"      :    680_000,
    "Robinet standard"   :     68_000,
    "Sable de mer"       :     68_000,
    "Sable rivière"      :    100_000,   # Ar/m³
    "Tuile béton"        :      5_500,
    "Tôle ondulée 3m"    :    128_000,
    "Tôle ondulée 6m"    :    230_000,
}

def charger_modele_prix():
    modele        = tf.keras.models.load_model(
        os.path.join(BASE_MODELE_PRIX, "modele_prix_materiaux.h5"), compile=False
    )
    scaler_X      = joblib.load(os.path.join(BASE_MODELE_PRIX, "scaler_X.pkl"))
    enc_materiau  = joblib.load(os.path.join(BASE_MODELE_PRIX, "encodeur_materiau.pkl"))
    enc_region    = joblib.load(os.path.join(BASE_MODELE_PRIX, "encodeur_region.pkl"))
    enc_categorie = joblib.load(os.path.join(BASE_MODELE_PRIX, "encodeur_categorie.pkl"))
    print("\n[IA 2 — PRIX MATÉRIAUX] Modèle chargé.")
    return modele, scaler_X, enc_materiau, enc_region, enc_categorie


def predire_prix_unitaire(
    materiau, categorie,
    modele, scaler_X,
    enc_materiau, enc_region, enc_categorie,
    region="Antananarivo",
    annee=2026, mois=6,
    inflation=7.8, tendance=0.085,
    choc=0.0, saison=1
):
    if materiau not in enc_materiau.classes_:
        return None
    if categorie not in enc_categorie.classes_:
        return None

    ref       = REFERENCE_PRIX_2025.get(materiau, 50_000)
    prix_m3   = int(ref * (1 + tendance) ** (10/12))
    prix_m2   = int(ref * (1 + tendance) ** (11/12))
    prix_m1   = int(ref * (1 + tendance) ** (12/12))
    prix_base = int(ref / ((1 + tendance) ** 14))
    var_mens  = round((prix_m1 - prix_m2) / max(prix_m2, 1) * 100, 2)

    entree = np.array([[
        annee, mois, saison, inflation, tendance,
        var_mens, choc,
        prix_m1, prix_m2, prix_m3, prix_base,
        enc_materiau.transform([materiau])[0],
        enc_region.transform([region])[0],
        enc_categorie.transform([categorie])[0],
    ]])
    prediction = modele.predict(scaler_X.transform(entree), verbose=0)
    return float(prediction[0][0])


# ═══════════════════════════════════════════════════════════════════
# ÉTAPE 5 — GÉNÉRATION DU DEVIS COMPLET
# ═══════════════════════════════════════════════════════════════════

def generer_devis(
    analyse         : dict,
    commandes       : list,
    cout_ia1        : float,
    modele_prix_pack: tuple
) -> dict:
    modele, scaler_X, enc_mat, enc_reg, enc_cat = modele_prix_pack
    lignes_devis    = []
    total_materiaux = 0

    print(f"\n{'─'*72}")
    print(f"  {'Matériau':<25} {'Qté':>8} {'Unité':<12} {'P.U (Ar)':>12} {'Total (Ar)':>14}")
    print(f"{'─'*72}")

    for cmd in commandes:
        mat  = cmd["materiau"]
        qte  = cmd["quantite"]
        cat  = cmd["categorie"]
        unit = cmd["unite"]

        prix_u = predire_prix_unitaire(
            mat, cat, modele, scaler_X, enc_mat, enc_reg, enc_cat
        )
        if prix_u is None or prix_u <= 0:
            prix_u = REFERENCE_PRIX_2025.get(mat, 0)
            source = "ref_2025"
        else:
            source = "IA_2"

        total_ligne      = prix_u * qte
        total_materiaux += total_ligne

        lignes_devis.append({
            "materiau"         : mat,
            "categorie"        : cat,
            "quantite"         : qte,
            "unite"            : unit,
            "prix_unitaire_ar" : round(prix_u),
            "total_ar"         : round(total_ligne),
            "source_prix"      : source,
        })
        print(f"  {mat:<25} {qte:>8.2f} {unit:<12} {prix_u:>12,.0f} {total_ligne:>14,.0f}")

    print(f"{'─'*72}")
    print(f"  {'SOUS-TOTAL MATÉRIAUX':<49} {total_materiaux:>14,.0f} Ar")
    print(f"{'─'*72}")

    mo         = total_materiaux * 0.15
    imprevus   = total_materiaux * 0.10
    cout_devis = total_materiaux + mo + imprevus

    print(f"  Main d'œuvre (15%)         : {mo:>14,.0f} Ar")
    print(f"  Imprévus   (10%)           : {imprevus:>14,.0f} Ar")
    print(f"{'─'*72}")
    print(f"  COÛT DEVIS (mat. + MO)     : {cout_devis:>14,.0f} Ar")
    print(f"{'─'*72}")

    ecart    = cout_ia1 - cout_devis
    ecart_pc = (ecart / max(cout_ia1, 1)) * 100
    print(f"\n  ┌─ COMPARAISON ──────────────────────────────────────────┐")
    print(f"  │  Coût estimé  IA 1  : {cout_ia1:>14,.0f} Ar               │")
    print(f"  │  Coût devis mat+MO  : {cout_devis:>14,.0f} Ar               │")
    print(f"  │  Écart              : {ecart:>+14,.0f} Ar  ({ecart_pc:+.1f}%)      │")
    print(f"  └────────────────────────────────────────────────────────┘")

    surface = analyse["surface_totale"]
    return {
        "date_devis"                  : datetime.now().strftime("%Y-%m-%d %H:%M"),
        "surface_m2"                  : surface,
        "region"                      : LOCALISATION,
        "periode_prix"                : "06/2026",
        "lignes"                      : lignes_devis,
        "sous_total_materiaux_ar"     : round(total_materiaux),
        "main_oeuvre_ar"              : round(mo),
        "imprevus_ar"                 : round(imprevus),
        "cout_devis_ar"               : round(cout_devis),
        "cout_ia1_ar"                 : round(cout_ia1),
        "ecart_ia1_vs_devis_ar"       : round(ecart),
        "ecart_ia1_vs_devis_pct"      : round(ecart_pc, 1),
        "cout_par_m2_devis_ar"        : round(cout_devis / max(surface, 1)),
        "cout_par_m2_ia1_ar"          : round(cout_ia1   / max(surface, 1)),
    }


def sauvegarder_devis(devis: dict, chemin: str):
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(devis, f, ensure_ascii=False, indent=2)
    print(f"\n[SAUVEGARDE] → {chemin}")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("\n" + "="*65)
    print("   PIPELINE BTP MADAGASCAR — PLAN → DEVIS")
    print("   IA 4 → IA 1 → métrés → IA 2 → devis final")
    print("="*65)

    # ══════════════════════════════════════════════════════════════
    # PARAMÈTRES PROJET — À ADAPTER SELON LE CLIENT
    # ══════════════════════════════════════════════════════════════
    TYPE_CONSTRUCTION  = "Villa simple"             # voir enc_type.classes_
    LOCALISATION       = "Antaninarenina"             # voir enc_localisation.classes_
    QUALITE_MATERIAUX  = "Standard"                 # Basique / Standard / Premium
    NIVEAU_FINITION    = "Standard"                 # Économique / Standard / Haut de gamme
    TYPE_TOITURE       = "Tôle ondulée"
    TYPE_FONDATION     = "Semelle filante béton armé"
    TYPE_SOL           = "Rocheux"
    TYPE_CARRELAGE     = "Carrelage économique"
    TYPE_PEINTURE      = "Peinture acrylique"

    NOMBRE_ETAGES      = 1
    PRESENCE_GARAGE    = 0
    PRESENCE_BALCON    = 0
    SYSTEME_SOLAIRE    = 0
    DISTANCE_CENTRE    = 5000.0   # mètres
    ANNEE_CONSTRUCTION = 2025
    ANNEE_PROJET       = 2026
    DUREE_CONSTRUCTION = 8        # mois
    INFLATION          = 0.078    # 7.8%
    COUT_MAIN_OEUVRE   = 18_000_000  # Ar (si None → 20% du coût estimé médian)
    # ══════════════════════════════════════════════════════════════

    # Étape 1 — Analyse plan (IA 4)
    analyse = charger_analyse(os.path.join(BASE_ANALYSE, "resultat_analyse.json"))

    # Étape 2 — Coût total (IA 1)
    modele_cout_pack = charger_modele_cout()
    cout_ia1 = predire_cout_total(
        analyse          = analyse,
        modele_cout_pack = modele_cout_pack,
        type_construction    = TYPE_CONSTRUCTION,
        localisation         = LOCALISATION,
        qualite_materiaux    = QUALITE_MATERIAUX,
        niveau_finition      = NIVEAU_FINITION,
        type_toiture         = TYPE_TOITURE,
        type_fondation       = TYPE_FONDATION,
        type_sol             = TYPE_SOL,
        type_carrelage       = TYPE_CARRELAGE,
        type_peinture        = TYPE_PEINTURE,
        nombre_etages        = NOMBRE_ETAGES,
        presence_garage      = PRESENCE_GARAGE,
        presence_balcon      = PRESENCE_BALCON,
        systeme_solaire      = SYSTEME_SOLAIRE,
        distance_centre      = DISTANCE_CENTRE,
        annee_construction   = ANNEE_CONSTRUCTION,
        annee_projet         = ANNEE_PROJET,
        duree_construction   = DUREE_CONSTRUCTION,
        inflation_materiaux  = INFLATION,
        cout_main_oeuvre     = COUT_MAIN_OEUVRE,
    )

    # Étape 3 — Métrés
    commandes = calculer_quantites(analyse)

    # Étape 4 — Prix matériaux (IA 2)
    modele_prix_pack = charger_modele_prix()

    # Étape 5 — Devis
    print("\n" + "="*65)
    print("   DEVIS ESTIMATIF — DÉTAIL MATÉRIAUX")
    print("="*65)
    devis = generer_devis(analyse, commandes, cout_ia1, modele_prix_pack)

    print(f"\n  Surface bâtie    : {devis['surface_m2']} m²")
    print(f"  Coût/m² (devis)  : {devis['cout_par_m2_devis_ar']:,.0f} Ar/m²")
    print(f"  Coût/m² (IA 1)   : {devis['cout_par_m2_ia1_ar']:,.0f} Ar/m²")

    sauvegarder_devis(devis, os.path.join(BASE_DEVIS, "devis_complet.json"))

    print("\n" + "="*65)
    print("   PIPELINE TERMINÉ  →  devis_complet.json prêt")
    print("="*65)

    # ── Diagnostic encodeurs (utile après réentraînement) ──────────
    print("\n[DIAGNOSTIC ENCODEURS IA 1]")
    _, _, encodeurs, _ = modele_cout_pack
    for nom, enc in encodeurs.items():
        print(f"  {nom:<15} : {list(enc.classes_)}")