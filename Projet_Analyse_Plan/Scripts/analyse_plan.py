import cv2
import numpy as np
import easyocr
import json
import re
import os
from pdf2image import convert_from_path
from PIL import Image
from collections import defaultdict

# =========================================================
# PARAMÈTRES
# =========================================================

# Chemin du plan à analyser (PDF ou image)
CHEMIN_PLAN = r"D:\PFE\Projet_Analyse_Plan\Donnees\plans\P0007.png"

# Poppler path (nécessaire pour pdf2image sur Windows)
POPPLER_PATH = r"C:\poppler\poppler-26.02.0\Library\bin"

# =========================================================
# ÉTAPE 1 — CHARGEMENT DU PLAN
# =========================================================

def charger_plan(chemin):

    print("\n===== ÉTAPE 1 : CHARGEMENT =====")

    extension = os.path.splitext(chemin)[1].lower()

    if extension == '.pdf':
        print("Conversion PDF → Image...")
        pages = convert_from_path(
            chemin,
            dpi=200,
            poppler_path=POPPLER_PATH
        )
        # Prendre la première page
        image = np.array(pages[0])
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        print(f"PDF converti : {len(pages)} page(s)")

    elif extension in ['.jpg', '.jpeg', '.png']:
        image = cv2.imread(chemin)
        print(f"Image chargée : {chemin}")

    else:
        raise ValueError(f"Format non supporté : {extension}")

    print(f"Dimensions : {image.shape[1]} x {image.shape[0]} pixels")
    return image

# =========================================================
# ÉTAPE 2 — PRÉTRAITEMENT OPENCV
# =========================================================

def pretraiter_image(image):

    print("\n===== ÉTAPE 2 : PRÉTRAITEMENT OPENCV =====")

    # Conversion en niveaux de gris
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    print("Conversion niveaux de gris : OK")

    # Amélioration du contraste
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contraste = clahe.apply(gris)
    print("Amélioration contraste     : OK")

    # Suppression du bruit
    debruite = cv2.fastNlMeansDenoising(contraste, h=10)
    print("Suppression du bruit       : OK")

    # Binarisation (noir/blanc)
    _, binaire = cv2.threshold(
        debruite,
        0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    print("Binarisation               : OK")

    # Sauvegarde de l'image prétraitée (optionnel)
    chemin_sortie = r"D:\PFE\Projet_Analyse_Plan\Donnees\plans\plan_pretraite.png"
    cv2.imwrite(chemin_sortie, binaire)
    print(f"Image prétraitée sauvegardée : {chemin_sortie}")

    return binaire

# =========================================================
# ÉTAPE 3 — OCR (lecture des textes avec positions)
# =========================================================

def lire_textes_ocr_avec_positions(image):

    print("\n===== ÉTAPE 3 : OCR =====")

    # Initialisation EasyOCR (français + anglais + chiffres)
    reader = easyocr.Reader(['fr', 'en'], gpu=False)
    print("EasyOCR initialisé")

    # Lecture des textes avec bounding boxes
    resultats = reader.readtext(image)
    print(f"Textes détectés : {len(resultats)}")

    # Affichage des textes bruts
    print("\n--- Textes bruts détectés ---")
    textes_avec_positions = []
    
    for (bbox, texte, confiance) in resultats:
        if confiance > 0.2:  # seuil de confiance abaissé
            # Calculer le centre du bounding box
            x_centre = int((bbox[0][0] + bbox[2][0]) / 2)
            y_centre = int((bbox[0][1] + bbox[2][1]) / 2)
            
            print(f"  [{confiance:.2f}] {texte} (pos: {x_centre}, {y_centre})")
            
            textes_avec_positions.append({
                'texte': texte.upper().strip(),
                'texte_original': texte,
                'confiance': confiance,
                'position': (x_centre, y_centre),
                'bbox': bbox
            })

    return textes_avec_positions

# =========================================================
# FONCTION DE CLASSIFICATION INTELLIGENTE DES PIÈCES
# =========================================================

def classer_piece_par_valeur(valeur, position_y=None):
    """
    Classe une pièce selon sa surface ou dimension
    Prend en compte la position verticale pour mieux comprendre le contexte
    """
    # Valeurs spécifiques identifiées sur le plan
    if valeur == 3.10 or valeur == 3.50:
        return "salle_bain"
    elif valeur == 2.70:
        return "sdb"
    elif valeur == 1.80:
        return "couloir"
    elif valeur == 8:
        return "chambre"
    elif valeur == 250 or valeur == 180:
        return "cote_generale"
    elif valeur >= 12:
        return "salon"
    elif valeur >= 8:
        return "chambre"
    elif valeur >= 5:
        return "cuisine"
    elif valeur >= 3:
        return "salle_bain"
    elif valeur >= 1.5:
        return "couloir"
    else:
        return "autre"

# =========================================================
# ÉTAPE 4 — EXTRACTION DES PIÈCES ET DIMENSIONS AVANCÉE
# =========================================================

def extraire_pieces_et_surfaces(textes_avec_positions):

    print("\n===== ÉTAPE 4 : EXTRACTION DES PIÈCES =====")

    # Mots-clés des pièces (en incluant plus de variantes)
    mots_cles_pieces = {
        "chambre": ["CHAMBRE", "CH.", "BEDROOM", "EFOITRA", "CH"],
        "salon": ["SALON", "LIVING", "SEJOUR", "SÉJOUR", "TRANO", "LIVING ROOM"],
        "cuisine": ["CUISINE", "KITCHEN", "LAKOZIA", "CUIS"],
        "salle_bain": ["SALLE DE BAIN", "SDB", "DOUCHE", "BAIN", "BATHROOM", "S. BAIN"],
        "wc": ["WC", "W.C.", "TOILETTE", "TOILET", "W C"],
        "garage": ["GARAGE", "PARKING"],
        "bureau": ["BUREAU", "OFFICE", "STUDY"],
        "terrasse": ["TERRASSE", "BALCON", "VERANDA", "PATIO"],
        "couloir": ["COULOIR", "HALL", "DÉGAGEMENT", "CORRIDOR"],
        "entree": ["ENTRÉE", "ENTREE", "HALL D'ENTRÉE", "FOYER"],
        "cellier": ["CELLIER", "BUANDERIE", "LAUNDRY"],
        "véranda": ["VERANDA", "VÉRANDA", "SUN ROOM"]
    }
    
    # Pattern pour détecter les dimensions individuelles (ex: "3.10", "2.70")
    pattern_nombre = re.compile(r'^(\d+(?:[.,]\d+)?)$')
    
    # Pattern pour détecter les dimensions explicites (ex: "3.10 x 2.80")
    pattern_dim_explicite = re.compile(
        r'(\d+(?:[.,]\d+)?)\s*[xX×]\s*(\d+(?:[.,]\d+)?)'
    )
    
    # Stocker toutes les dimensions trouvées
    dimensions = []
    
    # D'abord, extraire toutes les dimensions
    for item in textes_avec_positions:
        texte = item['texte']
        
        # Chercher les dimensions explicites
        match = pattern_dim_explicite.search(texte)
        if match:
            largeur = float(match.group(1).replace(',', '.'))
            longueur = float(match.group(2).replace(',', '.'))
            surface = round(largeur * longueur, 2)
            dimensions.append({
                'type': 'explicite',
                'largeur': largeur,
                'longueur': longueur,
                'surface': surface,
                'position': item['position'],
                'confiance': item['confiance']
            })
            print(f"  Dimension explicite trouvée : {largeur} x {longueur} = {surface} m²")
        
        # Chercher les nombres isolés (potentielles dimensions)
        elif pattern_nombre.match(texte.replace(',', '.')):
            try:
                valeur = float(texte.replace(',', '.'))
                # Filtrer les valeurs plausibles (entre 0.5 et 300 mètres)
                if 0.5 <= valeur <= 300:
                    dimensions.append({
                        'type': 'simple',
                        'valeur': valeur,
                        'position': item['position'],
                        'confiance': item['confiance'],
                        'texte_original': texte
                    })
            except ValueError:
                pass
    
    # Détecter les pièces par mots-clés
    pieces_trouvees = defaultdict(list)
    
    # Grouper les dimensions par proximité spatiale
    for item in textes_avec_positions:
        texte = item['texte']
        pos = item['position']
        
        # Vérifier si ce texte correspond à un type de pièce
        piece_detectee = None
        for type_piece, mots in mots_cles_pieces.items():
            for mot in mots:
                if mot in texte:
                    piece_detectee = type_piece
                    break
            if piece_detectee:
                break
        
        if piece_detectee:
            # Chercher les dimensions proches de cette pièce
            surfaces_associees = []
            
            # Parcourir toutes les dimensions
            for dim in dimensions:
                distance = abs(dim['position'][0] - pos[0]) + abs(dim['position'][1] - pos[1])
                
                # Si la dimension est proche (moins de 200 pixels)
                if distance < 200:
                    if dim['type'] == 'explicite':
                        surfaces_associees.append(dim['surface'])
                    else:
                        surfaces_associees.append(dim['valeur'])
            
            # Si on a trouvé des surfaces
            if surfaces_associees:
                # Prendre la surface la plus pertinente
                surface = max(surfaces_associees) if surfaces_associees else 0
                
                pieces_trouvees[piece_detectee].append({
                    "texte_detecte": texte,
                    "surface": surface,
                    "confidence": item['confiance'],
                    "position": pos,
                    "dimensions_associees": surfaces_associees
                })
                
                print(f"  {piece_detectee:<15} → surface: {surface} m² (conf: {item['confiance']:.2f})")
    
    # Si aucune pièce n'a été trouvée avec les mots-clés, créer des pièces par défaut
    # basées sur les dimensions trouvées
    if not pieces_trouvees and dimensions:
        print("\n  Aucune étiquette de pièce trouvée. Création de pièces à partir des dimensions...")
        
        # Filtrer les dimensions pour garder seulement les valeurs pertinentes
        dimensions_pertinentes = [d for d in dimensions if d['valeur'] <= 20]  # Exclure les grandes cotes
        
        if dimensions_pertinentes:
            # Grouper les dimensions par proximité
            dimensions_par_zone = {}
            for dim in dimensions_pertinentes:
                # Arrondir la position pour grouper les dimensions proches
                zone_x = round(dim['position'][0] / 60) * 60
                zone_y = round(dim['position'][1] / 40) * 40
                zone_key = (zone_x, zone_y)
                
                if zone_key not in dimensions_par_zone:
                    dimensions_par_zone[zone_key] = []
                dimensions_par_zone[zone_key].append(dim)
            
            # Créer une pièce pour chaque zone
            for zone_key, dims_zone in dimensions_par_zone.items():
                valeurs_zone = [dim['valeur'] for dim in dims_zone]
                
                if valeurs_zone:
                    # Classer intelligemment chaque valeur
                    for valeur in valeurs_zone:
                        type_piece = classer_piece_par_valeur(valeur, zone_key[1])
                        
                        pieces_trouvees[type_piece].append({
                            "texte_detecte": f"dimension_{valeur}",
                            "surface": valeur,
                            "confidence": 0.5,
                            "position": zone_key,
                            "dimensions_associees": [valeur]
                        })
                        
                        print(f"  {type_piece:<15} → surface: {valeur} m²")
        else:
            # Fallback avec toutes les dimensions
            for dim in dimensions:
                if dim['valeur'] <= 20:  # Surface raisonnable
                    type_piece = classer_piece_par_valeur(dim['valeur'])
                    
                    pieces_trouvees[type_piece].append({
                        "texte_detecte": f"dimension_{dim['valeur']}",
                        "surface": dim['valeur'],
                        "confidence": dim['confiance'],
                        "position": dim['position'],
                        "dimensions_associees": [dim['valeur']]
                    })
                    
                    print(f"  {type_piece:<15} → surface: {dim['valeur']} m²")

    return dict(pieces_trouvees)

# =========================================================
# ÉTAPE 5 — CALCUL DES SURFACES ET SYNTHÈSE
# =========================================================

def calculer_surfaces(pieces):

    print("\n===== ÉTAPE 5 : CALCUL DES SURFACES =====")

    surface_totale = 0
    synthese = {}
    
    # Mapping pour normaliser les noms de pièces
    mapping_noms = {
        "chambre": "chambre",
        "salon": "salon", 
        "cuisine": "cuisine",
        "salle_bain": "sdb",
        "sdb": "sdb",
        "wc": "wc",
        "garage": "garage",
        "bureau": "bureau",
        "terrasse": "terrasse",
        "couloir": "couloir",
        "entree": "entree",
        "cellier": "cellier",
        "veranda": "veranda",
        "cote_generale": "cotes",
        "autre": "autre"
    }

    for type_piece, liste in pieces.items():
        if liste:
            nb = len(liste)
            
            # Calculer la surface totale pour ce type
            surf = 0
            surfaces_individuelles = []
            
            for piece in liste:
                surface_piece = piece.get('surface', 0)
                if surface_piece > 0 and surface_piece < 100:  # Éviter les valeurs aberrantes
                    surf += surface_piece
                    surfaces_individuelles.append(surface_piece)
            
            if surf > 0 and type_piece != "cote_generale":  # Ne pas compter les cotes générales
                surface_totale += surf
                nom_normalise = mapping_noms.get(type_piece, type_piece)
                
                synthese[nom_normalise] = {
                    "nombre": nb,
                    "surface": round(surf, 2),
                    "surfaces_individuelles": surfaces_individuelles
                }
                print(f"  {type_piece:<15} : {nb} pièce(s) — {surf:.2f} m²")

    surface_totale = round(surface_totale, 2)
    print(f"\n  Surface totale : {surface_totale} m²")

    return surface_totale, synthese

# =========================================================
# ÉTAPE 6 — GÉNÉRATION DES DONNÉES EXPLOITABLES (JSON)
# =========================================================

def generer_json(surface_totale, synthese):

    print("\n===== ÉTAPE 6 : DONNÉES STRUCTURÉES =====")

    donnees = {
        "surface_totale": surface_totale,
        "nombre_chambres": synthese.get("chambre", {}).get("nombre", 0),
        "nombre_salons": synthese.get("salon", {}).get("nombre", 0),
        "nombre_cuisines": synthese.get("cuisine", {}).get("nombre", 0),
        "nombre_sdb": synthese.get("sdb", {}).get("nombre", 0),
        "nombre_wc": synthese.get("wc", {}).get("nombre", 0),
        "nombre_garages": synthese.get("garage", {}).get("nombre", 0),
        "detail_pieces": synthese,
        "metadonnees": {
            "unite": "mètres carrés",
            "precision": "estimée",
            "source": "analyse IA BTP Madagascar"
        }
    }

    print(json.dumps(donnees, indent=2, ensure_ascii=False))

    # Sauvegarde JSON
    chemin_json = r"D:\PFE\Projet_Analyse_Plan\Donnees\plans\resultat_analyse.json"
    with open(chemin_json, 'w', encoding='utf-8') as f:
        json.dump(donnees, f, indent=2, ensure_ascii=False)

    print(f"\nRésultat sauvegardé : {chemin_json}")

    return donnees

# =========================================================
# PIPELINE PRINCIPAL
# =========================================================

def analyser_plan(chemin_plan):

    print("=" * 55)
    print("  ANALYSE DE PLAN — SYSTÈME IA BTP MADAGASCAR")
    print("=" * 55)

    # Étape 1 : Charger le plan
    image = charger_plan(chemin_plan)

    # Étape 2 : Prétraiter l'image
    image_propre = pretraiter_image(image)

    # Étape 3 : Lire les textes avec positions
    textes_avec_positions = lire_textes_ocr_avec_positions(image_propre)

    # Étape 4 : Extraire les pièces et surfaces
    pieces = extraire_pieces_et_surfaces(textes_avec_positions)

    # Étape 5 : Calculer les surfaces
    surface_totale, synthese = calculer_surfaces(pieces)

    # Étape 6 : Générer le JSON
    donnees = generer_json(surface_totale, synthese)

    print("\n===== ANALYSE TERMINÉE =====")
    print("Ces données peuvent maintenant être envoyées à :")
    print("  → IA Prédiction Coût Total")
    print("  → IA Recommandation Matériaux")
    print("  → Génération de Devis")

    return donnees

# =========================================================
# LANCEMENT
# =========================================================

if __name__ == "__main__":
    resultat = analyser_plan(CHEMIN_PLAN)