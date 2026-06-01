"""
DIAGNOSTIC DATASET — BTP Madagascar
Exécuter dans le venv de Projet_Prediction_Cout_Construction
"""

import pandas as pd
import numpy as np

CHEMIN = r"D:\PFE\Projet_Prediction_Cout_Construction\Donnees\dataset_madagascar_btp_final.csv"

df = pd.read_csv(CHEMIN, encoding="utf-8")

print("=" * 60)
print("  SHAPE DU DATASET")
print("=" * 60)
print(f"  Lignes   : {len(df)}")
print(f"  Colonnes : {len(df.columns)}")

print("\n" + "=" * 60)
print("  STATISTIQUES cout_total (Ar)")
print("=" * 60)
stats = df["cout_total"].describe()
for k, v in stats.items():
    print(f"  {k:<8} : {v:>20,.0f} Ar")

print("\n" + "=" * 60)
print("  COÛT PAR M² (cout_total / surface_m2)")
print("=" * 60)
df["cout_par_m2"] = df["cout_total"] / df["surface_m2"]
stats2 = df["cout_par_m2"].describe()
for k, v in stats2.items():
    print(f"  {k:<8} : {v:>20,.0f} Ar/m²")

print("\n" + "=" * 60)
print("  RÉPARTITION PAR TRANCHE DE COÛT")
print("=" * 60)
tranches = [
    (0,          50_000_000,    "< 50M Ar       (très bas)"),
    (50_000_000, 150_000_000,   "50M – 150M Ar  (réaliste petit projet)"),
    (150_000_000, 500_000_000,  "150M – 500M Ar (réaliste grand projet)"),
    (500_000_000, 2_000_000_000,"500M – 2Mrd Ar (très élevé)"),
    (2_000_000_000, 999e12,     "> 2Mrd Ar      (aberrant)"),
]
for lo, hi, label in tranches:
    n = ((df["cout_total"] >= lo) & (df["cout_total"] < hi)).sum()
    print(f"  {label:<40} : {n:>5} lignes  ({n/len(df)*100:.1f}%)")

print("\n" + "=" * 60)
print("  10 EXEMPLES ALÉATOIRES")
print("=" * 60)
cols = ["surface_m2", "cout_total", "cout_par_m2",
        "type_construction", "localisation", "qualite_materiaux"]
sample = df[cols].sample(10, random_state=42)
for _, row in sample.iterrows():
    print(
        f"  {row['surface_m2']:>6.1f} m²  |  "
        f"{row['cout_total']:>15,.0f} Ar  |  "
        f"{row['cout_par_m2']:>10,.0f} Ar/m²  |  "
        f"{row['type_construction']:<20}  |  "
        f"{row['localisation']}"
    )

print("\n" + "=" * 60)
print("  COÛT/M² MÉDIAN PAR TYPE DE CONSTRUCTION")
print("=" * 60)
for t, grp in df.groupby("type_construction"):
    med = grp["cout_par_m2"].median()
    print(f"  {t:<25} : {med:>12,.0f} Ar/m²  ({len(grp)} lignes)")

print("\n" + "=" * 60)
print("  CORRÉLATION FEATURES vs cout_total")
print("=" * 60)
cols_num = ["surface_m2", "surface_terrain", "nombre_chambres",
            "nombre_salle_bain", "nombre_etages", "duree_construction",
            "cout_main_oeuvre", "inflation_materiaux"]
corr = df[cols_num + ["cout_total"]].corr()["cout_total"].drop("cout_total")
for feat, val in corr.sort_values(ascending=False).items():
    print(f"  {feat:<25} : {val:>+.4f}")