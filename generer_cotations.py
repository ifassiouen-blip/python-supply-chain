"""Génère les données de l'appel d'offres 2027 d'Horizon Pièces (chapitre 8).
- donnees/fournisseurs.csv : capacité mensuelle, coût de transport et de dédouanement, délai, frais fixes de suivi
- donnees/cotations_2027.csv : prix unitaire coté par chaque fournisseur pour chaque famille (€/unité)
Données fictives. Usage : python outils/generer_cotations.py"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(2028)
articles = pd.read_csv(ROOT / "donnees" / "articles.csv")

fournisseurs = pd.DataFrame({
    "fournisseur": ["F01-Lyon (FR)", "F02-Turin (IT)", "F03-Valence (ES)", "F04-Tanger (MA)", "F05-Istanbul (TR)"],
    "pays": ["FR", "IT", "ES", "MA", "TR"],
    "union_europeenne": [True, True, True, False, False],
    "capacite_mensuelle": [3500, 7000, 5500, 4500, 6000],          # unités par mois, toutes familles
    "transport_eur_unite": [0.20, 0.65, 0.75, 1.40, 1.80],         # transport + dédouanement, €/unité
    "delai_jours": [3, 6, 8, 12, 21],
    "frais_fixes_mensuels_eur": [1200, 1800, 1800, 2500, 3000],    # suivi qualité, audits, administration
})
facteur = {"F01-Lyon (FR)": 1.10, "F02-Turin (IT)": 1.03, "F03-Valence (ES)": 1.00,
           "F04-Tanger (MA)": 0.90, "F05-Istanbul (TR)": 0.87}

# prix de base : prix d'achat moyen de la famille, pondéré par les quantités vendues sur 12 mois
cmd = pd.read_csv(ROOT / "donnees" / "commandes_propres.csv", parse_dates=["date"])
r = cmd[cmd["date"] > cmd["date"].max() - pd.DateOffset(months=12)].merge(articles, on="reference")
base = (r["quantite"] * r["prix_achat_eur"]).groupby(r["famille"]).sum() / r.groupby("famille")["quantite"].sum()
lignes = []
for fam, p in base.items():
    for f, k in facteur.items():
        lignes.append({"famille": fam, "fournisseur": f,
                       "prix_cote_eur": round(p * k * rng.uniform(0.94, 1.06), 2)})
cotations = pd.DataFrame(lignes)

fournisseurs.to_csv(ROOT / "donnees" / "fournisseurs.csv", index=False)
cotations.to_csv(ROOT / "donnees" / "cotations_2027.csv", index=False)
print(fournisseurs)
print(cotations.pivot(index="famille", columns="fournisseur", values="prix_cote_eur"))
