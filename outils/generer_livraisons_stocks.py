"""Génère livraisons.csv et stocks_mensuels.csv pour Horizon Pièces (entreprise fictive).

Prérequis : donnees/commandes_propres.csv (produit par le chapitre 3).
- livraisons.csv : pour chaque ligne de commande propre, date promise (jour ouvré suivant),
  date de livraison réelle et quantité livrée.
- stocks_mensuels.csv : stock physique de fin de mois par référence (24 mois).
Graine fixe : fichiers identiques à chaque exécution.
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(2027)
D = Path(__file__).resolve().parent.parent / "donnees"
cmd = pd.read_csv(D / "commandes_propres.csv", parse_dates=["date"])
art = pd.read_csv(D / "articles.csv").set_index("reference")

# ---------- Livraisons ----------
fourn = cmd["reference"].map(art["fournisseur"])
p_partiel = fourn.map({"F01-Lyon (FR)": 0.015, "F02-Turin (IT)": 0.02, "F03-Valence (ES)": 0.03,
                       "F04-Tanger (MA)": 0.05, "F05-Istanbul (TR)": 0.08}).to_numpy()
jour = cmd["date"].dt.dayofweek.to_numpy()                 # 0 = lundi
p_retard = 0.05 + 0.06 * (jour == 0) + 0.03 * (cmd["date"].dt.month.isin([7, 8]).to_numpy())  # lundis et été chargés

promise = cmd["date"] + pd.offsets.BDay(1)                 # promesse : J+1 ouvré
retard = np.where(rng.random(len(cmd)) < p_retard, rng.integers(1, 4, len(cmd)), 0)
livraison = promise + pd.to_timedelta(retard, unit="D")
partiel = rng.random(len(cmd)) < p_partiel
q = cmd["quantite"].to_numpy()
q_livree = np.where(partiel, np.floor(q * rng.uniform(0.2, 0.9, len(cmd))), q).astype(int)

livr = pd.DataFrame({"num_ligne": cmd["num_ligne"], "date_commande": cmd["date"].dt.date,
                     "date_promise": promise.dt.date, "date_livraison": livraison.dt.date,
                     "quantite_commandee": q, "quantite_livree": q_livree})
livr.to_csv(D / "livraisons.csv", index=False)

# ---------- Stocks de fin de mois ----------
mois = pd.period_range("2024-12", "2026-11", freq="M")
conso = (cmd.groupby(["reference", cmd["date"].dt.to_period("M")])["quantite"].sum()
            .unstack(fill_value=0).reindex(index=art.index, columns=mois, fill_value=0))
moy = conso.mean(axis=1).clip(lower=0.2)
couv_cible = (art["delai_moyen_jours"] / 30 + 0.6)                     # mois de couverture visés
dormant = pd.Series(rng.random(len(art)) < 0.06, index=art.index)    # 6 % d'articles surstockés
facteur = np.where(dormant, rng.uniform(6, 14, len(art)), 1.0)
lignes = []
for ref in art.index:
    base = moy[ref] * couv_cible[ref] * facteur[art.index.get_loc(ref)]
    bruit = rng.lognormal(0, 0.35, len(mois))
    st = np.maximum(0, np.round(base * bruit - 0.15 * moy[ref] * (rng.random(len(mois)) < 0.08) * 10))
    for m, s in zip(mois, st):
        lignes.append((m.end_time.date(), ref, int(s)))
stocks = pd.DataFrame(lignes, columns=["date", "reference", "stock_fin_mois"])
stocks.to_csv(D / "stocks_mensuels.csv", index=False)
print(f"livraisons : {len(livr)} lignes ; stocks : {len(stocks)} lignes ; articles surstockés : {int(dormant.sum())}")
