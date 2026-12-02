"""Génère les données du cas fil rouge « Horizon Pièces » (entreprise fictive).

Distributeur de pièces automobiles, entrepôt central près de Lyon (France). Montants en euros.
24 mois d'historique (décembre 2024 – novembre 2026), environ 500 références.
Les données contiennent volontairement des défauts réalistes (traités au chapitre 3).
Graine fixe : les fichiers sont identiques à chaque exécution.
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(2026)
OUT = Path(__file__).resolve().parent.parent / "donnees"
OUT.mkdir(exist_ok=True)

# ---------- Référentiel articles ----------
familles = {
    "Freinage": 0.18, "Filtration": 0.16, "Éclairage": 0.10, "Embrayage": 0.08,
    "Suspension": 0.12, "Électrique": 0.14, "Moteur": 0.14, "Carrosserie": 0.08,
}
fournisseurs = ["F01-Lyon (FR)", "F02-Turin (IT)", "F03-Valence (ES)", "F04-Tanger (MA)", "F05-Istanbul (TR)"]
delai_moyen_fourn = {"F01-Lyon (FR)": 3, "F02-Turin (IT)": 6, "F03-Valence (ES)": 8,
                     "F04-Tanger (MA)": 12, "F05-Istanbul (TR)": 21}

n = 500
refs = [f"HP-{i:04d}" for i in range(1, n + 1)]
fam = rng.choice(list(familles), size=n, p=list(familles.values()))
fourn = rng.choice(fournisseurs, size=n, p=[0.22, 0.28, 0.18, 0.14, 0.18])
prix_achat = np.round(np.exp(rng.normal(np.log(17), 0.9, n)).clip(2.5, 420), 2)   # euros
marge = rng.uniform(1.25, 1.6, n)
delai = np.array([delai_moyen_fourn[f] for f in fourn]) + rng.integers(-1, 3, n)
ecart_delai = np.round(np.array([delai_moyen_fourn[f] for f in fourn]) * rng.uniform(0.10, 0.30, n), 1)

articles = pd.DataFrame({
    "reference": refs,
    "designation": [f"{f} – pièce {i:04d}" for f, i in zip(fam, range(1, n + 1))],
    "famille": fam,
    "fournisseur": fourn,
    "prix_achat_eur": prix_achat,
    "prix_vente_eur": np.round(prix_achat * marge, 2),
    "delai_moyen_jours": delai,
    "ecart_type_delai_jours": ecart_delai,
    "cout_commande_eur": np.where(np.isin(fourn, ["F03-Valence (ES)", "F04-Tanger (MA)", "F05-Istanbul (TR)"]), 80, 35),
})

# ---------- Demande ----------
jours = pd.date_range("2024-12-02", "2026-11-29", freq="D")
jours = jours[jours.dayofweek < 6]                      # lundi à samedi
# demande journalière moyenne : forte concentration (Pareto) et prix bas = volumes élevés
base = np.exp(rng.normal(np.log(0.45), 1.5, n)) * (17 / prix_achat) ** 0.35
base = base.clip(0.01, 45)
saison = {  # amplitude saisonnière par famille (été : clim/éclairage, hiver : électrique/freinage)
    "Freinage": 0.10, "Filtration": 0.05, "Éclairage": 0.20, "Embrayage": 0.0,
    "Suspension": 0.08, "Électrique": 0.25, "Moteur": 0.05, "Carrosserie": 0.10,
}
phase = {"Électrique": 0.0, "Freinage": 0.0, "Éclairage": np.pi}
tendance = rng.normal(0.0, 0.08, n)                     # tendance annuelle par article

lignes = []
t = np.arange(len(jours)) / 306.0                       # ~306 jours ouvrés par an
clients = [f"C{c:03d}" for c in range(1, 181)]
poids_clients = rng.pareto(1.6, len(clients)) + 1
poids_clients /= poids_clients.sum()
for i in range(n):
    a = saison[fam[i]]
    ph = phase.get(fam[i], np.pi / 2)
    lam = base[i] * (1 + a * np.cos(2 * np.pi * t + ph)) * (1 + tendance[i] * t)
    lam = lam.clip(0.001)
    # nombre de lignes de commande par jour, puis quantité par ligne
    taille_ligne = 1 + rng.poisson(max(base[i] / 2, 0.3))
    nb = rng.poisson(lam / taille_ligne)
    for j in np.nonzero(nb)[0]:
        for _ in range(nb[j]):
            q = max(1, int(rng.poisson(taille_ligne)))
            lignes.append((jours[j], rng.choice(clients, p=poids_clients), refs[i], q))

cmd = pd.DataFrame(lignes, columns=["date", "client", "reference", "quantite"])
cmd = cmd.sort_values(["date", "reference"]).reset_index(drop=True)
cmd.insert(0, "num_ligne", [f"L{k:06d}" for k in range(1, len(cmd) + 1)])
pv = articles.set_index("reference")["prix_vente_eur"]
cmd["prix_unitaire_eur"] = cmd["reference"].map(pv)

# ---------- Défauts réalistes (traités au chapitre 3) ----------
cmd["date"] = cmd["date"].dt.strftime("%Y-%m-%d")
idx = rng.choice(cmd.index, size=int(0.01 * len(cmd)), replace=False)      # 1 % de dates au format JJ/MM/AAAA
cmd.loc[idx, "date"] = pd.to_datetime(cmd.loc[idx, "date"]).dt.strftime("%d/%m/%Y")
dup = cmd.sample(frac=0.005, random_state=7)                                 # 0,5 % de doublons
retours = cmd.sample(frac=0.004, random_state=8).copy()                      # 0,4 % de retours (quantités négatives)
retours["quantite"] = -retours["quantite"]
retours["num_ligne"] = retours["num_ligne"] + "R"
orph = cmd.sample(n=40, random_state=9).copy()                               # références absentes du référentiel
orph["reference"] = "HP-9" + orph["reference"].str[-3:]
orph["num_ligne"] = orph["num_ligne"] + "X"
cmd = pd.concat([cmd, dup, retours, orph], ignore_index=True)
cmd.loc[cmd.sample(n=60, random_state=10).index, "quantite"] = np.nan        # quantités manquantes
cmd = cmd.sample(frac=1, random_state=11).reset_index(drop=True)             # ordre de saisie mélangé

articles.to_csv(OUT / "articles.csv", index=False, encoding="utf-8")
cmd.to_csv(OUT / "commandes.csv", index=False, encoding="utf-8")
print(f"articles : {len(articles)} lignes ; commandes : {len(cmd)} lignes")
print(f"période : {jours.min().date()} → {jours.max().date()} ({len(jours)} jours ouvrés)")
