"""Génère la localisation des clients et des sites candidats d'Horizon Pièces (chapitre 9).
- donnees/clients.csv : ville, latitude, longitude de chaque client (C001 à C180)
- donnees/sites_candidats.csv : sites possibles pour un entrepôt, avec leur coût fixe annuel (hypothèses du cas)
Coordonnées approximatives des villes (centre-ville), légèrement dispersées pour figurer les communes voisines.
Données fictives. Usage : python outils/generer_clients.py"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(2029)

# ville : (latitude, longitude, poids commercial)
villes = {
    "Lyon": (45.76, 4.84, 10), "Grenoble": (45.19, 5.72, 5), "Saint-Étienne": (45.44, 4.39, 4),
    "Clermont-Ferrand": (45.78, 3.08, 3), "Annecy": (45.90, 6.13, 3), "Chambéry": (45.56, 5.92, 2),
    "Valence": (44.93, 4.89, 3), "Dijon": (47.32, 5.04, 3), "Besançon": (47.24, 6.02, 2),
    "Marseille": (43.30, 5.37, 5), "Avignon": (43.95, 4.81, 2), "Nice": (43.70, 7.27, 3),
    "Montpellier": (43.61, 3.88, 3), "Perpignan": (42.70, 2.90, 1), "Toulouse": (43.60, 1.44, 4),
    "Bordeaux": (44.84, -0.58, 4), "Limoges": (45.83, 1.26, 1), "Poitiers": (46.58, 0.34, 1),
    "Nantes": (47.22, -1.55, 4), "Rennes": (48.11, -1.68, 3), "Brest": (48.39, -4.49, 1),
    "Tours": (47.39, 0.69, 2), "Le Mans": (48.00, 0.20, 2), "Orléans": (47.90, 1.91, 2),
    "Paris": (48.86, 2.35, 12), "Rouen": (49.44, 1.10, 2), "Caen": (49.18, -0.37, 2),
    "Amiens": (49.89, 2.30, 1), "Lille": (50.63, 3.06, 6), "Reims": (49.26, 4.03, 2),
    "Metz": (49.12, 6.18, 2), "Nancy": (48.69, 6.18, 2), "Strasbourg": (48.57, 7.75, 4),
    "Mulhouse": (47.75, 7.34, 2),
}
noms = list(villes)
poids = np.array([villes[v][2] for v in noms], dtype=float)
choix = rng.choice(noms, size=180, p=poids / poids.sum())
clients = pd.DataFrame({
    "client": [f"C{i:03d}" for i in range(1, 181)],
    "ville": choix,
    "latitude": [round(villes[v][0] + rng.normal(0, 0.12), 3) for v in choix],
    "longitude": [round(villes[v][1] + rng.normal(0, 0.16), 3) for v in choix],
})

sites = pd.DataFrame([
    # site, latitude, longitude, coût fixe annuel (€) : loyer, personnel, systèmes ; Lyon existe déjà
    ("Lyon (existant)", 45.73, 4.93, 0),
    ("Paris-Nord", 49.00, 2.52, 165000),
    ("Orléans", 47.90, 1.91, 120000),
    ("Lille", 50.63, 3.06, 125000),
    ("Nantes", 47.22, -1.55, 120000),
    ("Bordeaux", 44.84, -0.58, 120000),
    ("Toulouse", 43.60, 1.44, 115000),
    ("Marseille", 43.40, 5.25, 135000),
    ("Metz", 49.12, 6.18, 110000),
    ("Dijon", 47.32, 5.04, 105000),
], columns=["site", "latitude", "longitude", "cout_fixe_annuel_eur"])

clients.to_csv(ROOT / "donnees" / "clients.csv", index=False)
sites.to_csv(ROOT / "donnees" / "sites_candidats.csv", index=False)
print(clients["ville"].value_counts().head(10))
print(sites)
