# Python appliqué à la supply chain — code et données du livre

Cas fil rouge : **Horizon Pièces** (entreprise fictive), distributeur de pièces automobiles près de Lyon. Montants en euros.

| Dossier | Contenu |
|---|---|
| `donnees/` | `articles.csv`, `commandes.csv` (brut, défauts volontaires), `commandes_propres.csv` (chapitre 3), `classes_articles.csv` (chapitre 4), `previsions_articles_A.csv` (chapitre 6), `livraisons.csv`, `stocks_mensuels.csv`, `fournisseurs.csv` et `cotations_2027.csv` (chapitre 8), `clients.csv` et `sites_candidats.csv` (chapitres 9 et 10), `scans_entrepot.csv` et `suivi_colis.json` (chapitre 12) |
| `notebooks/` | Notebooks étudiants : 01 à 12 (Parties I à V) |
| `corriges/` | Corrigés exécutés des chapitres 1 à 12 |
| `sources/` | Sources des notebooks (format « percent ») |
| `outils/` | Génération des données, conversion et exécution des notebooks |

Exécuter les notebooks dans l'ordre : le chapitre 3 crée `commandes_propres.csv`, le chapitre 4 `classes_articles.csv`. `outils/generer_livraisons_stocks.py` crée les livraisons et les stocks, `outils/generer_cotations.py` les données de l'appel d'offres (chapitre 8), `outils/generer_clients.py` la localisation des clients et des sites candidats (chapitres 9 et 10), `outils/generer_flux_40.py` le journal de scans et la réponse d'API (chapitre 12).
Bibliothèques testées : pandas 3.0, numpy 2.5, scipy 1.18, matplotlib 3.11, statsmodels 0.15, PuLP 4.3 avec le solveur HiGHS (`pip install pulp highspy`), NetworkX 3.7, SimPy 4.1. Versions exactes : `pip install -r requirements.txt`.
