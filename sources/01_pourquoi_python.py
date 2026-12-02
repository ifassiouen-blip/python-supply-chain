# %% [markdown]
# # Chapitre 1 — Pourquoi Python en supply chain ?
#
# **Question de terrain.** Chaque début de mois, l'analyste d'Horizon Pièces passe une demi-journée à copier
# les commandes du mois dans un classeur, à recalculer le chiffre d'affaires par famille et à refaire les graphiques.
# Peut-on obtenir le même résultat en quelques secondes, sans erreur de copier-coller, et le refaire à l'identique le mois suivant ?
#
# Dans ce notebook, vous allez :
# 1. exécuter vos premières lignes de Python ;
# 2. lire plus de 200 000 lignes de commandes en une instruction ;
# 3. produire un tableau et un graphique de chiffre d'affaires mensuel ;
# 4. transformer ce calcul en une fonction réutilisable.

# %% [markdown]
# ## 1.1 Python comme une calculatrice
# Une cellule de code s'exécute avec **Maj + Entrée**. Le résultat de la dernière ligne s'affiche sous la cellule.

# %%
# Sur Google Colab uniquement : récupère les données du livre.
# Ailleurs (Jupyter, Anaconda), cette cellule ne fait rien.
import os, sys, subprocess
if "google.colab" in sys.modules:
    if not os.path.exists("../donnees"):
        subprocess.run(["git", "clone", "-q", "https://github.com/ifassiouen-blip/python-supply-chain.git", "/content/python-supply-chain"], check=False)
        os.chdir("/content/python-supply-chain/notebooks")

# %%
(2 * 5356 * 80 / (0.20 * 61.88)) ** 0.5     # quantité économique de l'article HP-0264

# %% [markdown]
# On donne un nom aux valeurs : ce sont des **variables**. Le calcul devient lisible et réutilisable.

# %%
demande_annuelle = 5356        # unités par an
cout_commande = 80             # euros par commande
taux_possession = 0.20         # 20 % par an
prix_achat = 61.88             # euros par unité

quantite_economique = (2 * demande_annuelle * cout_commande / (taux_possession * prix_achat)) ** 0.5
print(f"Quantité économique : {quantite_economique:.0f} unités")

# %% [markdown]
# ## 1.2 Lire un gros fichier en une instruction
# La bibliothèque **pandas** lit un fichier CSV et le range dans un tableau appelé *DataFrame*.

# %%
import time
import pandas as pd

debut = time.perf_counter()
commandes = pd.read_csv("../donnees/commandes.csv")
duree = time.perf_counter() - debut

print(f"{len(commandes):,} lignes lues en {duree:.2f} seconde".replace(",", " "))
print(f"Limite d'une feuille Excel : 1 048 576 lignes ; ici {len(commandes) / 1_048_576:.0%} de cette limite pour 2 ans d'activité")
commandes.head()

# %% [markdown]
# ## 1.3 Le chiffre d'affaires mensuel en quelques lignes
# On calcule le montant de chaque ligne, on regroupe par mois, on trace. Les détails de chaque instruction sont expliqués au chapitre 2 ;
# les défauts des données (doublons, dates à deux formats, retours) sont traités au chapitre 3. Ici, on écarte simplement les lignes douteuses.

# %%
import matplotlib.pyplot as plt

cmd = commandes.drop_duplicates()
cmd = cmd[cmd["quantite"] > 0].copy()
cmd["date"] = pd.to_datetime(cmd["date"], format="%Y-%m-%d", errors="coerce")
cmd = cmd.dropna(subset=["date"])
cmd["montant_eur"] = cmd["quantite"] * cmd["prix_unitaire_eur"]

ca_mensuel = cmd.groupby(cmd["date"].dt.to_period("M"))["montant_eur"].sum() / 1e3
print(ca_mensuel.round(0).tail(6))

ax = ca_mensuel.plot(kind="bar", figsize=(10, 3.5), color="#3a6ea5")
ax.set_ylabel("milliers d'euros"); ax.set_xlabel(""); ax.set_title("Chiffre d'affaires mensuel – Horizon Pièces")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 1.4 Refaire le calcul le mois prochain : une fonction
# Une **fonction** enregistre une suite d'instructions sous un nom. Le mois prochain, une seule ligne suffira.

# %%
def ca_par_famille(cmd, articles, mois):
    """Chiffre d'affaires (€) par famille pour un mois donné, au format 'AAAA-MM'."""
    du_mois = cmd[cmd["date"].dt.to_period("M") == pd.Period(mois)]
    avec_famille = du_mois.merge(articles[["reference", "famille"]], on="reference")
    return avec_famille.groupby("famille")["montant_eur"].sum().sort_values(ascending=False).round(0)

articles = pd.read_csv("../donnees/articles.csv")
ca_par_famille(cmd, articles, "2026-11")

# %% [markdown]
# ## 1.5 Tableur ou Python ?
# Le tableur reste l'outil idéal pour explorer quelques centaines de lignes et présenter un résultat.
# Python devient préférable quand les données sont volumineuses, quand le calcul revient chaque semaine ou chaque mois,
# quand il faut tracer chaque étape pour un audit, ou quand on doit simuler l'incertain (chapitres 7 et 11).
#
# ## Exercices
# **Niveau 1.** Calculez avec des variables la quantité économique d'un article demandé 1 200 fois par an,
# acheté 8,50 €, avec un coût de commande de 35 € et un taux de possession de 25 %.
#
# **Niveau 2.** Avec `ca_par_famille`, comparez novembre 2025 et novembre 2026. Quelle famille progresse le plus ?
#
# **Niveau 3 — Mini-projet.** Écrivez une fonction `ca_par_client(cmd, mois)` qui renvoie les dix premiers clients du mois,
# puis tracez leur chiffre d'affaires sur les 24 mois.

# %%
# Exercice 1

# %%
# Exercice 2

# %%
# Exercice 3
