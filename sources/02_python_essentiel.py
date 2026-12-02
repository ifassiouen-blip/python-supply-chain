# %% [markdown]
# # Chapitre 2 — Python essentiel pour le logisticien
#
# **Question de terrain.** Le responsable commercial demande : « Quelles familles et quels clients font notre chiffre d'affaires,
# et comment cela évolue-t-il mois par mois ? » Pour y répondre, il faut savoir manipuler des données : les filtrer, les regrouper,
# les croiser avec un référentiel.
#
# Ce chapitre donne le **minimum vital** de Python (variables, listes, dictionnaires, conditions, boucles, fonctions),
# puis les opérations de **pandas** qui serviront dans tout le livre.

# %% [markdown]
# ## 2.1 Les types de base
# Un nombre entier (`int`), un nombre décimal (`float`), un texte (`str`), un booléen (`bool`, vrai ou faux).

# %%
# Sur Google Colab uniquement : récupère les données du livre.
# Ailleurs (Jupyter, Anaconda), cette cellule ne fait rien.
import os, sys, subprocess
if "google.colab" in sys.modules:
    if not os.path.exists("../donnees"):
        subprocess.run(["git", "clone", "-q", "https://github.com/ifassiouen-blip/python-supply-chain.git", "/content/python-supply-chain"], check=False)
        os.chdir("/content/python-supply-chain/notebooks")

# %%
reference = "HP-0264"          # texte
stock = 180                    # entier
prix = 61.88                   # décimal
en_rupture = stock <= 0        # booléen
print(type(reference), type(stock), type(prix), type(en_rupture))
print(f"{reference} : {stock} unités, valeur {stock * prix:,.0f} €".replace(",", " "))

# %% [markdown]
# ## 2.2 Listes et dictionnaires
# Une **liste** range des valeurs dans un ordre ; un **dictionnaire** associe une clé à une valeur, comme une table de correspondance.

# %%
demande_semaine = [97, 112, 88, 121, 103]                   # liste : 5 semaines de demande
delai_fournisseur = {"F01-Lyon (FR)": 3, "F02-Turin (IT)": 6,   # dictionnaire : délai moyen en jours
                     "F03-Valence (ES)": 8, "F04-Tanger (MA)": 12, "F05-Istanbul (TR)": 21}

print("Demande totale :", sum(demande_semaine), "– moyenne :", sum(demande_semaine) / len(demande_semaine))
print("Dernière semaine :", demande_semaine[-1])
print("Délai de Valence :", delai_fournisseur["F03-Valence (ES)"], "jours")

# %% [markdown]
# ## 2.3 Conditions
# `if … elif … else` exécute un bloc selon une condition. **L'indentation (4 espaces) délimite le bloc.**

# %%
point_commande = 210
if stock <= point_commande:
    print(f"Commander : stock {stock} ≤ point de commande {point_commande}")
else:
    print("Rien à commander")

# %% [markdown]
# ## 2.4 Boucles
# `for` répète un traitement pour chaque élément d'une liste ou d'un dictionnaire.

# %%
for fournisseur, delai in delai_fournisseur.items():
    zone = "proche" if delai <= 6 else "lointain"
    print(f"{fournisseur:<20} {delai:>3} j  → {zone}")

# %% [markdown]
# ## 2.5 Fonctions
# Une fonction reçoit des **paramètres**, fait un calcul et **renvoie** un résultat. Sa première ligne (la *docstring*) dit ce qu'elle fait.

# %%
def couverture_jours(stock, demande_journaliere):
    """Nombre de jours pendant lesquels le stock couvre la demande."""
    if demande_journaliere <= 0:
        return float("inf")
    return stock / demande_journaliere

print(f"Couverture : {couverture_jours(180, 103.0 / 6):.1f} jours ouvrés")

# %% [markdown]
# ## 2.6 pandas : le tableau de données
# Un **DataFrame** est un tableau dont chaque colonne a un nom et un type. On le crée souvent en lisant un fichier.

# %%
import pandas as pd

articles = pd.read_csv("../donnees/articles.csv")
commandes = pd.read_csv("../donnees/commandes.csv")
print(articles.shape)          # (lignes, colonnes)
print(articles.dtypes)

# %% [markdown]
# Les défauts des commandes sont traités au chapitre 3. En attendant, on garde les lignes sûres : sans doublon, à quantité positive, à date ISO.

# %%
cmd = commandes.drop_duplicates()
cmd = cmd[cmd["quantite"] > 0].copy()
cmd["date"] = pd.to_datetime(cmd["date"], format="%Y-%m-%d", errors="coerce")
cmd = cmd.dropna(subset=["date"])
cmd["montant_eur"] = cmd["quantite"] * cmd["prix_unitaire_eur"]
print(len(cmd), "lignes retenues")

# %% [markdown]
# ### Sélectionner et filtrer
# Une colonne : `df["colonne"]`. Plusieurs : `df[["a", "b"]]`. Un filtre est une condition entre crochets ; `&` signifie « et », `|` « ou ».

# %%
lointains_chers = articles[(articles["prix_achat_eur"] > 100) & (articles["delai_moyen_jours"] >= 8)]
print(len(lointains_chers), "articles lointains à plus de 100 €")
lointains_chers[["reference", "famille", "fournisseur", "prix_achat_eur"]].sort_values("prix_achat_eur", ascending=False).head()

# %% [markdown]
# ### Regrouper et agréger : `groupby`
# C'est l'équivalent du tableau croisé dynamique : on regroupe les lignes par une clé, puis on calcule une somme, une moyenne, un nombre.

# %%
par_client = (cmd.groupby("client")
                 .agg(ca_eur=("montant_eur", "sum"), lignes=("num_ligne", "count"))
                 .sort_values("ca_eur", ascending=False))
par_client["part_ca"] = par_client["ca_eur"] / par_client["ca_eur"].sum()
par_client.head(10).round(3)

# %% [markdown]
# ### Croiser avec un référentiel : `merge`
# Les commandes ne contiennent pas la famille de l'article ; le référentiel, si. On les joint sur la colonne commune `reference`.

# %%
cmd_fam = cmd.merge(articles[["reference", "famille", "fournisseur"]], on="reference", how="left")
print("Lignes sans famille :", cmd_fam["famille"].isna().sum(), "(références absentes du référentiel)")
cmd_fam.groupby("famille")["montant_eur"].sum().sort_values(ascending=False).round(0)

# %% [markdown]
# ### Tableau croisé : `pivot_table`
# Mois en lignes, familles en colonnes : le tableau que le responsable commercial attend.

# %%
cmd_fam["mois"] = cmd_fam["date"].dt.to_period("M")
croise = cmd_fam.pivot_table(index="mois", columns="famille", values="montant_eur", aggfunc="sum") / 1000
croise.round(0).tail(4)

# %%
import matplotlib.pyplot as plt
ax = croise.plot(figsize=(10, 4))
ax.set_ylabel("milliers d'euros"); ax.set_xlabel(""); ax.set_title("Chiffre d'affaires mensuel par famille")
ax.legend(ncol=4, fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 2.7 Pièges fréquents
# 1. **Oublier les parenthèses dans un filtre composé** : `(a > 1) & (b < 2)`, jamais `a > 1 & b < 2`.
# 2. **Modifier une copie sans le savoir** : après un filtre, ajoutez `.copy()` avant de créer une colonne.
# 3. **Une jointure qui multiplie les lignes** : si la clé n'est pas unique dans le référentiel, chaque ligne est dupliquée. Vérifiez `len()` avant et après.
# 4. **Comparer des textes avec des espaces ou des majuscules différentes** : `"HP-0264 "` n'est pas `"HP-0264"`.
#
# > **Vérifier le code produit par une IA.** Demandez-lui d'expliquer chaque ligne ; contrôlez le nombre de lignes avant et après chaque filtre ou jointure ; vérifiez qu'un total recalculé à la main sur un petit échantillon donne le même résultat.
#
# ## Exercices
# **Niveau 1.** Combien d'articles chaque fournisseur livre-t-il ? Quel est le prix d'achat moyen par famille ?
#
# **Niveau 2.** Les dix premiers clients représentent quelle part du chiffre d'affaires ? Cette part a-t-elle évolué entre la première et la seconde année ?
#
# **Niveau 3 — Mini-projet.** Construisez le tableau mois × fournisseur du montant **acheté** implicite (quantités vendues × prix d'achat)
# et repérez le fournisseur dont le poids progresse le plus. Présentez le résultat en un graphique et trois phrases.

# %%
# Exercice 1

# %%
# Exercice 2

# %%
# Exercice 3
