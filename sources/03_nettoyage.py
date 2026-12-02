# %% [markdown]
# # Chapitre 3 — Mes données sont-elles fiables ?
#
# **Question de terrain.** Avant de calculer un stock de sécurité ou une prévision, l'analyste d'Horizon Pièces doit s'assurer
# que le fichier des commandes dit la vérité. Combien de lignes sont dupliquées, mal datées, rattachées à des références inconnues ?
# Que faire des retours ?
#
# Dans ce notebook, vous allez dresser le **profil** du fichier, traiter six défauts classiques, puis écrire une fonction
# `nettoyer` et un **rapport de qualité** réutilisables. Le fichier propre produit ici sert dans tous les chapitres suivants.

# %%
# Sur Google Colab uniquement : récupère les données du livre.
# Ailleurs (Jupyter, Anaconda), cette cellule ne fait rien.
import os, sys, subprocess
if "google.colab" in sys.modules:
    if not os.path.exists("../donnees"):
        subprocess.run(["git", "clone", "-q", "https://github.com/ifassiouen-blip/python-supply-chain.git", "/content/python-supply-chain"], check=False)
        os.chdir("/content/python-supply-chain/notebooks")

# %%
import pandas as pd
import numpy as np

brut = pd.read_csv("../donnees/commandes.csv")
articles = pd.read_csv("../donnees/articles.csv")
print(brut.shape)
brut.info()

# %% [markdown]
# ## 3.1 Le profil du fichier
# Trois questions d'abord : combien de valeurs manquent, combien de valeurs distinctes par colonne, quelles valeurs extrêmes ?

# %%
profil = pd.DataFrame({"manquants": brut.isna().sum(), "distincts": brut.nunique()})
profil

# %%
brut["quantite"].describe().round(2)

# %% [markdown]
# Le minimum négatif signale des **retours**. La colonne `date` est de type texte : il faudra la convertir.

# %% [markdown]
# ## 3.2 Les doublons exacts
# Une ligne saisie deux fois gonfle la demande. `duplicated()` repère les lignes strictement identiques à une ligne précédente.

# %%
nb_doublons = brut.duplicated().sum()
print(f"{nb_doublons} lignes en double ({nb_doublons / len(brut):.2%})")
cmd = brut.drop_duplicates().copy()

# %% [markdown]
# ## 3.3 Les dates saisies sous deux formats
# La plupart des dates sont au format ISO (`2025-03-02`), quelques-unes au format français (`02/03/2025`).
# On lit chaque format séparément, **sans jamais laisser pandas deviner**.

# %%
iso = pd.to_datetime(cmd["date"], format="%Y-%m-%d", errors="coerce")
fr = pd.to_datetime(cmd["date"], format="%d/%m/%Y", errors="coerce")
print("Format ISO :", iso.notna().sum(), "– format JJ/MM/AAAA :", fr.notna().sum(), "– illisibles :", (iso.isna() & fr.isna()).sum())
cmd["date"] = iso.fillna(fr)

# %% [markdown]
# > **Attention.** L'option `dayfirst=True`, tentante pour des dates françaises, inverse jour et mois sur les dates ISO :

# %%
print(pd.to_datetime("2025-03-02", dayfirst=True), "← 2 mars ou 3 février ? ", pd.to_datetime("2025-03-02", format="%Y-%m-%d"))

# %% [markdown]
# ## 3.4 Les références inconnues
# Une ligne dont la référence n'existe pas dans le référentiel ne peut être ni valorisée ni rattachée à une famille.
# On les **isole** pour les signaler au service concerné, plutôt que de les effacer en silence.

# %%
inconnues = cmd[~cmd["reference"].isin(articles["reference"])]
print(len(inconnues), "lignes,", inconnues["reference"].nunique(), "références inconnues :", sorted(inconnues["reference"].unique())[:5], "…")
cmd = cmd[cmd["reference"].isin(articles["reference"])]

# %% [markdown]
# ## 3.5 Quantités manquantes et retours
# Une quantité manquante ne peut pas être devinée : on retire la ligne et on la signale.
# Les retours ne sont pas de la demande, mais ils ont un intérêt propre (qualité, litiges) : on les **range à part**.

# %%
manquantes = cmd["quantite"].isna().sum()
cmd = cmd.dropna(subset=["quantite"])
retours = cmd[cmd["quantite"] < 0].copy()
cmd = cmd[cmd["quantite"] > 0].copy()
taux_retour = -retours["quantite"].sum() / cmd["quantite"].sum()
print(f"{manquantes} quantités manquantes ; {len(retours)} lignes de retour, soit {taux_retour:.2%} des quantités vendues")

# %% [markdown]
# ## 3.6 Les valeurs suspectes
# Une quantité anormalement élevée pour un article peut être une erreur de saisie… ou une vraie grosse commande.
# On **signale** sans supprimer, avec une règle simple : au-delà de Q3 + 3 × (Q3 − Q1) pour l'article (règle de l'écart interquartile), avec un écart d'au moins une unité.

# %%
q1 = cmd.groupby("reference")["quantite"].transform(lambda x: x.quantile(0.25))
q3 = cmd.groupby("reference")["quantite"].transform(lambda x: x.quantile(0.75))
ecart = (q3 - q1).clip(lower=1)          # au moins 1 unité : beaucoup d'articles se vendent presque toujours à l'unité
cmd["suspect"] = cmd["quantite"] > q3 + 3 * ecart
print(cmd["suspect"].sum(), "lignes signalées sur", len(cmd), f"({cmd['suspect'].mean():.2%})")
cmd[cmd["suspect"]].sort_values("quantite", ascending=False).head()

# %% [markdown]
# Ces lignes ne sont pas des erreurs évidentes : elles restent dans les données, mais on saura les retrouver si une prévision paraît étrange.

# %% [markdown]
# ## 3.7 Tout regrouper : `nettoyer` et le rapport de qualité
# Une seule fonction applique toutes les règles et renvoie les données propres **et** un rapport chiffré, à archiver avec chaque analyse.

# %%
def nettoyer(brut, articles):
    """Nettoie les lignes de commande et renvoie (commandes propres, retours, rapport de qualité)."""
    rapport = {"lignes brutes": len(brut)}
    cmd = brut.drop_duplicates().copy()
    rapport["doublons retirés"] = len(brut) - len(cmd)
    iso = pd.to_datetime(cmd["date"], format="%Y-%m-%d", errors="coerce")
    fr = pd.to_datetime(cmd["date"], format="%d/%m/%Y", errors="coerce")
    cmd["date"] = iso.fillna(fr)
    rapport["dates converties du format JJ/MM/AAAA"] = int((iso.isna() & fr.notna()).sum())
    rapport["dates illisibles retirées"] = int(cmd["date"].isna().sum())
    cmd = cmd.dropna(subset=["date"])
    connues = cmd["reference"].isin(articles["reference"])
    rapport["références inconnues retirées"] = int((~connues).sum())
    cmd = cmd[connues]
    rapport["quantités manquantes retirées"] = int(cmd["quantite"].isna().sum())
    cmd = cmd.dropna(subset=["quantite"])
    retours = cmd[cmd["quantite"] < 0].copy()
    rapport["retours mis à part"] = len(retours)
    cmd = cmd[cmd["quantite"] > 0].copy()
    cmd["quantite"] = cmd["quantite"].astype(int)
    cmd["montant_eur"] = cmd["quantite"] * cmd["prix_unitaire_eur"]
    rapport["lignes propres"] = len(cmd)
    return cmd.sort_values(["date", "num_ligne"]).reset_index(drop=True), retours, pd.Series(rapport, name="nombre")

propres, retours, rapport = nettoyer(brut, articles)
rapport.to_frame()

# %% [markdown]
# On enregistre le fichier propre : les chapitres suivants partiront de lui.

# %%
propres.to_csv("../donnees/commandes_propres.csv", index=False)
print(f"{len(propres)} lignes enregistrées ; période du {propres['date'].min():%d/%m/%Y} au {propres['date'].max():%d/%m/%Y}")

# %% [markdown]
# ## 3.8 Pièges fréquents
# 1. **Supprimer sans compter** : chaque suppression doit apparaître dans le rapport de qualité.
# 2. **Laisser pandas deviner le format des dates** : toujours préciser `format=`.
# 3. **Traiter les retours comme de la demande négative** : ils faussent la moyenne et surtout l'écart-type.
# 4. **Effacer les valeurs suspectes** : on les signale ; seule une vérification métier permet de les corriger.
# 5. **Appliquer une règle statistique sans la regarder** : si Q1 = Q3, l'écart interquartile est nul et toute quantité supérieure devient « suspecte ».
# 6. **Nettoyer à la main dans le fichier source** : le nettoyage doit être un programme, rejouable le mois suivant.
#
# > **Vérifier le code produit par une IA.** Contrôlez que le nombre de lignes propres plus les lignes retirées redonne le total brut ;
# > tirez au hasard dix lignes retirées et vérifiez qu'elles méritaient de l'être.
#
# ## Exercices
# **Niveau 1.** Quel client a le plus de lignes de retour ? Quelle famille a le taux de retour le plus élevé ?
#
# **Niveau 2.** Vérifiez par le calcul que lignes brutes = lignes propres + toutes les lignes retirées ou mises à part. Si l'égalité ne tient pas, expliquez pourquoi.
#
# **Niveau 3 — Mini-projet.** Ajoutez au rapport de qualité un contrôle de **cohérence des prix** : signalez les lignes dont le prix unitaire
# s'écarte de plus de 5 % du prix de vente du référentiel. Présentez le rapport final sous forme d'un tableau à transmettre au service informatique.

# %%
# Exercice 1

# %%
# Exercice 2

# %%
# Exercice 3
