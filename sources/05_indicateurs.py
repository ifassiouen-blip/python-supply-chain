# %% [markdown]
# # Chapitre 5 — Comment mesurer ma performance ?
#
# **Question de terrain.** La directrice d'Horizon Pièces veut un tableau de bord mensuel : servons-nous nos clients à temps et en totalité ?
# Combien d'argent dort en stock, et où ? Ce notebook calcule les indicateurs clés de la performance logistique, en cherche les causes,
# puis automatise le tableau de bord et son export vers Excel.

# %%
# Sur Google Colab uniquement : récupère les données du livre.
# Ailleurs (Jupyter, Anaconda), cette cellule ne fait rien.
import os, sys, subprocess
if "google.colab" in sys.modules:
    if not os.path.exists("../donnees"):
        subprocess.run(["git", "clone", "-q", "https://github.com/ifassiouen-blip/python-supply-chain.git", "/content/python-supply-chain"], check=False)
        os.chdir("/content/python-supply-chain/notebooks")

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

cmd = pd.read_csv("../donnees/commandes_propres.csv", parse_dates=["date"])
livr = pd.read_csv("../donnees/livraisons.csv", parse_dates=["date_commande", "date_promise", "date_livraison"])
stocks = pd.read_csv("../donnees/stocks_mensuels.csv", parse_dates=["date"])
articles = pd.read_csv("../donnees/articles.csv").set_index("reference")
classes = pd.read_csv("../donnees/classes_articles.csv", index_col="reference")    # produit au chapitre 4
print(len(livr), "livraisons ;", len(stocks), "stocks mensuels")

# %% [markdown]
# ## 5.1 Les indicateurs de service
# Pour chaque ligne de commande :
# - **complète** si la quantité livrée égale la quantité commandée ;
# - **à l'heure** si la livraison a lieu au plus tard à la date promise (J+1 ouvré) ;
# - **OTIF** (*On Time In Full*) si elle est les deux à la fois.
#
# Le **taux de satisfaction en quantité** rapporte les quantités livrées aux quantités commandées.

# %%
livr["complete"] = livr["quantite_livree"] == livr["quantite_commandee"]
livr["a_l_heure"] = livr["date_livraison"] <= livr["date_promise"]
livr["otif"] = livr["complete"] & livr["a_l_heure"]

kpi_global = pd.Series({
    "lignes complètes": livr["complete"].mean(),
    "lignes à l'heure": livr["a_l_heure"].mean(),
    "OTIF": livr["otif"].mean(),
    "satisfaction en quantité": livr["quantite_livree"].sum() / livr["quantite_commandee"].sum(),
})
kpi_global.map("{:.1%}".format)

# %% [markdown]
# > **Attention.** Un taux de satisfaction en quantité de 99 % peut coexister avec un OTIF de 90 % : les deux indicateurs ne mesurent pas la même chose.
# > Toujours préciser lequel on annonce.

# %% [markdown]
# ## 5.2 Chercher les causes : ventiler les indicateurs
# Un indicateur global ne dit pas quoi corriger. On le **ventile** par fournisseur, par jour de commande, par classe d'articles.

# %%
livr = livr.merge(cmd[["num_ligne", "reference"]], on="num_ligne")
livr["fournisseur"] = livr["reference"].map(articles["fournisseur"])
livr["classe"] = livr["reference"].map(classes["abc"])
jours = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi"]
livr["jour_commande"] = pd.Categorical(livr["date_commande"].dt.dayofweek.map(dict(enumerate(jours))), categories=jours, ordered=True)

par_fournisseur = livr.groupby("fournisseur")[["complete", "a_l_heure", "otif"]].mean()
par_jour = livr.groupby("jour_commande", observed=True)[["a_l_heure", "otif"]].mean()
print(par_fournisseur.round(3)); print(); print(par_jour.round(3))

# %% [markdown]
# Deux causes ressortent : les **livraisons incomplètes** viennent surtout des articles achetés en Turquie et au Maroc (ruptures en amont),
# les **retards** surtout des commandes passées le **lundi**, jour de pic. Deux actions différentes : sécuriser les stocks des articles importés,
# renforcer la préparation du lundi.

# %%
otif_mensuel = livr.groupby(livr["date_commande"].dt.to_period("M"))["otif"].mean()
ax = (otif_mensuel * 100).plot(figsize=(9, 3), marker="o")
ax.axhline(95, color="grey", ls="--", lw=0.8); ax.set_ylabel("OTIF (%)"); ax.set_xlabel("")
ax.set_title("OTIF mensuel – cible 95 %"); plt.tight_layout(); plt.show()
print(otif_mensuel.map("{:.1%}".format).tail(6))

# %% [markdown]
# ## 5.3 Les indicateurs de stock
# - **Stock moyen valorisé** : moyenne des stocks de fin de mois × prix d'achat.
# - **Rotation** : valeur de consommation annuelle ÷ stock moyen valorisé (nombre de fois où le stock « tourne » dans l'année).
# - **Couverture** : nombre de jours de consommation que représente le stock (365 ÷ rotation).

# %%
stocks["valeur_eur"] = stocks["stock_fin_mois"] * stocks["reference"].map(articles["prix_achat_eur"])
stock_moyen = stocks.groupby("reference")["valeur_eur"].mean()
conso_an = classes["valeur_eur"]                                   # valeur de consommation annuelle (chapitre 4)
rotation = conso_an.sum() / stock_moyen.sum()
print(f"Stock moyen valorisé : {stock_moyen.sum():,.0f} € ; consommation annuelle : {conso_an.sum():,.0f} €".replace(",", " "))
print(f"Rotation : {rotation:.1f} fois par an ; couverture : {365 / rotation:.0f} jours")

# %%
par_article = pd.DataFrame({"stock_moyen_eur": stock_moyen, "conso_an_eur": conso_an, "classe": classes["abc"]})
par_article["couverture_jours"] = par_article["stock_moyen_eur"] / par_article["conso_an_eur"] * 365
par_classe = par_article.groupby("classe")[["stock_moyen_eur", "conso_an_eur"]].sum()
par_classe["rotation"] = par_classe["conso_an_eur"] / par_classe["stock_moyen_eur"]
par_classe.round(1)

# %% [markdown]
# ## 5.4 Les surstocks
# Un article dont le stock couvre plus de six mois de consommation immobilise de l'argent sans utilité. On les liste, par valeur décroissante.

# %%
surstocks = par_article[par_article["couverture_jours"] > 180].sort_values("stock_moyen_eur", ascending=False)
exces = (surstocks["stock_moyen_eur"] - surstocks["conso_an_eur"] * 60 / 365).sum()     # au-delà de 60 jours
print(f"{len(surstocks)} articles couvrent plus de 6 mois ; ils immobilisent {surstocks['stock_moyen_eur'].sum():,.0f} €".replace(",", " "))
print(f"Ramener leur couverture à 60 jours libérerait environ {exces:,.0f} €".replace(",", " "))
surstocks.head(8).round(0)

# %% [markdown]
# ## 5.5 Automatiser le tableau de bord
# Une fonction calcule les indicateurs d'un mois ; une autre trace les quatre graphiques ; un export Excel les met à disposition de tous.

# %%
def tableau_de_bord(mois):
    """Indicateurs clés d'un mois au format 'AAAA-MM'."""
    m = pd.Period(mois)
    l = livr[livr["date_commande"].dt.to_period("M") == m]
    s = stocks[stocks["date"].dt.to_period("M") == m]
    c = cmd[cmd["date"].dt.to_period("M") == m]
    return pd.Series({
        "chiffre d'affaires (€)": round((c["quantite"] * c["prix_unitaire_eur"]).sum()),
        "lignes de commande": len(l),
        "OTIF": round(l["otif"].mean(), 3),
        "lignes à l'heure": round(l["a_l_heure"].mean(), 3),
        "lignes complètes": round(l["complete"].mean(), 3),
        "stock fin de mois (€)": round(s["valeur_eur"].sum()),
    }, name=mois)

historique = pd.DataFrame([tableau_de_bord(str(p)) for p in pd.period_range("2025-12", "2026-11", freq="M")])
historique

# %%
fig, axes = plt.subplots(2, 2, figsize=(11, 6))
(historique["chiffre d'affaires (€)"] / 1000).plot(ax=axes[0, 0], kind="bar", color="#3a6ea5", title="Chiffre d'affaires (k€)")
(historique[["OTIF", "lignes à l'heure", "lignes complètes"]] * 100).plot(ax=axes[0, 1], marker="o", title="Service (%)")
(historique["stock fin de mois (€)"] / 1000).plot(ax=axes[1, 0], marker="o", color="#5b9e5b", title="Stock fin de mois (k€)")
(par_fournisseur["otif"] * 100).sort_values().plot(ax=axes[1, 1], kind="barh", color="#e08a2c", title="OTIF par fournisseur (%)")
for ax in axes.flat:
    ax.set_xlabel("")
plt.tight_layout(); plt.show()

# %%
with pd.ExcelWriter("tableau_de_bord.xlsx") as xl:
    historique.to_excel(xl, sheet_name="Mensuel")
    par_fournisseur.round(3).to_excel(xl, sheet_name="Par fournisseur")
    surstocks.round(0).to_excel(xl, sheet_name="Surstocks")
print("Fichier tableau_de_bord.xlsx écrit (3 onglets)")

# %% [markdown]
# ## Exercices
# **Niveau 1.** Calculez l'OTIF des articles de classe A, B et C. Le service est-il meilleur sur les articles les plus importants ?
#
# **Niveau 2.** Les retards du lundi touchent-ils tous les mois de la même façon ? Construisez le tableau mois × jour de commande de l'OTIF et commentez.
#
# **Niveau 3 — Mini-projet.** Proposez un tableau de bord d'une page pour la directrice : cinq indicateurs au plus, une cible pour chacun,
# un code couleur (vert, orange, rouge) calculé automatiquement, et un commentaire de trois lignes. Justifiez le choix des indicateurs.

# %%
# Exercice 1

# %%
# Exercice 2

# %%
# Exercice 3
