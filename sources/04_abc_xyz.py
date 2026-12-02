# %% [markdown]
# # Chapitre 4 — Quels articles méritent le plus d'attention ?
#
# **Question de terrain.** L'approvisionneur d'Horizon Pièces suit 500 références. Il ne peut pas les surveiller toutes avec le même soin.
# Lesquelles concentrent l'argent immobilisé ? Lesquelles ont une demande régulière, facile à prévoir, et lesquelles sont imprévisibles ?
#
# Dans ce notebook : la loi de Pareto, la classification **ABC** (valeur), la classification **XYZ** (variabilité), leur croisement,
# puis la classification des demandes intermittentes de Syntetos, Boylan et Croston (2005).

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
articles = pd.read_csv("../donnees/articles.csv").set_index("reference")
print(len(cmd), "lignes propres ;", articles.shape[0], "articles")

# %% [markdown]
# ## 4.1 La valeur de consommation annuelle
# On classe les articles par **valeur de consommation** : quantité consommée sur un an × prix d'achat. C'est l'argent qui « passe »
# par l'article chaque année, et donc l'enjeu financier de sa gestion.

# %%
annees = (cmd["date"].max() - cmd["date"].min()).days / 365.25
quantite_an = cmd.groupby("reference")["quantite"].sum().reindex(articles.index, fill_value=0) / annees
valeur = (quantite_an * articles["prix_achat_eur"]).sort_values(ascending=False)
print(f"Période : {annees:.2f} ans ; valeur de consommation totale : {valeur.sum():,.0f} € par an".replace(",", " "))

# %% [markdown]
# ## 4.2 La courbe de Pareto et les classes ABC
# On cumule les valeurs triées par ordre décroissant. Convention retenue : **A** jusqu'à 80 % de la valeur cumulée, **B** de 80 à 95 %, **C** au-delà.

# %%
part_cumulee = valeur.cumsum() / valeur.sum()
abc = pd.cut(part_cumulee, [0, 0.80, 0.95, np.inf], labels=["A", "B", "C"], include_lowest=True)

synthese_abc = pd.DataFrame({"articles": abc.value_counts().sort_index(),
                             "valeur_eur": valeur.groupby(abc, observed=True).sum().round(0)})
synthese_abc["part_articles"] = synthese_abc["articles"] / synthese_abc["articles"].sum()
synthese_abc["part_valeur"] = synthese_abc["valeur_eur"] / synthese_abc["valeur_eur"].sum()
synthese_abc.round(3)

# %%
x = np.arange(1, len(valeur) + 1) / len(valeur)
plt.figure(figsize=(7, 4))
plt.plot(x * 100, part_cumulee.values * 100, lw=2)
for seuil in (80, 95):
    plt.axhline(seuil, color="grey", lw=0.8, ls="--")
plt.xlabel("part des articles (%)"); plt.ylabel("part cumulée de la valeur (%)")
plt.title("Courbe de Pareto – Horizon Pièces"); plt.tight_layout(); plt.show()
print(f"Les 20 % d'articles les plus importants pèsent {part_cumulee.iloc[int(0.2 * len(valeur)) - 1]:.0%} de la valeur")

# %% [markdown]
# ## 4.3 La variabilité : la classification XYZ
# La valeur ne dit rien de la **prévisibilité**. On mesure la variabilité de la demande hebdomadaire par son **coefficient de variation**
# CV = écart-type / moyenne. Convention retenue : **X** si CV ≤ 0,5 (demande régulière), **Y** si 0,5 < CV ≤ 1, **Z** au-delà (demande erratique).

# %%
hebdo = (cmd.pivot_table(index=pd.Grouper(key="date", freq="W-SUN"), columns="reference",
                         values="quantite", aggfunc="sum", fill_value=0)
            .reindex(columns=articles.index, fill_value=0))
cv = (hebdo.std() / hebdo.mean()).replace(np.inf, np.nan)
xyz = pd.cut(cv, [0, 0.5, 1.0, np.inf], labels=["X", "Y", "Z"], include_lowest=True)
print(xyz.value_counts().sort_index())

# %% [markdown]
# ## 4.4 La matrice ABC × XYZ
# Le croisement donne neuf cases, chacune appelant une politique différente.

# %%
classes = pd.DataFrame({"abc": abc, "xyz": xyz.reindex(abc.index), "valeur_eur": valeur, "cv": cv.reindex(abc.index)})
matrice_n = pd.crosstab(classes["abc"], classes["xyz"])
matrice_v = pd.crosstab(classes["abc"], classes["xyz"], values=classes["valeur_eur"], aggfunc="sum", normalize="all")
print("Nombre d'articles :"); print(matrice_n); print("\nPart de la valeur :"); print(matrice_v.round(3))

# %% [markdown]
# ## 4.5 Les demandes intermittentes (Syntetos, Boylan et Croston, 2005)
# Pour les pièces de rechange, beaucoup de semaines sont à zéro. Deux mesures caractérisent alors la demande :
# l'**intervalle moyen entre demandes** (ADI, en semaines) et le **carré du coefficient de variation des tailles de demande non nulles** (CV²).
# Les seuils ADI = 1,32 et CV² = 0,49 définissent quatre profils : régulier, erratique, intermittent, sporadique (*lumpy*).

# %%
def profil_demande(serie, adi_seuil=1.32, cv2_seuil=0.49):
    non_nulles = serie[serie > 0]
    if len(non_nulles) < 2:
        return pd.Series({"adi": np.nan, "cv2": np.nan, "profil": "insuffisant"})
    adi = len(serie) / len(non_nulles)
    cv2 = (non_nulles.std() / non_nulles.mean()) ** 2
    if adi < adi_seuil:
        profil = "régulier" if cv2 < cv2_seuil else "erratique"
    else:
        profil = "intermittent" if cv2 < cv2_seuil else "sporadique"
    return pd.Series({"adi": adi, "cv2": cv2, "profil": profil})

profils = hebdo.apply(profil_demande).T
classes = classes.join(profils[["adi", "cv2", "profil"]])
pd.crosstab(classes["abc"], classes["profil"])

# %%
couleurs = {"régulier": "#3a6ea5", "erratique": "#e08a2c", "intermittent": "#5b9e5b", "sporadique": "#c0504d"}
plt.figure(figsize=(7, 4.5))
for p, c in couleurs.items():
    s = classes[classes["profil"] == p]
    plt.scatter(s["adi"], s["cv2"], s=12, color=c, label=f"{p} ({len(s)})", alpha=0.7)
plt.axvline(1.32, color="grey", lw=0.8); plt.axhline(0.49, color="grey", lw=0.8)
plt.xscale("log"); plt.xlabel("ADI (semaines, échelle log)"); plt.ylabel("CV² des demandes non nulles")
plt.legend(); plt.title("Profils de demande des 500 articles"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 4.6 Des classes aux politiques de gestion
# Les classes ne servent qu'à décider. Une table de politiques, à discuter avec l'entreprise :

# %%
politique = {
    ("A", "X"): "révision fréquente, prévision statistique, stock de sécurité calculé, suivi hebdomadaire",
    ("A", "Y"): "prévision avec saisonnalité, stock de sécurité calculé, revue mensuelle du paramétrage",
    ("A", "Z"): "suivi individuel, collaboration client/fournisseur, simulation plutôt que formule",
    ("B", "X"): "point de commande automatique, revue trimestrielle",
    ("B", "Y"): "point de commande automatique, revue trimestrielle",
    ("B", "Z"): "méthode de Croston ou simulation, taux de service modéré",
    ("C", "X"): "commandes groupées, gestion simplifiée",
    ("C", "Y"): "commandes groupées, gestion simplifiée",
    ("C", "Z"): "commande à la demande ou stock minimal ; envisager le déréférencement",
}
classes["politique"] = [politique.get((a, x), "") for a, x in zip(classes["abc"], classes["xyz"])]
classes.to_csv("../donnees/classes_articles.csv")
classes[["abc", "xyz", "profil", "valeur_eur", "politique"]].head(8)

# %% [markdown]
# ## Exercices
# **Niveau 1.** Refaites la classification ABC avec les seuils 70 % / 90 %. Combien d'articles changent de classe ?
#
# **Niveau 2.** Classez les articles par **chiffre d'affaires** (prix de vente) au lieu de la valeur de consommation. Les deux classements
# coïncident-ils ? Lequel convient à l'approvisionneur, lequel au commercial ?
#
# **Niveau 3 — Mini-projet.** Comparez la classification XYZ calculée sur la première année et sur la seconde. Quelle proportion d'articles
# change de classe ? Que faut-il en conclure sur la fréquence de mise à jour des classes ?

# %%
# Exercice 1

# %%
# Exercice 2

# %%
# Exercice 3
