# %% [markdown]
# # Chapitre 6 — Combien allons-nous vendre ?
#
# **Question de terrain.** Pour commander à temps, l'approvisionneur d'Horizon Pièces doit estimer la demande des semaines à venir.
# Quelle méthode de prévision choisir ? Comment savoir si une prévision est bonne ? Que faire des articles vendus une semaine sur trois ?
#
# Ce notebook construit les méthodes pas à pas (naïve, moyenne mobile, lissage exponentiel, coefficients saisonniers, Croston),
# les **évalue honnêtement** sur des semaines que le modèle n'a pas vues, puis industrialise la prévision pour tous les articles A.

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
classes = pd.read_csv("../donnees/classes_articles.csv", index_col="reference")      # chapitre 4

hebdo = (cmd.pivot_table(index=pd.Grouper(key="date", freq="W-SUN"), columns="reference",
                         values="quantite", aggfunc="sum", fill_value=0)
            .reindex(columns=articles.index, fill_value=0))
print(hebdo.shape, "→ semaines × références")

# %% [markdown]
# ## 6.1 La règle d'or : évaluer sur des données que le modèle n'a pas vues
# On coupe l'historique en deux : **78 semaines d'apprentissage** pour régler les méthodes, **26 semaines de test** pour les juger.
# Sur la période de test, chaque prévision est faite **une semaine à l'avance**, avec les seules données connues à ce moment-là.

# %%
N_APP = 78
ref = "HP-0264"                                   # l'article A le plus important (chapitre 4)
y = hebdo[ref]
app, test = y.iloc[:N_APP], y.iloc[N_APP:]
print(f"Apprentissage : {app.index[0]:%d/%m/%Y} → {app.index[-1]:%d/%m/%Y} ; test : {test.index[0]:%d/%m/%Y} → {test.index[-1]:%d/%m/%Y}")

ax = y.plot(figsize=(10, 3), label="demande")
ax.axvline(test.index[0], color="grey", ls="--"); ax.set_title(f"Demande hebdomadaire – {ref}"); ax.set_xlabel("")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6.2 Deux méthodes de référence
# - **Naïve** : la prévision de la semaine prochaine est la demande de cette semaine.
# - **Moyenne mobile sur k semaines** : la moyenne des k dernières semaines.
#
# `shift(1)` décale la série d'une semaine : la prévision de la semaine t n'utilise que les semaines jusqu'à t − 1.

# %%
prev_naive = y.shift(1)
prev_mm4 = y.rolling(4).mean().shift(1)
prev_mm8 = y.rolling(8).mean().shift(1)

# %% [markdown]
# ## 6.3 Mesurer l'erreur
# Pour une erreur e = réel − prévu :
# - **MAE** : erreur absolue moyenne, dans l'unité de la demande ;
# - **RMSE** : racine de l'erreur quadratique moyenne, qui pénalise davantage les grosses erreurs ;
# - **biais** : erreur moyenne ; positif = on sous-prévoit en moyenne (risque de rupture) ;
# - **MAPE** : erreur absolue moyenne en pourcentage ; **inutilisable dès qu'une semaine est à zéro** ;
# - **MASE** (Hyndman et Koehler, 2006) : MAE divisée par la MAE de la méthode naïve sur l'apprentissage. Sous 1, on bat la méthode naïve.

# %%
def erreurs(reel, prevu, apprentissage):
    e = reel - prevu
    echelle = apprentissage.diff().abs().mean()          # MAE de la méthode naïve en apprentissage
    mape = (e.abs() / reel).mean() if (reel > 0).all() else np.nan
    return pd.Series({"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()), "biais": e.mean(),
                      "MAPE": mape, "MASE": e.abs().mean() / echelle})

comparaison = pd.DataFrame({
    "naïve": erreurs(test, prev_naive[test.index], app),
    "moyenne mobile 4": erreurs(test, prev_mm4[test.index], app),
    "moyenne mobile 8": erreurs(test, prev_mm8[test.index], app),
}).T
comparaison.round(3)

# %% [markdown]
# ## 6.4 Le lissage exponentiel simple
# La prévision est une moyenne pondérée de la dernière demande et de la dernière prévision :
#
# $$\hat y_{t+1} = \alpha\, y_t + (1 - \alpha)\, \hat y_t \qquad 0 < \alpha \le 1$$
#
# Un α proche de 1 réagit vite (proche de la méthode naïve), un α petit lisse fortement. On l'écrit d'abord à la main, pour comprendre.

# %%
def lissage_simple(y, alpha, depart=None):
    """Prévisions à une période du lissage exponentiel simple (même index que y)."""
    prev = np.empty(len(y))
    prev[0] = y.iloc[:8].mean() if depart is None else depart     # initialisation : moyenne des 8 premières périodes
    for t in range(1, len(y)):
        prev[t] = alpha * y.iloc[t - 1] + (1 - alpha) * prev[t - 1]
    return pd.Series(prev, index=y.index)

# Choix de α : celui qui minimise l'erreur quadratique sur l'APPRENTISSAGE seulement
grille = np.round(np.arange(0.05, 1.0, 0.05), 2)
mse_app = {a: ((app - lissage_simple(app, a)) ** 2).iloc[8:].mean() for a in grille}
alpha_opt = min(mse_app, key=mse_app.get)
print(f"α optimal sur l'apprentissage : {alpha_opt}")

prev_les = lissage_simple(y, alpha_opt)
comparaison.loc[f"lissage simple (α = {alpha_opt})"] = erreurs(test, prev_les[test.index], app)
comparaison.round(3)

# %%
ax = test.plot(figsize=(10, 3.5), label="demande réelle", color="black", lw=1.5)
prev_naive[test.index].plot(ax=ax, label="naïve", alpha=0.6)
prev_les[test.index].plot(ax=ax, label=f"lissage simple α = {alpha_opt}", lw=2)
ax.legend(); ax.set_title("Période de test : prévisions à une semaine"); ax.set_xlabel("")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6.5 La saisonnalité : coefficients saisonniers
# Certaines familles ont une saison : l'électrique (batteries) en hiver, l'éclairage en été. On travaille ici au **mois**, pour la famille Électrique.
# Méthode classique en trois temps : (1) calculer sur la première année un **coefficient saisonnier** par mois (demande du mois ÷ moyenne mensuelle) ;
# (2) **désaisonnaliser** la série, la prévoir par lissage ; (3) **resaisonnaliser** la prévision.

# %%
fam = articles["famille"]
mensuel = cmd.groupby([cmd["date"].dt.to_period("M"), cmd["reference"].map(fam)])["quantite"].sum().unstack()
elec = mensuel["Électrique"]
an1, an2 = elec.iloc[:12], elec.iloc[12:]
coef = an1 / an1.mean()
coef.index = coef.index.month
print("Coefficients saisonniers (année 1) :"); print(coef.round(2).to_dict())

# Prévision de l'année 2, mois par mois, avec les seules données passées
cs = elec.index.month.map(coef).to_numpy()
desais = elec / cs
prev_desais = lissage_simple(desais, 0.3, depart=desais.iloc[:12].mean())
prev_saison = prev_desais * cs
prev_sans_saison = lissage_simple(elec, 0.3, depart=elec.iloc[:12].mean())

saison = pd.DataFrame({
    "lissage sans saisonnalité": erreurs(an2, prev_sans_saison.iloc[12:], an1),
    "avec coefficients saisonniers": erreurs(an2, prev_saison.iloc[12:], an1),
}).T
saison.round(3)

# %%
ax = elec.plot(figsize=(10, 3.5), label="demande réelle", color="black", marker="o", lw=1.2)
prev_sans_saison.iloc[12:].plot(ax=ax, label="sans saisonnalité", ls="--")
prev_saison.iloc[12:].plot(ax=ax, label="avec coefficients saisonniers", lw=2)
ax.legend(); ax.set_title("Famille Électrique : demande mensuelle (unités) et prévisions de l'année 2"); ax.set_xlabel("")
plt.tight_layout(); plt.show()

# %% [markdown]
# > **Pour aller plus loin.** La méthode de Holt-Winters intègre tendance et saisonnalité dans un seul modèle ; elle est disponible dans la bibliothèque
# > `statsmodels` (`ExponentialSmoothing`). Elle demande au moins deux saisons complètes pour s'initialiser : avec 24 mois d'historique,
# > on peut l'ajuster mais pas l'évaluer honnêtement. Les coefficients saisonniers restent alors le bon choix.

# %%
from statsmodels.tsa.holtwinters import ExponentialSmoothing
hw = ExponentialSmoothing(elec.to_timestamp(), trend=None, seasonal="mul", seasonal_periods=12).fit()
print("Prévision Holt-Winters des 6 prochains mois (unités) :")
print(hw.forecast(6).round(0).to_string())

# %% [markdown]
# ## 6.6 La demande intermittente : la méthode de Croston
# Pour un article vendu une semaine sur trois, le lissage simple oscille sans cesse. Croston (1972) prévoit séparément
# la **taille** des demandes non nulles et l'**intervalle** entre deux demandes ; la prévision par semaine est leur rapport.
# Syntetos et Boylan (2005) ont montré que ce rapport est biaisé et proposé de le corriger par le facteur (1 − α/2) : c'est la méthode **SBA**.

# %%
def croston(y, alpha=0.1, sba=False):
    """Prévisions à une période (méthode de Croston, ou SBA si sba=True)."""
    prev = np.full(len(y), np.nan)
    taille = intervalle = None
    attente = 1
    for t in range(len(y)):
        if taille is not None:
            f = taille / intervalle
            prev[t] = f * (1 - alpha / 2) if sba else f
        if y.iloc[t] > 0:
            if taille is None:                          # première demande : initialisation
                taille, intervalle = y.iloc[t], attente
            else:
                taille = alpha * y.iloc[t] + (1 - alpha) * taille
                intervalle = alpha * attente + (1 - alpha) * intervalle
            attente = 1
        else:
            attente += 1
    return pd.Series(prev, index=y.index)

intermittents = classes[(classes["profil"] == "intermittent") & (classes["abc"] == "B")].sort_values("valeur_eur", ascending=False)
ref_i = intermittents.index[0]
yi = hebdo[ref_i]; app_i, test_i = yi.iloc[:N_APP], yi.iloc[N_APP:]
print(f"Article intermittent étudié : {ref_i} – semaines sans vente : {(yi == 0).mean():.0%}")

inter = pd.DataFrame({
    "naïve": erreurs(test_i, yi.shift(1)[test_i.index], app_i),
    "lissage simple (α = 0,1)": erreurs(test_i, lissage_simple(yi, 0.1)[test_i.index], app_i),
    "Croston (α = 0,1)": erreurs(test_i, croston(yi, 0.1)[test_i.index], app_i),
    "SBA (α = 0,1)": erreurs(test_i, croston(yi, 0.1, sba=True)[test_i.index], app_i),
}).T
inter.round(3)

# %% [markdown]
# La MAPE est vide : avec des semaines à zéro, elle est infinie. C'est pourquoi on compare ici par la MASE et le biais.

# %% [markdown]
# ## 6.7 Industrialiser : une méthode par article, choisie sans tricher
# On veut retenir, pour chaque article A, la méthode la plus précise. **Mais le choix ne doit pas se faire sur la période de test** :
# ce serait régler le modèle sur les données qui servent à le juger, et l'erreur annoncée serait trop optimiste.
# On découpe donc l'historique en trois : 52 semaines pour régler α, les 26 suivantes (**validation**) pour choisir la méthode,
# les 26 dernières (**test**) pour mesurer l'erreur à laquelle s'attendre. On produit enfin la prévision des semaines à venir.

# %%
N_REG = 52

def evaluer(ref):
    y = hebdo[ref]
    reg, valid, test = y.iloc[:N_REG], y.iloc[N_REG:N_APP], y.iloc[N_APP:]
    mse = {a: ((reg - lissage_simple(reg, a)) ** 2).iloc[8:].mean() for a in grille}
    a_opt = min(mse, key=mse.get)
    candidats = {"naïve": y.shift(1), "moyenne mobile 8": y.rolling(8).mean().shift(1), "lissage simple": lissage_simple(y, a_opt)}
    mase_valid = {m: erreurs(valid, p[valid.index], reg)["MASE"] for m, p in candidats.items()}
    choix = min(mase_valid, key=mase_valid.get)
    app = y.iloc[:N_APP]
    mase_test = erreurs(test, candidats[choix][test.index], app)["MASE"]
    mase_naive = erreurs(test, candidats["naïve"][test.index], app)["MASE"]
    niveau = {"naïve": y.iloc[-1], "moyenne mobile 8": y.iloc[-8:].mean(),
              "lissage simple": a_opt * y.iloc[-1] + (1 - a_opt) * candidats["lissage simple"].iloc[-1]}[choix]
    return pd.Series({"methode": choix, "alpha": a_opt, "MASE_test": mase_test,
                      "MASE_test_naive": mase_naive, "prevision_hebdo": round(niveau, 1)})

articles_A = classes.index[classes["abc"] == "A"]
resultats = pd.DataFrame({r: evaluer(r) for r in articles_A}).T
resultats[["MASE_test", "MASE_test_naive"]] = resultats[["MASE_test", "MASE_test_naive"]].astype(float)
print(resultats["methode"].value_counts())
print(f"MASE médiane sur le test – méthode retenue : {resultats['MASE_test'].median():.2f} ; naïve : {resultats['MASE_test_naive'].median():.2f}")
print(f"Articles où la méthode retenue bat la naïve sur le test : {(resultats['MASE_test'] < resultats['MASE_test_naive']).mean():.0%}")
resultats.to_csv("../donnees/previsions_articles_A.csv")
resultats.head()

# %% [markdown]
# ## Exercices
# **Niveau 1.** Pour HP-0264, calculez la MAE de la moyenne mobile sur 2, 4, 8, 12 et 16 semaines. Une moyenne plus longue est-elle toujours meilleure ? Dans quel cas ne le serait-elle pas ?
#
# **Niveau 2.** Toujours pour HP-0264, tracez la MAE du lissage simple sur la période de test en fonction de α (de 0,05 à 0,95).
# Le α choisi sur l'apprentissage est-il aussi le meilleur sur le test ? Qu'en conclure sur le risque de régler un modèle sur les données de test ?
#
# **Niveau 3 — Mini-projet.** Appliquez la méthode des coefficients saisonniers à la famille Éclairage. Comparez-la au lissage sans saisonnalité,
# puis rédigez une note d'une demi-page pour l'approvisionneur : quelle méthode retenir pour quelle famille, et pourquoi.

# %%
# Exercice 1

# %%
# Exercice 2

# %%
# Exercice 3
