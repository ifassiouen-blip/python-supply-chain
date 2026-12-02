# %% [markdown]
# # Chapitre 8 — Comment répartir les achats au moindre coût ?
#
# **Question de terrain.** Horizon Pièces a lancé un appel d'offres pour 2027 : ses cinq fournisseurs ont coté un prix pour chacune des huit familles.
# Combien acheter à chacun, famille par famille, pour payer le moins possible, sans dépasser leurs capacités,
# sans dépendre d'un seul fournisseur par famille, et en gardant au moins la moitié des volumes en Europe ?
#
# Ce notebook pose le problème sous forme de **programme linéaire**, le résout avec PuLP et le solveur HiGHS,
# puis apprend à **lire** la solution : coûts marginaux, scénarios, variables binaires.
#
# Installation : `pip install pulp highspy` (ce chapitre utilise PuLP 4).

# %%
# Sur Google Colab uniquement : récupère les données du livre et installe les bibliothèques manquantes.
# Ailleurs (Jupyter, Anaconda), cette cellule ne fait rien.
import os, sys, subprocess
if "google.colab" in sys.modules:
    if not os.path.exists("../donnees"):
        subprocess.run(["git", "clone", "-q", "https://github.com/ifassiouen-blip/python-supply-chain.git", "/content/python-supply-chain"], check=False)
        os.chdir("/content/python-supply-chain/notebooks")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pulp", "highspy"], check=True)

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pulp

def eur(v):
    """Montant en euros, séparateur de milliers à la française."""
    return f"{v:,.0f} €".replace(",", "\u202f")

print("PuLP", pulp.__version__, "– solveurs disponibles :", pulp.listSolvers(onlyAvailable=True))

cmd = pd.read_csv("../donnees/commandes_propres.csv", parse_dates=["date"])
articles = pd.read_csv("../donnees/articles.csv").set_index("reference")
fournisseurs = pd.read_csv("../donnees/fournisseurs.csv")
fournisseurs["code"] = fournisseurs["fournisseur"].str[:3]          # F01 … F05 : des noms courts pour le modèle
fournisseurs = fournisseurs.set_index("code")
cotations = pd.read_csv("../donnees/cotations_2027.csv")
cotations["code"] = cotations["fournisseur"].str[:3]
fournisseurs

# %% [markdown]
# ## 8.1 Les données du problème
# - **Besoin mensuel par famille** : la demande moyenne des 12 derniers mois (on pourrait prendre la prévision du chapitre 6).
# - **Coût rendu** par famille et fournisseur : prix coté + transport et dédouanement. C'est ce coût, et non le seul prix, qu'il faut comparer.

# %%
recent = cmd[cmd["date"] > cmd["date"].max() - pd.DateOffset(months=12)]
recent = recent.assign(famille=recent["reference"].map(articles["famille"]),
                       code=recent["reference"].map(articles["fournisseur"]).str[:3])
besoin = (recent.groupby("famille")["quantite"].sum() / 12).round(-1)          # unités par mois
print(besoin, "\nTotal :", besoin.sum(), "unités par mois")

prix = cotations.pivot(index="famille", columns="code", values="prix_cote_eur")
cout = prix + fournisseurs["transport_eur_unite"]                               # €/unité, rendu entrepôt
cout.round(2)

# %% [markdown]
# **Et aujourd'hui ?** La répartition actuelle des volumes, valorisée aux cotations 2027, sert de point de comparaison.

# %%
actuel = recent.pivot_table(index="famille", columns="code", values="quantite", aggfunc="sum") / 12
cout_actuel = (actuel * cout).sum().sum()
print("Coût d'achat mensuel avec la répartition actuelle :", eur(cout_actuel))
print("Volumes actuels par fournisseur :", actuel.sum().round(0).to_dict())
part_max_actuelle = (actuel.div(actuel.sum(axis=1), axis=0)).max().max()
print(f"Plus forte part d'un fournisseur dans une famille : {part_max_actuelle:.0%}")

# %% [markdown]
# ## 8.2 Un premier modèle, à deux variables
# On commence petit : la famille Freinage (4 380 unités par mois), achetée à Valence (F03) ou à Tanger (F04).
# Valence peut fournir 3 500 unités de freinage, Tanger 3 000 ; la direction ne veut pas plus de 60 % du volume hors de l'Union européenne.
#
# Les quatre ingrédients de tout programme linéaire :
# 1. les **variables de décision** : combien acheter à chacun (x3, x4) ;
# 2. l'**objectif** : minimiser le coût total ;
# 3. les **contraintes** : couvrir le besoin, respecter les capacités et la règle des 60 % ;
# 4. la **résolution**, confiée au solveur.

# %%
c3, c4 = cout.loc["Freinage", "F03"], cout.loc["Freinage", "F04"]
B = float(besoin["Freinage"])

petit = pulp.LpProblem("freinage", pulp.LpMinimize)
x3 = petit.add_variable("x3", lowBound=0)          # unités achetées à Valence
x4 = petit.add_variable("x4", lowBound=0)          # unités achetées à Tanger
petit += c3 * x3 + c4 * x4                         # la première expression ajoutée est l'objectif
petit += (x3 + x4 == B, "besoin")
petit += (x3 <= 3500, "cap_F03")
petit += (x4 <= 3000, "cap_F04")
petit += (x4 <= 0.6 * B, "hors_UE")
res = petit.solve(pulp.HiGHS(msg=False))
print(res.status_str, f"– Valence : {x3.value():.0f} u, Tanger : {x4.value():.0f} u, coût :", eur(res.objective))
print(f"Coûts rendus : Valence {c3:.2f} €, Tanger {c4:.2f} €")

# %% [markdown]
# Avec deux variables, on peut **voir** le problème : la contrainte de besoin est une droite, les autres limitent le segment utilisable,
# et le solveur choisit l'extrémité la moins chère. Un programme linéaire a toujours une solution optimale sur un « coin » de la zone admissible.

# %%
xs = np.linspace(0, 4500, 200)
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.plot(xs, B - xs, label="x3 + x5 = besoin")
ax.axvline(3500, color="grey", ls="--", label="capacité Valence")
ax.axhline(3000, color="grey", ls=":", label="capacité Tanger")
ax.axhline(0.6 * B, color="tab:red", ls="-.", label="60 % maximum hors UE")
seg = (xs >= B - min(3000, 0.6 * B)) & (xs <= 3500)
ax.plot(xs[seg], B - xs[seg], lw=6, alpha=0.4, color="tab:green", label="solutions admissibles")
ax.plot(x3.value(), x4.value(), "o", ms=10, color="black", label="optimum")
ax.set_xlabel("x3 : unités achetées à Valence"); ax.set_ylabel("x4 : unités achetées à Tanger")
ax.set_xlim(0, 4500); ax.set_ylim(0, 4500); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 8.3 Le modèle complet : 8 familles × 5 fournisseurs
# - **Variables** : x[f, s], unités de la famille f achetées au fournisseur s chaque mois (40 variables).
# - **Objectif** : minimiser la somme des coûts rendus.
# - **Contraintes** :
#   - besoin : pour chaque famille, la somme des achats égale le besoin ;
#   - capacité : pour chaque fournisseur, la somme de ses ventes reste sous sa capacité mensuelle ;
#   - risque : aucun fournisseur ne dépasse une part `part_max` d'une famille ;
#   - Europe : les fournisseurs de l'Union européenne assurent au moins `part_ue` du volume total.
#
# On enferme le modèle dans une fonction : on pourra le relancer avec d'autres coûts, capacités ou règles.

# %%
def repartir(cout, capacite, besoin, part_max=0.5, part_ue=0.5):
    """Répartition des achats au moindre coût. Renvoie (résultat du solveur, problème, tableau des quantités)."""
    m = pulp.LpProblem("achats", pulp.LpMinimize)
    x = {(f, s): m.add_variable(f"x_{f}_{s}", lowBound=0) for f in besoin.index for s in capacite.index}
    m += pulp.lpSum(float(cout.loc[f, s]) * x[f, s] for f, s in x)
    for f in besoin.index:
        m += (pulp.lpSum(x[f, s] for s in capacite.index) == float(besoin[f]), f"besoin_{f}")
        for s in capacite.index:
            m += (x[f, s] <= part_max * float(besoin[f]), f"risque_{f}_{s}")
    for s in capacite.index:
        m += (pulp.lpSum(x[f, s] for f in besoin.index) <= float(capacite[s]), f"capacite_{s}")
    ue = fournisseurs.index[fournisseurs["union_europeenne"]]
    m += (pulp.lpSum(x[f, s] for f in besoin.index for s in ue) >= part_ue * float(besoin.sum()), "europe")
    res = m.solve(pulp.HiGHS(msg=False))
    if res.status_str != "Optimal":
        return res, m, None
    q = pd.DataFrame({s: {f: x[f, s].value() for f in besoin.index} for s in capacite.index}).round(0) + 0.0
    return res, m, q

capacite = fournisseurs["capacite_mensuelle"]
res, modele, q = repartir(cout, capacite, besoin)
print(res.status_str, "– coût mensuel optimal :", eur(res.objective))
gain = cout_actuel - res.objective
print(f"Gain par rapport à la répartition actuelle : {eur(gain)} par mois, soit {eur(12 * gain)} par an ({gain / cout_actuel:.1%})")
q

# %%
bilan = pd.DataFrame({"volume optimal": q.sum(), "volume actuel": actuel.sum().round(0), "capacité": capacite})
bilan["taux d'utilisation"] = (bilan["volume optimal"] / bilan["capacité"]).round(2)
bilan

# %% [markdown]
# **Toujours vérifier la solution** avant de la présenter : besoins couverts, capacités respectées, règles tenues.
# Un modèle mal écrit peut être « optimal » et absurde.

# %%
assert np.allclose(q.sum(axis=1), besoin), "besoin non couvert"
assert (q.sum() <= capacite + 1e-6).all(), "capacité dépassée"
assert (q.div(besoin, axis=0) <= 0.5 + 1e-6).all().all(), "règle de risque violée"
part_ue = q[fournisseurs.index[fournisseurs["union_europeenne"]]].sum().sum() / besoin.sum()
print(f"Contrôles passés. Part européenne : {part_ue:.1%}")

# %% [markdown]
# ## 8.4 Lire la solution : ce que valent les contraintes
# Pour chaque contrainte, le solveur fournit une **valeur duale** (`pi`), ou **coût marginal** : de combien le coût optimal change
# si l'on relâche la contrainte d'une unité. Une contrainte non saturée a un coût marginal nul.
# - pour une **capacité** : ce que rapporterait une unité de capacité en plus (négatif ici, puisque le coût baisse) ;
# - pour un **besoin** : ce que coûte une unité de plus à acheter dans la famille ;
# - pour la **règle européenne** : ce que coûte la règle, par unité exigée en plus.

# %%
duales = pd.Series({c.name: c.pi for c in modele.constraints()})
print("Coût marginal d'une unité de besoin en plus (€) :")
print(duales.filter(like="besoin_").round(2))
print("\nCapacités et règle européenne (€ par unité) :")
print(duales.filter(regex="capacite_|europe").round(2))

# %% [markdown]
# Un coût marginal n'est valable que **dans un certain intervalle** : au-delà, la base optimale change.
# Le plus sûr est de relancer le modèle pour une série de valeurs : c'est l'**analyse paramétrique**.

# %%
valeurs = range(5500, 9001, 500)
couts_v = []
for v in valeurs:
    cap = capacite.copy(); cap["F03"] = v
    couts_v.append(repartir(cout, cap, besoin)[0].objective)
gain_v = pd.Series(res.objective - np.array(couts_v), index=list(valeurs), name="gain mensuel (€)")
print(gain_v.round(0))
ax = gain_v.plot(marker="o", figsize=(6, 3), title="Gain si Valence augmente sa capacité")
ax.set_xlabel("capacité mensuelle de Valence (unités)"); ax.set_ylabel("€ par mois"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Le prix de la diversification.** La règle des 50 % protège contre la défaillance d'un fournisseur. Combien coûte-t-elle ?

# %%
prix_regle = pd.Series({p: repartir(cout, capacite, besoin, part_max=p)[0].objective for p in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0)})
print((prix_regle - prix_regle[1.0]).round(0).rename("surcoût mensuel par rapport à « sans règle » (€)"))

# %% [markdown]
# ## 8.5 Scénario : Istanbul augmente ses prix de 10 %
# Une variation de change ou une hausse des matières premières rend Istanbul plus cher. Faut-il tout revoir ?

# %%
cout_h = cout.copy()
cout_h["F05"] = prix["F05"] * 1.10 + fournisseurs.loc["F05", "transport_eur_unite"]
res_h, _, q_h = repartir(cout_h, capacite, besoin)
comparaison = pd.DataFrame({"avant": q.sum(), "après hausse": q_h.sum()})
print(comparaison)
print(f"Surcoût : {eur(res_h.objective - res.objective)} par mois ; sans changer la répartition, il aurait été de "
      f"{eur((q['F05'] * prix['F05'] * 0.10).sum())}")

# %% [markdown]
# ## 8.6 Variables binaires : frais fixes et rationalisation du panel
# Deux décisions ne sont pas continues :
# - **garder ou non un fournisseur** : chaque fournisseur retenu coûte des frais fixes de suivi (audits, qualité, administration) ;
# - **limiter à deux le nombre de fournisseurs par famille**, pour simplifier la gestion.
#
# On ajoute des variables **binaires** (0 ou 1) : y[s] = 1 si le fournisseur s est retenu, z[f, s] = 1 s'il livre la famille f.
# Le lien entre quantités et binaires se fait par `x[f, s] <= part_max × besoin[f] × z[f, s]` : si z = 0, rien ne peut être acheté.
# Le problème devient un **programme linéaire en nombres entiers** : HiGHS le résout par séparation et évaluation.

# %%
def repartir_panel(cout, capacite, besoin, part_max=0.5, part_ue=0.5, max_par_famille=None):
    m = pulp.LpProblem("panel", pulp.LpMinimize)
    S, Fm = capacite.index, besoin.index
    x = {(f, s): m.add_variable(f"x_{f}_{s}", lowBound=0) for f in Fm for s in S}
    z = {(f, s): m.add_variable(f"z_{f}_{s}", cat="Binary") for f in Fm for s in S}
    y = {s: m.add_variable(f"y_{s}", cat="Binary") for s in S}
    fixes = fournisseurs["frais_fixes_mensuels_eur"]
    m += pulp.lpSum(float(cout.loc[f, s]) * x[f, s] for f, s in x) + pulp.lpSum(float(fixes[s]) * y[s] for s in S)
    for f in Fm:
        m += pulp.lpSum(x[f, s] for s in S) == float(besoin[f])
        if max_par_famille:
            m += pulp.lpSum(z[f, s] for s in S) <= max_par_famille
        for s in S:
            m += x[f, s] <= part_max * float(besoin[f]) * z[f, s]
            m += z[f, s] <= y[s]
    for s in S:
        m += pulp.lpSum(x[f, s] for f in Fm) <= float(capacite[s]) * y[s]
    ue = fournisseurs.index[fournisseurs["union_europeenne"]]
    m += pulp.lpSum(x[f, s] for f in Fm for s in ue) >= part_ue * float(besoin.sum())
    res = m.solve(pulp.HiGHS(msg=False))
    q = pd.DataFrame({s: {f: x[f, s].value() for f in Fm} for s in S}).round(0) + 0.0
    return res, q

fixes_total = fournisseurs["frais_fixes_mensuels_eur"].sum()
res_p, q_p = repartir_panel(cout, capacite, besoin)
res_2, q_2 = repartir_panel(cout, capacite, besoin, max_par_famille=2)
panel = pd.DataFrame({
    "coût total mensuel (€)": [res.objective + fixes_total, res_p.objective, res_2.objective],
    "fournisseurs retenus": [(q.sum() > 0).sum(), (q_p.sum() > 0).sum(), (q_2.sum() > 0).sum()],
    "couples famille-fournisseur": [(q > 0).sum().sum(), (q_p > 0).sum().sum(), (q_2 > 0).sum().sum()],
}, index=["linéaire + frais fixes", "binaire : frais fixes", "binaire : 2 fournisseurs max par famille"]).round(0)
panel

# %%
print("Répartition avec deux fournisseurs au plus par famille :")
q_2

# %% [markdown]
# ## Exercices
# **Niveau 1.** Le service achats envisage de tolérer 60 % au lieu de 50 % chez un même fournisseur pour les seules familles Freinage et Filtration.
# Modifiez la fonction pour accepter une part maximale par famille, puis chiffrez le gain mensuel.
#
# **Niveau 2.** Lyon (F01) propose 1 500 unités de capacité supplémentaires par mois, contre un forfait de 900 € par mois.
# Utilisez d'abord la valeur duale de sa capacité, puis vérifiez en relançant le modèle. L'offre est-elle intéressante ?
#
# **Niveau 3 — Mini-projet.** Istanbul devient indisponible pendant un trimestre, au moment où la demande augmente de 10 %.
# Le modèle a-t-il encore une solution ? Si non, ajoutez un **achat de dépannage** sur le marché (35 % plus cher que le meilleur coût rendu de la famille),
# donnez le plan d'achat et son surcoût, et rédigez une note d'une demi-page pour la direction.

# %%
# Exercice 1

# %%
# Exercice 2

# %%
# Exercice 3
