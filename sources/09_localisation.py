# %% [markdown]
# # Chapitre 9 — Faut-il ouvrir un second entrepôt ?
#
# **Question de terrain.** Horizon Pièces livre toute la France depuis son entrepôt lyonnais. Les clients du Nord et de l'Ouest
# se plaignent de délais trop longs, et un concurrent promet la livraison le lendemain. La direction envisage un second entrepôt.
# Où le placer ? Combien coûterait-il ? Et surtout : est-ce rentable ?
#
# Ce notebook calcule des distances à partir de coordonnées, cherche le meilleur emplacement « théorique » (centre de gravité, point de Weiszfeld),
# puis résout un **modèle de localisation** en nombres entiers avec PuLP, en intégrant transport, frais fixes et stocks.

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
    return f"{v:,.0f} €".replace(",", " ")

cmd = pd.read_csv("../donnees/commandes_propres.csv", parse_dates=["date"])
clients = pd.read_csv("../donnees/clients.csv").set_index("client")
sites = pd.read_csv("../donnees/sites_candidats.csv").set_index("site")

recent = cmd[cmd["date"] > cmd["date"].max() - pd.DateOffset(months=12)]
volume = recent.groupby("client")["quantite"].sum().reindex(clients.index, fill_value=0)   # unités par an
ca = recent["montant_eur"].sum()
print(f"{len(clients)} clients ; {volume.sum():,} unités livrées en 12 mois ;".replace(",", " "), "chiffre d'affaires", eur(ca))
sites

# %% [markdown]
# ## 9.1 Où sont les clients ?
# Une carte simple : chaque client est un point dont la taille est proportionnelle au volume.
# On corrige l'échelle horizontale par le cosinus de la latitude, sinon la France paraît écrasée.

# %%
def carte(ax, couleurs=None, titre=""):
    ax.scatter(clients["longitude"], clients["latitude"], s=volume / 60, c=couleurs if couleurs is not None else "tab:blue",
               alpha=0.6, edgecolor="white", linewidth=0.5)
    ax.scatter(sites["longitude"], sites["latitude"], marker="s", s=40, color="black")
    for s, ligne in sites.iterrows():
        ax.annotate(s, (ligne["longitude"], ligne["latitude"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_aspect(1 / np.cos(np.radians(46.5)))
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_title(titre)

fig, ax = plt.subplots(figsize=(6, 6))
carte(ax, titre="Clients (taille = volume) et sites candidats (carrés)")
plt.tight_layout(); plt.show()
print(clients.assign(volume=volume).groupby("ville")["volume"].sum().nlargest(8))

# %% [markdown]
# ## 9.2 Des coordonnées aux distances, des distances aux coûts
# La **formule de haversine** donne la distance à vol d'oiseau entre deux points du globe.
# La route est plus longue : on multiplie par un **coefficient de détour**, ici 1,3 (hypothèse à vérifier sur quelques trajets réels).
#
# Grâce au *broadcasting* de NumPy, un seul appel calcule la matrice des 180 × 10 distances.

# %%
def haversine(lat1, lon1, lat2, lon2):
    """Distance à vol d'oiseau en km ; accepte des tableaux NumPy."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

DETOUR = 1.3
dist = pd.DataFrame(DETOUR * haversine(clients["latitude"].to_numpy()[:, None], clients["longitude"].to_numpy()[:, None],
                                       sites["latitude"].to_numpy()[None, :], sites["longitude"].to_numpy()[None, :]),
                    index=clients.index, columns=sites.index)
LYON = "Lyon (existant)"
print(f"Distance routière moyenne pondérée depuis Lyon : {(volume * dist[LYON]).sum() / volume.sum():.0f} km")

# %% [markdown]
# **Calibrer le coût de transport.** Le contrôle de gestion chiffre les livraisons de l'année à 4 % du chiffre d'affaires
# (hypothèse du cas). On en déduit un coût par unité et par kilomètre : le modèle reproduit ainsi la dépense réelle avant de simuler l'avenir.

# %%
cout_livraison_actuel = 0.04 * ca
c_km = cout_livraison_actuel / (volume * dist[LYON]).sum()
print(f"Coût de livraison actuel : {eur(cout_livraison_actuel)} ; soit {c_km * 1000:.2f} € pour 1 000 unités·km")

# %% [markdown]
# **Le service.** Au-delà d'environ 500 km de route, une livraison le lendemain (J+1) devient difficile en messagerie.
# Quelle part du volume Horizon Pièces peut-elle livrer en J+1 depuis Lyon ?

# %%
J1_KM = 500
part_j1_lyon = volume[dist[LYON] <= J1_KM].sum() / volume.sum()
print(f"Part du volume à moins de {J1_KM} km de Lyon : {part_j1_lyon:.0%}")

# %% [markdown]
# ## 9.3 Un seul entrepôt : où serait-il idéal ?
# - Le **centre de gravité** est la moyenne des positions pondérée par les volumes. Simple, il minimise pourtant la somme des
#   distances **au carré**, pas celle des distances.
# - Le point qui minimise la somme pondérée des distances s'obtient par l'**algorithme de Weiszfeld** (Weiszfeld et Plastria, 2009) :
#   on recalcule une moyenne pondérée en divisant chaque poids par la distance au point courant, jusqu'à stabilisation.
#
# On travaille en kilomètres sur un plan (projection simple), ce qui suffit à l'échelle de la France.

# %%
LAT0 = np.radians(46.5)
X = clients["longitude"].to_numpy() * np.cos(LAT0) * 111.2
Y = clients["latitude"].to_numpy() * 111.2
w = volume.to_numpy()

xg, yg = (w * X).sum() / w.sum(), (w * Y).sum() / w.sum()
x, y = xg, yg
for iteration in range(500):
    d = np.hypot(X - x, Y - y) + 1e-9               # + 1e-9 : éviter une division par zéro sur un client
    x_nv, y_nv = (w * X / d).sum() / (w / d).sum(), (w * Y / d).sum() / (w / d).sum()
    if np.hypot(x_nv - x, y_nv - y) < 0.01:          # moins de 10 mètres de déplacement : on s'arrête
        break
    x, y = x_nv, y_nv

def vers_latlon(x, y):
    return y / 111.2, x / (np.cos(LAT0) * 111.2)

def cout_depuis(lat, lon):
    return c_km * (volume.to_numpy() * DETOUR * haversine(clients["latitude"].to_numpy(), clients["longitude"].to_numpy(), lat, lon)).sum()

points = pd.DataFrame({
    "latitude": [sites.loc[LYON, "latitude"], vers_latlon(xg, yg)[0], vers_latlon(x, y)[0]],
    "longitude": [sites.loc[LYON, "longitude"], vers_latlon(xg, yg)[1], vers_latlon(x, y)[1]],
}, index=["Lyon (existant)", "centre de gravité", "point de Weiszfeld"])
points["coût de livraison annuel"] = [cout_depuis(la, lo) for la, lo in zip(points["latitude"], points["longitude"])]
print(f"Weiszfeld : convergence en {iteration} itérations")
points.round({"latitude": 2, "longitude": 2, "coût de livraison annuel": 0})

# %% [markdown]
# ## 9.4 Le modèle de localisation
# On choisit, parmi les sites candidats, lesquels ouvrir (variables binaires y), et l'on affecte chaque client à un site ouvert (variables a).
# Le coût d'un client servi par un site comprend :
# - la **livraison** du site au client ;
# - la **navette** de Lyon vers le site, en camion complet, nettement moins chère par unité (30 % du coût de livraison au km, hypothèse) ;
# - les **frais fixes** annuels du site.
#
# Le **stock** est traité à part : selon la « loi de la racine carrée » (Maister, 1976), le stock de sécurité total croît comme
# la racine carrée du nombre d'entrepôts. On part de la valeur du stock de sécurité calculée au chapitre 7.

# %%
C_NAVETTE = 0.3 * c_km
d_lyon_site = DETOUR * haversine(sites.loc[LYON, "latitude"], sites.loc[LYON, "longitude"], sites["latitude"], sites["longitude"])
cout_affect = volume.to_numpy()[:, None] * (c_km * dist.to_numpy() + C_NAVETTE * d_lyon_site.to_numpy()[None, :])
cout_affect = pd.DataFrame(cout_affect, index=clients.index, columns=sites.index)       # € par an si le client i est servi par le site j

SS_EUR, TAUX_POSSESSION = 128_707, 0.20          # stock de sécurité total (chapitre 7) et taux annuel de possession

def localiser(n_sites=None, service_min=None):
    """Ouvre Lyon + d'autres sites au moindre coût. n_sites : nombre total imposé ; service_min : part minimale du volume en J+1."""
    m = pulp.LpProblem("localisation", pulp.LpMinimize)
    I, J = list(clients.index), list(range(len(sites)))
    y = {j: m.add_variable(f"y_{j}", cat="Binary") for j in J}
    a = {(i, j): m.add_variable(f"a_{i}_{j}", lowBound=0) for i in I for j in J}
    m += (pulp.lpSum(float(cout_affect.at[i, sites.index[j]]) * a[i, j] for i in I for j in J)
          + pulp.lpSum(float(sites["cout_fixe_annuel_eur"].iat[j]) * y[j] for j in J))
    for i in I:
        m += pulp.lpSum(a[i, j] for j in J) == 1                 # chaque client est servi
        for j in J:
            m += a[i, j] <= y[j]                                  # … par un site ouvert
    m += y[0] == 1                                                # Lyon reste ouvert
    if n_sites:
        m += pulp.lpSum(y.values()) == n_sites
    if service_min:
        m += pulp.lpSum(float(volume[i] * (dist.at[i, sites.index[j]] <= J1_KM)) * a[i, j] for i in I for j in J) >= service_min * float(volume.sum())
    res = m.solve(pulp.HiGHS(msg=False))
    assert res.status_str == "Optimal", res.status_str
    ouverts = [sites.index[j] for j in J if y[j].value() > 0.5]
    affect = pd.Series({i: sites.index[max(J, key=lambda j: a[i, j].value())] for i in I})
    return ouverts, affect

def bilan(ouverts, affect):
    d = np.array([dist.at[i, affect[i]] for i in clients.index])
    livraison = c_km * (volume.to_numpy() * d).sum()
    navette = C_NAVETTE * (volume.to_numpy() * d_lyon_site[affect].to_numpy()).sum()
    fixes = sites.loc[ouverts, "cout_fixe_annuel_eur"].sum()
    stock = TAUX_POSSESSION * SS_EUR * (np.sqrt(len(ouverts)) - 1)
    return pd.Series({"sites": " + ".join(ouverts), "livraison": round(livraison), "navette": round(navette), "frais fixes": round(fixes),
                      "surcoût de stock": round(stock), "total": round(livraison + navette + fixes + stock),
                      "part J+1": round(volume[d <= J1_KM].sum() / volume.sum(), 3)})

scenarios = {n: localiser(n_sites=n) for n in (1, 2, 3, 4)}
tableau = pd.DataFrame({f"{n} site(s)": bilan(*scenarios[n]) for n in scenarios}).T
tableau

# %%
t = tableau[["livraison", "navette", "frais fixes", "surcoût de stock"]].astype(float) / 1000
ax = t.plot.bar(stacked=True, figsize=(7, 3.5), rot=0, title="Coût logistique annuel selon le nombre de sites (k€)")
ax.set_ylabel("k€ par an"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 9.5 Le prix du service
# Le coût seul ne justifie pas un second site. Mais la direction veut livrer en J+1 au moins 95 % du volume.
# On ajoute cette exigence au modèle, puis on calcule le **chiffre d'affaires supplémentaire** nécessaire pour la rentabiliser.

# %%
ouverts_s, affect_s = localiser(service_min=0.95)
b_service = bilan(ouverts_s, affect_s)
surcout = b_service["total"] - tableau.loc["1 site(s)", "total"]
taux_marge = 1 - (recent["quantite"] * recent["reference"].map(
    pd.read_csv("../donnees/articles.csv").set_index("reference")["prix_achat_eur"])).sum() / ca
print(b_service)
print(f"\nSurcoût annuel de la promesse J+1 à 95 % : {eur(surcout)}")
print(f"Taux de marge brute : {taux_marge:.1%} → chiffre d'affaires supplémentaire nécessaire : {eur(surcout / taux_marge)} "
      f"({surcout / taux_marge / ca:.1%} du chiffre d'affaires actuel)")

# %%
fig, ax = plt.subplots(figsize=(6, 6))
couleurs = affect_s.map({s: f"C{k}" for k, s in enumerate(ouverts_s)})
carte(ax, couleurs=couleurs, titre="Affectation des clients avec la promesse J+1 à 95 %")
plt.tight_layout(); plt.show()
print(volume.groupby(affect_s).sum().rename("unités par an"))

# %% [markdown]
# ## Exercices
# **Niveau 1.** Refaites le tableau de la section 9.4 avec un coefficient de détour de 1,2 puis de 1,4. Les conclusions changent-elles ?
# Pourquoi le coût de livraison total actuel, lui, ne change-t-il pas ?
#
# **Niveau 2.** Le gazole et les péages augmentent : le coût de livraison au kilomètre progresse de 30 %, la navette aussi.
# À partir de quelle hausse du coût de transport un second site devient-il rentable sans tenir compte du service ? Procédez par analyse paramétrique.
#
# **Niveau 3 — Mini-projet.** Un prestataire propose une **plateforme de transit** à Paris-Nord : pas de stock, 45 000 € par an,
# plus 0,15 € de manutention par unité ; la navette depuis Lyon est quotidienne. Adaptez le modèle pour comparer cette offre au second entrepôt
# (service J+1, coût total), puis rédigez une recommandation d'une demi-page pour la direction.

# %%
# Exercice 1

# %%
# Exercice 2

# %%
# Exercice 3
