# %% [markdown]
# # Chapitre 10 — Quelle tournée de livraison ?
#
# **Question de terrain.** Horizon Pièces livre elle-même, avec ses camionnettes, les 38 clients situés à moins de 150 km de route de Lyon.
# Chaque matin, le responsable de quai compose les tournées à la main. Peut-on faire moins de kilomètres ?
# Combien de camionnettes faut-il vraiment ?
#
# Ce notebook construit une tournée unique (problème du voyageur de commerce), l'améliore par 2-opt, la compare aux heuristiques de NetworkX,
# puis répartit les clients entre plusieurs véhicules avec l'**algorithme des économies de Clarke et Wright**.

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
import networkx as nx
from networkx.algorithms import approximation as approx

cmd = pd.read_csv("../donnees/commandes_propres.csv", parse_dates=["date"])
clients = pd.read_csv("../donnees/clients.csv").set_index("client")

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

DETOUR = 1.3
DEPOT = (45.73, 4.93)                      # entrepôt de Lyon (chapitre 9)
d_depot = DETOUR * haversine(*DEPOT, clients["latitude"], clients["longitude"])
regionaux = clients.index[d_depot <= 150]
print(len(regionaux), "clients régionaux :", clients.loc[regionaux, "ville"].value_counts().to_dict())

# %% [markdown]
# **Les règles du jeu** (hypothèses du cas) : vitesse moyenne 55 km/h, 12 minutes par arrêt, 150 unités au plus par camionnette,
# 8 heures de travail au plus par tournée. Coût : 0,45 € par kilomètre, plus 260 € par camionnette et par jour (chauffeur et véhicule).

# %%
VITESSE, ARRET, CAPACITE, DUREE_MAX = 55, 12, 150, 480      # km/h, min, unités, min
COUT_KM, COUT_VEHICULE = 0.45, 260                           # €

def donnees_du_jour(date):
    """Quantités à livrer par client et matrice des distances (dépôt inclus) pour une date."""
    q = cmd[(cmd["date"] == date) & cmd["client"].isin(regionaux)].groupby("client")["quantite"].sum()
    pts = pd.concat([pd.DataFrame({"latitude": [DEPOT[0]], "longitude": [DEPOT[1]]}, index=["DEPOT"]),
                     clients.loc[q.index, ["latitude", "longitude"]]])
    la, lo = pts["latitude"].to_numpy(), pts["longitude"].to_numpy()
    D = pd.DataFrame(DETOUR * haversine(la[:, None], lo[:, None], la[None, :], lo[None, :]), index=pts.index, columns=pts.index)
    return q, D, pts

q, D, pts = donnees_du_jour("2026-11-27")
print(f"Vendredi 27 novembre 2026 : {len(q)} clients à livrer, {q.sum()} unités")

def longueur(tournee):
    return sum(D.at[a, b] for a, b in zip(tournee[:-1], tournee[1:]))

def duree(tournee):
    """Durée en minutes : conduite + arrêts (le dépôt n'est pas un arrêt)."""
    return longueur(tournee) / VITESSE * 60 + ARRET * (len(tournee) - 2)

# %% [markdown]
# ## 10.1 Une seule tournée : le voyageur de commerce
# Visiter tous les clients et revenir au dépôt par le chemin le plus court : c'est le **problème du voyageur de commerce**.
# Le nombre de tournées possibles explose (30 clients : plus de 10^30 ordres de visite) ; on utilise des **heuristiques**.
#
# **Plus proche voisin.** Partir du dépôt, aller toujours au client non visité le plus proche. Rapide, intuitif… et souvent mauvais en fin de tournée.

# %%
def plus_proche_voisin(a_visiter):
    tournee, reste = ["DEPOT"], set(a_visiter)
    while reste:
        suivant = min(reste, key=lambda k: D.at[tournee[-1], k])
        tournee.append(suivant); reste.remove(suivant)
    return tournee + ["DEPOT"]

t_ppv = plus_proche_voisin(q.index)
print(f"Plus proche voisin : {longueur(t_ppv):.0f} km, {duree(t_ppv) / 60:.1f} heures")

# %% [markdown]
# **2-opt** (Croes, 1958). On prend deux arêtes de la tournée, on les supprime et on reconnecte en inversant le segment intermédiaire.
# Si la tournée raccourcit, on garde. On recommence jusqu'à ce qu'aucun échange n'améliore plus. Une tournée qui se croise n'est jamais optimale :
# le 2-opt supprime précisément ces croisements.

# %%
def deux_opt(tournee):
    t = list(tournee)
    ameliore = True
    while ameliore:
        ameliore = False
        for i in range(1, len(t) - 2):
            for j in range(i + 1, len(t) - 1):
                a, b, c, d = t[i - 1], t[i], t[j], t[j + 1]
                if D.at[a, c] + D.at[b, d] < D.at[a, b] + D.at[c, d] - 1e-9:
                    t[i:j + 1] = t[i:j + 1][::-1]            # inverser le segment b … c
                    ameliore = True
    return t

t_2opt = deux_opt(t_ppv)
print(f"Après 2-opt : {longueur(t_2opt):.0f} km ({longueur(t_2opt) / longueur(t_ppv) - 1:+.0%})")

# %% [markdown]
# **Et NetworkX ?** La bibliothèque propose des heuristiques prêtes à l'emploi sur un graphe complet pondéré par les distances,
# dont celle de Christofides, qui garantit une tournée au plus 1,5 fois plus longue que l'optimum (Christofides, 2022).

# %%
G = nx.Graph()
for a in D.index:
    for b in D.index:
        if a < b:
            G.add_edge(a, b, weight=D.at[a, b])

comparaison = {"plus proche voisin": longueur(t_ppv), "plus proche voisin + 2-opt": longueur(t_2opt)}
for nom, methode in [("NetworkX – glouton", approx.greedy_tsp), ("NetworkX – Christofides", approx.christofides)]:
    t = approx.traveling_salesman_problem(G, method=methode)
    t = t[t.index("DEPOT"):-1] + t[:t.index("DEPOT")] + ["DEPOT"]     # faire commencer la tournée au dépôt
    comparaison[nom] = longueur(t)
    comparaison[nom + " + 2-opt"] = longueur(deux_opt(t))
pd.Series(comparaison, name="km").round(0).sort_values()

# %% [markdown]
# Une seule tournée de plus de 13 heures est impossible : il faut plusieurs camionnettes.

# %% [markdown]
# ## 10.2 Plusieurs camionnettes
# **La méthode du responsable de quai.** Il suit la tournée ci-dessus et lance une nouvelle camionnette dès que la capacité ou les 8 heures seraient dépassées.

# %%
def decouper(tournee):
    tournees, courante, charge = [], ["DEPOT"], 0
    for k in tournee[1:-1]:
        if charge + q[k] > CAPACITE or duree(courante + [k, "DEPOT"]) > DUREE_MAX:
            tournees.append(courante + ["DEPOT"]); courante, charge = ["DEPOT", k], q[k]
        else:
            courante.append(k); charge += q[k]
    return tournees + [courante + ["DEPOT"]]

def resume(tournees):
    t = pd.DataFrame({"clients": [len(r) - 2 for r in tournees], "unités": [int(q[r[1:-1]].sum()) for r in tournees],
                      "km": [round(longueur(r)) for r in tournees], "heures": [round(duree(r) / 60, 1) for r in tournees]})
    t.index = [f"camionnette {i + 1}" for i in range(len(tournees))]
    return t

manuel = decouper(t_2opt)
resume(manuel)

# %% [markdown]
# **L'algorithme des économies** (Clarke et Wright, 1964). On part d'un aller-retour par client. Réunir les tournées de i et de j
# économise la distance s(i, j) = d(dépôt, i) + d(dépôt, j) − d(i, j). On examine les paires par économie décroissante,
# et l'on fusionne deux tournées quand i et j sont à leurs extrémités et que la capacité et la durée restent respectées.

# %%
def clarke_wright(q):
    tournees = {i: ["DEPOT", i, "DEPOT"] for i in q.index}     # une tournée par client, repérée par un identifiant
    tournee_de = {i: i for i in q.index}
    charge = {i: q[i] for i in q.index}
    economies = sorted(((D.at["DEPOT", i] + D.at["DEPOT", j] - D.at[i, j], i, j)
                        for i in q.index for j in q.index if i < j), reverse=True)
    for s, i, j in economies:
        ri, rj = tournee_de[i], tournee_de[j]
        if ri == rj:
            continue
        A, B = tournees[ri], tournees[rj]
        if A[-2] == i and B[1] == j:   nouvelle = A[:-1] + B[1:]                              # … i | j …
        elif A[1] == i and B[-2] == j: nouvelle = B[:-1] + A[1:]                              # … j | i …
        elif A[-2] == i and B[-2] == j: nouvelle = A[:-1] + B[1:-1][::-1] + ["DEPOT"]         # retourner B
        elif A[1] == i and B[1] == j:  nouvelle = ["DEPOT"] + A[1:-1][::-1] + B[1:]           # retourner A
        else:
            continue                                                                          # i ou j au milieu d'une tournée
        if charge[ri] + charge[rj] > CAPACITE or duree(nouvelle) > DUREE_MAX:
            continue
        tournees[ri], charge[ri] = nouvelle, charge[ri] + charge[rj]
        del tournees[rj], charge[rj]
        for k in nouvelle[1:-1]:
            tournee_de[k] = ri
    return [deux_opt(t) for t in tournees.values()]     # chaque tournée est ensuite améliorée par 2-opt

cw = clarke_wright(q)
resume(cw)

# %%
bilan_jour = pd.DataFrame({
    "aller-retour par client": [len(q), 2 * D.loc["DEPOT", q.index].sum()],
    "responsable de quai": [len(manuel), sum(longueur(r) for r in manuel)],
    "Clarke et Wright + 2-opt": [len(cw), sum(longueur(r) for r in cw)],
}, index=["camionnettes", "km"]).T
bilan_jour["coût du jour (€)"] = bilan_jour["camionnettes"] * COUT_VEHICULE + bilan_jour["km"] * COUT_KM
bilan_jour.round(0)

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
for ax, tournees, titre in [(axes[0], manuel, "Responsable de quai"), (axes[1], cw, "Clarke et Wright + 2-opt")]:
    for k, t in enumerate(tournees):
        ax.plot(pts.loc[t, "longitude"], pts.loc[t, "latitude"], "-o", ms=3, color=f"C{k}", label=f"{longueur(t):.0f} km")
    ax.plot(*DEPOT[::-1], "ks", ms=9)
    ax.set_aspect(1 / np.cos(np.radians(45.5))); ax.set_title(f"{titre} : {sum(longueur(t) for t in tournees):.0f} km")
    ax.legend(fontsize=8); ax.set_xlabel("longitude")
axes[0].set_ylabel("latitude"); plt.tight_layout(); plt.show()

# %% [markdown]
# **Ce n'est pas la charge qui limite, c'est le temps.** Aucune camionnette n'approche les 150 unités ; ce sont les 8 heures qui obligent
# à en ajouter. Pour réduire la flotte, il faut donc gagner des minutes : arrêts plus courts, horaires élargis, clients éloignés confiés à la messagerie.

# %% [markdown]
# ## 10.3 Sur une semaine : combien de camionnettes ?
# Une journée ne suffit pas pour dimensionner une flotte : on rejoue la semaine du 23 au 28 novembre.

# %%
JOURS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]
semaine = []
for jour in pd.date_range("2026-11-23", "2026-11-28"):
    q, D, pts = donnees_du_jour(jour)                       # q et D sont utilisés par les fonctions ci-dessus
    m = decouper(deux_opt(plus_proche_voisin(q.index)))
    c = clarke_wright(q)
    semaine.append({"jour": JOURS[jour.dayofweek] + f" {jour:%d/%m}", "clients": len(q), "unités": q.sum(),
                    "camionnettes (manuel)": len(m), "km (manuel)": sum(longueur(r) for r in m),
                    "camionnettes (C&W)": len(c), "km (C&W)": sum(longueur(r) for r in c)})
semaine = pd.DataFrame(semaine).set_index("jour").round(0)
semaine

# %%
cout = lambda v, km: v * COUT_VEHICULE + km * COUT_KM
gain_semaine = (cout(semaine["camionnettes (manuel)"], semaine["km (manuel)"]) - cout(semaine["camionnettes (C&W)"], semaine["km (C&W)"])).sum()
print(f"Kilomètres économisés sur la semaine : {(semaine['km (manuel)'] - semaine['km (C&W)']).sum():.0f} km")
print(f"Gain sur la semaine : {gain_semaine:.0f} € ; sur 50 semaines : {50 * gain_semaine:,.0f} €".replace(",", " "))
print("Flotte nécessaire (jour le plus chargé) : manuel", semaine["camionnettes (manuel)"].max(), "– C&W", semaine["camionnettes (C&W)"].max())

# %% [markdown]
# ## Exercices
# **Niveau 1.** Pour le vendredi 27 novembre, comptez les croisements de la tournée « plus proche voisin » avant et après 2-opt
# (indice : deux segments [A, B] et [C, D] se croisent si A et B sont de part et d'autre de la droite CD, et inversement).
#
# **Niveau 2.** Les commandes sont désormais préparées la veille et l'arrêt chez le client passe de 12 à 8 minutes.
# Combien de camionnettes faut-il chaque jour de la semaine ? Quel gain annuel en déduire ?
#
# **Niveau 3 — Mini-projet.** Les clients d'Annecy exigent d'être livrés avant 10 heures (départ du dépôt à 7 heures).
# Adaptez Clarke et Wright pour respecter cette **fenêtre horaire** (calculez l'heure d'arrivée chez chaque client de la tournée fusionnée),
# mesurez le coût de cette exigence sur la semaine et rédigez une note pour le directeur commercial.

# %%
# Exercice 1

# %%
# Exercice 2

# %%
# Exercice 3
