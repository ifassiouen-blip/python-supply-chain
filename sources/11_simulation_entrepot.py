# %% [markdown]
# # Chapitre 11 — Combien de préparateurs pour tenir la promesse ?
#
# **Question de terrain.** Horizon Pièces promet à ses clients : « commande passée avant 14 heures, expédiée le jour même ».
# Le camion du messager part à 17 heures. Les jours chargés, des colis restent à quai et le service client reçoit des réclamations.
# Faut-il un préparateur de plus ? Un second poste d'emballage ? Ou les deux ?
#
# Les formules des chapitres précédents ne suffisent plus : les commandes arrivent par vagues, les durées varient,
# et une file d'attente devant l'emballage peut retarder tout le monde. On construit une **simulation à événements discrets** avec SimPy.
#
# Installation : `pip install simpy`.

# %%
# Sur Google Colab uniquement : récupère les données du livre et installe les bibliothèques manquantes.
# Ailleurs (Jupyter, Anaconda), cette cellule ne fait rien.
import os, sys, subprocess
if "google.colab" in sys.modules:
    if not os.path.exists("../donnees"):
        subprocess.run(["git", "clone", "-q", "https://github.com/ifassiouen-blip/python-supply-chain.git", "/content/python-supply-chain"], check=False)
        os.chdir("/content/python-supply-chain/notebooks")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "simpy"], check=True)

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import simpy
from scipy import stats

cmd = pd.read_csv("../donnees/commandes_propres.csv", parse_dates=["date"])
commandes = cmd.groupby(["date", "client"]).agg(lignes=("reference", "count"), unites=("quantite", "sum")).reset_index()
par_jour = {d: g[["lignes", "unites"]].to_numpy() for d, g in commandes.groupby("date")}
dates = list(par_jour)
print(f"{len(dates)} jours ouvrés ; {commandes.groupby('date').size().mean():.0f} commandes par jour en moyenne,"
      f" {commandes['lignes'].mean():.1f} lignes et {commandes['unites'].mean():.1f} unités par commande")

# %% [markdown]
# ## 11.1 Le système à simuler
# Hypothèses du cas, à mesurer sur le terrain avant toute décision (voir le chapitre 12) :
#
# | Élément | Hypothèse |
# |---|---|
# | Arrivée des commandes | de 7 h à 19 h, plus nombreuses le matin et en début d'après-midi |
# | Préparation | 4 min + 1,5 min par ligne + 0,1 min par unité, avec une variabilité de 25 % |
# | Emballage et contrôle | 2,15 min + 0,3 min par unité, variabilité de 25 % |
# | Préparateurs | de 8 h à 16 h 30 |
# | Poste d'emballage | de 8 h 30 à 17 h |
# | Départ du camion | 17 h ; promesse : commande reçue avant 14 h expédiée le jour même |
#
# Le temps de la simulation est compté en **minutes** depuis minuit du premier jour.

# %%
JOUR = 24 * 60
PROFIL = pd.Series([3, 9, 12, 11, 9, 6, 8, 10, 9, 8, 7, 4], index=range(7, 19), name="poids")   # heures 7 h → 18 h
PREP_DEBUT, PREP_FIN = 8 * 60, 16 * 60 + 30
EMB_DEBUT, EMB_FIN = 8 * 60 + 30, 17 * 60
DEPART, COUPURE = 17 * 60, 14 * 60
CV = 0.25

def duree_aleatoire(rng, moyenne):
    """Durée positive de moyenne donnée et de coefficient de variation CV (loi lognormale)."""
    s = np.sqrt(np.log(1 + CV ** 2))
    return moyenne * rng.lognormal(-s ** 2 / 2, s)

ax = (PROFIL / PROFIL.sum()).plot.bar(figsize=(6, 2.5), rot=0, title="Profil horaire d'arrivée des commandes (hypothèse)")
ax.set_xlabel("heure"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 11.2 SimPy en quatre notions
# - un **environnement** (`simpy.Environment`) tient l'horloge et la liste des événements à venir ;
# - un **processus** est une fonction génératrice : chaque `yield` rend la main jusqu'à un événement (une attente, une commande disponible) ;
# - une **file** (`simpy.Store`) contient les commandes en attente ; `get()` bloque tant qu'elle est vide ;
# - l'horloge **saute** d'un événement au suivant : une journée de 12 heures se simule en quelques millisecondes.
#
# Les opérateurs sont des processus qui prennent la commande suivante dans une file, la traitent, puis la déposent dans la file suivante.
# Hors de leurs horaires, ils attendent le lendemain.

# %%
def attendre_horaire(env, debut, fin):
    """Rend un délai d'attente : 0 si l'on est dans l'horaire, sinon le temps jusqu'à la prochaine prise de poste."""
    h = env.now % JOUR
    if h < debut:
        return debut - h
    if h >= fin:
        return JOUR - h + debut
    return 0

def generateur(env, rng, file_prep, journal, n_jours):
    """Chaque jour, tire une journée réelle de commandes et la fait arriver selon le profil horaire."""
    for j in range(n_jours):
        jour_reel = par_jour[dates[rng.integers(len(dates))]]
        heures = rng.choice(PROFIL.index, size=len(jour_reel), p=PROFIL / PROFIL.sum())
        instants = np.sort(j * JOUR + heures * 60 + rng.uniform(0, 60, len(jour_reel)))
        for t, (lignes, unites) in zip(instants, jour_reel):
            yield env.timeout(t - env.now)
            cde = {"jour": j, "arrivee": env.now, "lignes": lignes, "unites": unites}
            journal.append(cde)
            yield file_prep.put(cde)

def operateur(env, rng, entree, sortie, debut, fin, duree_moy, nom, occupation):
    while True:
        attente = attendre_horaire(env, debut, fin)
        if attente:
            yield env.timeout(attente)
        cde = yield entree.get()
        attente = attendre_horaire(env, debut, fin)          # commande obtenue pendant la nuit : on attend la prise de poste
        if attente:
            yield env.timeout(attente)
        d = duree_aleatoire(rng, duree_moy(cde))
        yield env.timeout(d)
        occupation[nom] = occupation.get(nom, 0) + d
        cde["fin_" + nom] = env.now
        if sortie is not None:
            yield sortie.put(cde)

duree_prep = lambda c: 4 + 1.5 * c["lignes"] + 0.1 * c["unites"]
duree_emb = lambda c: 2.15 + 0.3 * c["unites"]

# %% [markdown]
# ## 11.3 Une première simulation
# La fonction `simuler` construit le système, le fait tourner `n_jours` jours, puis calcule les indicateurs.
# Les premiers jours sont écartés (**période de chauffe**) : on part d'un entrepôt vide, ce qui n'est pas représentatif.

# %%
def simuler(n_prep=3, n_emb=1, n_jours=25, chauffe=5, graine=0):
    rng = np.random.default_rng(graine)
    env = simpy.Environment()
    file_prep, file_emb = simpy.Store(env), simpy.Store(env)
    journal, occupation = [], {}
    env.process(generateur(env, rng, file_prep, journal, n_jours))
    for _ in range(n_prep):
        env.process(operateur(env, rng, file_prep, file_emb, PREP_DEBUT, PREP_FIN, duree_prep, "prep", occupation))
    for _ in range(n_emb):
        env.process(operateur(env, rng, file_emb, None, EMB_DEBUT, EMB_FIN, duree_emb, "emb", occupation))
    env.run(until=(n_jours + 3) * JOUR)                       # trois jours de plus pour écouler les dernières commandes
    j = pd.DataFrame(journal)
    j = j[(j["jour"] >= chauffe) & j["fin_emb"].notna()].copy()
    # jour d'expédition : premier départ de camion après la fin d'emballage
    j["jour_expedition"] = np.where(j["fin_emb"] % JOUR <= DEPART, j["fin_emb"] // JOUR, j["fin_emb"] // JOUR + 1)
    j["jour_promis"] = np.where(j["arrivee"] % JOUR < COUPURE, j["arrivee"] // JOUR, j["arrivee"] // JOUR + 1)
    j["promesse_tenue"] = j["jour_expedition"] <= j["jour_promis"]
    j["delai_h"] = (j["fin_emb"] - j["arrivee"]) / 60
    jours_utiles = n_jours - chauffe
    return {
        "promesse tenue": j["promesse_tenue"].mean(),
        "délai moyen (h)": j["delai_h"].mean(),
        "occupation préparateurs": occupation["prep"] / (n_prep * (PREP_FIN - PREP_DEBUT) * n_jours),
        "occupation emballage": occupation["emb"] / (n_emb * (EMB_FIN - EMB_DEBUT) * n_jours),
        "commandes": len(j) / jours_utiles,
    }, j

indic, detail = simuler(n_prep=3, n_emb=1)
pd.Series(indic).round(3)

# %% [markdown]
# **Valider avant d'utiliser.** Deux contrôles simples :
# 1. la charge de travail simulée est cohérente avec un calcul à la main (minutes de préparation par jour) ;
# 2. la **loi de Little** (Little, 1961) : en régime stable, le nombre moyen de commandes présentes dans l'entrepôt égale
#    le débit multiplié par le temps moyen de séjour. On compte les commandes présentes **minute par minute** (moyenne dans le temps),
#    et on compare au produit débit × séjour moyen (moyenne sur les commandes) : deux mesures indépendantes qui doivent concorder.

# %%
charge_prep = (4 + 1.5 * commandes["lignes"] + 0.1 * commandes["unites"]).groupby(commandes["date"]).sum().mean()
print(f"Charge de préparation calculée à la main : {charge_prep / 60:.1f} heures par jour,"
      f" soit {charge_prep / (PREP_FIN - PREP_DEBUT):.2f} préparateurs à 100 % d'occupation")

debut, fin = 6 * JOUR, 19 * JOUR                     # fenêtre d'observation, loin des bords de la simulation
grille = np.arange(debut, fin, 1.0)                  # une observation par minute
arr, sortie = np.sort(detail["arrivee"].to_numpy()), np.sort(detail["fin_emb"].to_numpy())
presentes = np.searchsorted(arr, grille, side="right") - np.searchsorted(sortie, grille, side="right")
dans = detail[(detail["arrivee"] >= debut) & (detail["arrivee"] < fin)]
debit = len(dans) / (fin - debut)                    # commandes par minute
W = (dans["fin_emb"] - dans["arrivee"]).mean()       # minutes
print(f"Loi de Little : commandes présentes en moyenne (comptage minute par minute) = {presentes.mean():.1f} ;"
      f" débit × séjour moyen = {debit * W:.1f}")

# %% [markdown]
# ## 11.4 Une simulation ne suffit pas : les réplications
# Chaque simulation dépend du hasard. On la répète avec des graines différentes et l'on calcule un **intervalle de confiance**.
# Sans cela, on risque de conclure sur un tirage chanceux.

# %%
def repliquer(n_prep, n_emb, n_rep=10):
    res = pd.DataFrame([simuler(n_prep, n_emb, graine=g)[0] for g in range(n_rep)])
    m, s = res.mean(), res.std(ddof=1)
    demi = stats.t.ppf(0.975, n_rep - 1) * s / np.sqrt(n_rep)
    return m, demi

m, demi = repliquer(3, 1)
pd.DataFrame({"moyenne": m, "± (IC 95 %)": demi}).round(3)

# %% [markdown]
# Une occupation supérieure à 100 % signale des heures supplémentaires : l'opérateur termine la commande commencée avant la fin de son poste.
#
# ## 11.5 Comparer les organisations
# On teste de 2 à 4 préparateurs et 1 ou 2 postes d'emballage. Coûts journaliers (hypothèses) : 165 € par préparateur,
# 175 € par poste d'emballage avec son opérateur.

# %%
COUT_PREP, COUT_EMB = 165, 175
lignes = []
for n_prep in (2, 3, 4):
    for n_emb in (1, 2):
        m, demi = repliquer(n_prep, n_emb)
        lignes.append({"préparateurs": n_prep, "postes d'emballage": n_emb,
                       "promesse tenue": m["promesse tenue"], "± IC": demi["promesse tenue"],
                       "délai moyen (h)": m["délai moyen (h)"],
                       "occupation prép.": m["occupation préparateurs"], "occupation emb.": m["occupation emballage"],
                       "coût par jour (€)": n_prep * COUT_PREP + n_emb * COUT_EMB})
organisations = pd.DataFrame(lignes).round(3)
organisations

# %%
fig, ax = plt.subplots(figsize=(6, 3.5))
for n_emb, g in organisations.groupby("postes d'emballage"):
    ax.errorbar(g["préparateurs"], g["promesse tenue"] * 100, yerr=g["± IC"] * 100, marker="o", capsize=4,
                label=f"{n_emb} poste(s) d'emballage")
ax.axhline(98, color="grey", ls="--", label="objectif 98 %")
ax.set_xlabel("nombre de préparateurs"); ax.set_ylabel("% de promesses tenues"); ax.set_xticks([2, 3, 4])
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Où se forme la file ?** On suit, pour l'organisation actuelle (3 préparateurs, 1 poste), l'heure de fin d'emballage des commandes promises le jour même.

# %%
_, d31 = simuler(3, 1, graine=1)
promises = d31[d31["arrivee"] % JOUR < COUPURE]
ax = ((promises["fin_emb"] % JOUR) / 60).clip(upper=24).plot.hist(bins=40, figsize=(6, 3),
                                                                     title="Heure de fin d'emballage des commandes reçues avant 14 h")
ax.axvline(17, color="red", ls="--"); ax.set_xlabel("heure"); ax.set_ylabel("nombre de commandes"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## Exercices
# **Niveau 1.** La variabilité des durées passe de 25 % à 50 % (préparateurs débutants). Refaites la simulation de l'organisation retenue.
# La promesse est-elle toujours tenue ? Qu'en concluez-vous sur l'intérêt de la formation ?
#
# **Niveau 2.** Plutôt qu'un second poste d'emballage, on décale l'horaire du poste existant : 9 h – 17 h 30, avec un départ du camion à 17 h 30
# négocié avec le messager. Simulez cette option et comparez son coût à celui d'un second poste.
#
# **Niveau 3 — Mini-projet.** Les ventes progressent de 20 % l'an prochain. Simulez la croissance (en tirant 20 % de commandes en plus chaque jour),
# trouvez l'organisation la moins chère qui tienne 98 % des promesses avec un intervalle de confiance qui ne descend pas sous 97 %,
# et présentez votre recommandation en une page, avec ses hypothèses et ce qu'il faudrait mesurer pour la confirmer.

# %%
# Exercice 1

# %%
# Exercice 2

# %%
# Exercice 3
