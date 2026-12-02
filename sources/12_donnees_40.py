# %% [markdown]
# # Chapitre 12 — Données 4.0 : du scan au tableau de bord
#
# **Question de terrain.** Horizon Pièces a équipé ses préparateurs de terminaux de scan, et son messager fournit une API de suivi des colis.
# Les données arrivent en continu… mais personne ne s'en sert. Le directeur logistique veut trois choses :
# connaître les **vrais** temps de préparation (le chapitre 11 reposait sur des hypothèses), savoir si les colis arrivent **vraiment** en J+1,
# et recevoir chaque matin un **rapport automatique**.
#
# Ce notebook lit un journal d'événements et une réponse d'API au format JSON, nettoie les défauts typiques des données de capteurs,
# stocke le tout dans une base SQLite et produit un rapport quotidien.

# %%
# Sur Google Colab uniquement : récupère les données du livre.
# Ailleurs (Jupyter, Anaconda), cette cellule ne fait rien.
import os, sys, subprocess
if "google.colab" in sys.modules:
    if not os.path.exists("../donnees"):
        subprocess.run(["git", "clone", "-q", "https://github.com/ifassiouen-blip/python-supply-chain.git", "/content/python-supply-chain"], check=False)
        os.chdir("/content/python-supply-chain/notebooks")

# %%
import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

clients = pd.read_csv("../donnees/clients.csv").set_index("client")
scans = pd.read_csv("../donnees/scans_entrepot.csv")
print(scans.dtypes, "\n")
scans.head()

# %% [markdown]
# ## 12.1 Le journal d'événements
# Chaque ligne est un **événement** : une commande, une étape (reçue, début et fin de préparation, début et fin d'emballage),
# un horodatage, un opérateur, un terminal. C'est la matière première du *process mining* (van der Aalst, 2016).
#
# Première étape : typer les horodatages avec un **format explicite** (chapitre 3), puis contrôler la qualité.

# %%
scans["horodatage"] = pd.to_datetime(scans["horodatage"], format="%Y-%m-%dT%H:%M:%S")
print(scans["evenement"].value_counts())
print("\nPériode :", scans["horodatage"].min(), "→", scans["horodatage"].max())

# %% [markdown]
# **Défaut n° 1 : les doubles scans.** Un bip répété crée deux événements identiques à quelques secondes d'écart.

# %%
scans = scans.sort_values(["id_commande", "evenement", "horodatage"])
ecart = scans.groupby(["id_commande", "evenement"])["horodatage"].diff()
doubles = ecart.notna() & (ecart < pd.Timedelta(seconds=30))
print(f"Doubles scans : {doubles.sum()} ({doubles.mean():.1%} des événements)")
scans = scans[~doubles]

# %% [markdown]
# **Une ligne par commande.** On « pivote » le journal : une colonne par étape. Les étapes manquantes deviennent `NaT`.

# %%
etapes = ["RECUE", "DEBUT_PREP", "FIN_PREP", "DEBUT_EMB", "FIN_EMB"]
flux = scans.pivot_table(index="id_commande", columns="evenement", values="horodatage", aggfunc="first")[etapes]
qui = scans.pivot_table(index="id_commande", columns="evenement", values="operateur", aggfunc="first")
flux["prep_par"], flux["emb_par"] = qui["DEBUT_PREP"], qui["DEBUT_EMB"]
print("Étapes manquantes :")
print(flux[etapes].isna().sum())

# %% [markdown]
# **Défaut n° 2 : les scans oubliés.** Quelques commandes n'ont pas de fin de préparation. On ne les invente pas :
# on les écarte des calculs de durée de préparation, et on les signale au responsable de quai.

# %%
flux["duree_prep"] = (flux["FIN_PREP"] - flux["DEBUT_PREP"]).dt.total_seconds() / 60
flux["duree_emb"] = (flux["FIN_EMB"] - flux["DEBUT_EMB"]).dt.total_seconds() / 60
flux["attente_emb"] = (flux["DEBUT_EMB"] - flux["FIN_PREP"]).dt.total_seconds() / 60
print(flux[["duree_prep", "duree_emb", "attente_emb"]].describe().round(1))

# %% [markdown]
# **Défaut n° 3 : les durées négatives.** Une attente négative est physiquement impossible : un emballage ne commence pas avant la fin de la préparation.
# Cherchons d'où elles viennent : par terminal et par jour.

# %%
neg = flux[flux["attente_emb"] < -1]
term = scans[scans["evenement"] == "FIN_PREP"].set_index("id_commande")["terminal"]
print(f"{len(neg)} commandes avec une attente négative")
print(pd.crosstab(term.reindex(neg.index), neg["FIN_PREP"].dt.date.rename("jour de préparation")))

# %% [markdown]
# Toutes viennent du terminal T07, le 19 novembre (le terminal du préparateur P03). L'écart médian par rapport aux autres étapes donne le décalage d'horloge.
# On corrige les scans de ce terminal ce jour-là, puis on recalcule. **On documente la correction** : elle devra être signalée au service informatique.

# %%
cible = (scans["terminal"] == "T07") & (scans["horodatage"].dt.date == pd.Timestamp("2026-11-19").date())
# décalage estimé : la préparation ne peut pas finir après le début de l'emballage
fin_prep_t07 = flux.loc[neg.index, "FIN_PREP"]
decalage = (fin_prep_t07 - flux.loc[neg.index, "DEBUT_EMB"]).median().round("15min")
print("Décalage estimé de l'horloge du T07 :", decalage)
scans.loc[cible, "horodatage"] -= decalage

flux = scans.pivot_table(index="id_commande", columns="evenement", values="horodatage", aggfunc="first")[etapes]
flux["prep_par"], flux["emb_par"] = qui["DEBUT_PREP"], qui["DEBUT_EMB"]
flux["duree_prep"] = (flux["FIN_PREP"] - flux["DEBUT_PREP"]).dt.total_seconds() / 60
flux["duree_emb"] = (flux["FIN_EMB"] - flux["DEBUT_EMB"]).dt.total_seconds() / 60
flux["attente_emb"] = (flux["DEBUT_EMB"] - flux["FIN_PREP"]).dt.total_seconds() / 60
print("Attentes négatives restantes :", (flux["attente_emb"] < -1).sum())

# %% [markdown]
# ## 12.2 Mesurer les vrais temps opératoires
# Le chapitre 11 supposait : préparation = 4 min + 1,5 min par ligne + 0,1 min par unité. Que disent les scans ?
# On rattache à chaque commande son nombre de lignes et d'unités, puis on estime le modèle par **régression linéaire** (statsmodels).

# %%
cmd = pd.read_csv("../donnees/commandes_propres.csv", parse_dates=["date"])
contenu = (cmd.groupby(["date", "client"]).agg(lignes=("reference", "count"), unites=("quantite", "sum")).reset_index())
flux["date"] = flux["RECUE"].dt.normalize()
flux["client"] = scans.drop_duplicates("id_commande").set_index("id_commande")["client"]
flux = flux.reset_index().merge(contenu, on=["date", "client"], how="left").set_index("id_commande")

mesures = flux.dropna(subset=["duree_prep"])
modele_prep = smf.ols("duree_prep ~ lignes + unites", data=mesures).fit()
modele_emb = smf.ols("duree_emb ~ unites", data=flux.dropna(subset=["duree_emb"])).fit()
comparaison = pd.DataFrame({
    "hypothèse chapitre 11": [4.0, 1.5, 0.1, 2.15, 0.3],
    "mesuré (scans)": [modele_prep.params["Intercept"], modele_prep.params["lignes"], modele_prep.params["unites"],
                       modele_emb.params["Intercept"], modele_emb.params["unites"]],
    "IC 95 % bas": list(modele_prep.conf_int()[0]) + list(modele_emb.conf_int()[0]),
    "IC 95 % haut": list(modele_prep.conf_int()[1]) + list(modele_emb.conf_int()[1]),
}, index=["prép. : fixe (min)", "prép. : par ligne", "prép. : par unité", "emb. : fixe (min)", "emb. : par unité"])
comparaison.round(2)

# %%
charge_h = (mesures.groupby("date")["duree_prep"].sum() / 60).mean()
charge_c11 = ((4 + 1.5 * mesures["lignes"] + 0.1 * mesures["unites"]).groupby(mesures["date"]).sum() / 60).mean()
print(f"Charge de préparation : {charge_h:.1f} h par jour mesurées, contre {charge_c11:.1f} h avec les hypothèses du chapitre 11"
      f" ({charge_h / charge_c11 - 1:+.0%})")

# %%
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.scatter(mesures["lignes"] + np.random.default_rng(0).uniform(-0.2, 0.2, len(mesures)), mesures["duree_prep"], s=6, alpha=0.3)
x = np.arange(1, mesures["lignes"].max() + 1)
ax.plot(x, 4 + 1.5 * x + 0.1 * mesures["unites"].mean(), "--", label="hypothèse du chapitre 11")
ax.plot(x, modele_prep.params["Intercept"] + modele_prep.params["lignes"] * x + modele_prep.params["unites"] * mesures["unites"].mean(),
        label="mesuré")
ax.set_xlabel("lignes par commande"); ax.set_ylabel("durée de préparation (min)"); ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 12.3 L'API du transporteur
# Une API renvoie le plus souvent du **JSON** : des objets imbriqués (un colis contient une liste d'événements).
# Ici, la réponse a été enregistrée dans un fichier. En production, on l'obtiendrait par une requête HTTP (bibliothèque `requests`),
# avec une clé d'accès lue dans une variable d'environnement, jamais écrite dans le code.

# %%
with open("../donnees/suivi_colis.json", encoding="utf-8") as f:
    reponse = json.load(f)
print(reponse.keys(), "–", reponse["pagination"])
print(json.dumps(reponse["colis"][0], ensure_ascii=False, indent=1)[:500])

# %% [markdown]
# `pd.json_normalize` « aplatit » le JSON : une ligne par événement, avec les informations du colis répétées (`meta`).

# %%
evenements = pd.json_normalize(reponse["colis"], record_path="evenements", meta=["numero", "commande", "client", "poids_kg"])
evenements["horodatage"] = pd.to_datetime(evenements["horodatage"], format="%Y-%m-%dT%H:%M:%S")
print(evenements["code"].value_counts())
evenements.head()

# %%
suivi = evenements.pivot_table(index=["numero", "client"], columns="code", values="horodatage", aggfunc="max").reset_index()
suivi["jours_ouvres"] = [np.busday_count(a.date(), b.date()) for a, b in zip(suivi["PRIS_EN_CHARGE"], suivi["LIVRE"])]
suivi["echec_1re_presentation"] = suivi["ECHEC_LIVRAISON"].notna()

def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

suivi = suivi.join(clients, on="client")
suivi["km"] = 1.3 * haversine(45.73, 4.93, suivi["latitude"], suivi["longitude"])
suivi["zone"] = np.where(suivi["km"] <= 500, "moins de 500 km", "plus de 500 km")
print(f"{len(suivi)} colis ; échec à la première présentation : {suivi['echec_1re_presentation'].mean():.1%}")
suivi.groupby("zone").agg(colis=("numero", "count"), taux_J1=("jours_ouvres", lambda s: (s <= 1).mean()),
                          delai_moyen_jours=("jours_ouvres", "mean")).round(3)

# %% [markdown]
# Le seuil de 500 km du chapitre 9 était une hypothèse. Les livraisons mesurées permettent de la vérifier ville par ville :
# c'est l'objet de la requête SQL de la section suivante.

# %% [markdown]
# ## 12.4 Stocker : une base SQLite
# Des fichiers CSV qui s'accumulent deviennent vite ingérables. Une base **SQLite** tient dans un seul fichier, sans serveur,
# et Python sait la lire nativement (module `sqlite3`). On y range les données nettoyées, puis on les interroge en **SQL**.

# %%
Path("../sorties").mkdir(exist_ok=True)
base = sqlite3.connect("../sorties/horizon.db")
flux.reset_index().to_sql("commandes_entrepot", base, if_exists="replace", index=False)
suivi[["numero", "client", "ville", "zone", "PRIS_EN_CHARGE", "LIVRE", "jours_ouvres", "echec_1re_presentation"]].to_sql(
    "colis", base, if_exists="replace", index=False)

requete = """
SELECT ville, COUNT(*) AS colis, ROUND(AVG(jours_ouvres <= 1), 3) AS taux_j1
FROM colis
GROUP BY ville
HAVING COUNT(*) >= 20
ORDER BY taux_j1
"""
pd.read_sql(requete, base)

# %% [markdown]
# **Requêtes paramétrées.** Pour filtrer sur une valeur fournie par un utilisateur, on ne colle jamais la valeur dans le texte SQL :
# on utilise un paramètre `?`. Cela évite les erreurs de guillemets et les injections SQL.

# %%
pd.read_sql("SELECT COUNT(*) AS colis, AVG(jours_ouvres) AS delai FROM colis WHERE ville = ?", base, params=("Lille",))

# %% [markdown]
# ## 12.5 Automatiser le rapport du matin
# Une fonction lit la base, calcule les indicateurs de la veille et écrit un rapport HTML. Planifiée chaque matin à 6 h
# (planificateur de tâches de Windows ou `cron` sous Linux), elle remplace une heure de copier-coller.

# %%
def rapport_du_jour(jour, base, dossier="../sorties"):
    jour = pd.Timestamp(jour)
    c = pd.read_sql("SELECT * FROM commandes_entrepot", base, parse_dates=etapes)
    c = c[c["RECUE"].dt.normalize() == jour]
    promises = c[c["RECUE"].dt.hour < 14]
    tenues = (promises["FIN_EMB"].dt.normalize() == jour) & (promises["FIN_EMB"].dt.hour < 17)
    k = pd.read_sql("SELECT * FROM colis", base, parse_dates=["PRIS_EN_CHARGE", "LIVRE"])
    livres = k[k["LIVRE"].dt.normalize() == jour]
    indicateurs = pd.Series({
        "commandes reçues": len(c),
        "promesse « expédié le jour même » tenue": f"{tenues.mean():.1%}",
        "durée moyenne de préparation (min)": round(c["duree_prep"].mean(), 1),
        "attente moyenne avant emballage (min)": round(c["attente_emb"].mean(), 1),
        "colis livrés ce jour": len(livres),
        "dont livrés en J+1": f"{(livres['jours_ouvres'] <= 1).mean():.1%}" if len(livres) else "–",
    }, name=f"{jour:%d/%m/%Y}")
    html = f"<h1>Horizon Pièces – rapport logistique du {jour:%d/%m/%Y}</h1>" + indicateurs.to_frame().to_html()
    chemin = Path(dossier) / f"rapport_{jour:%Y%m%d}.html"
    chemin.write_text(html, encoding="utf-8")
    return indicateurs, chemin

indicateurs, chemin = rapport_du_jour("2026-11-24", base)
print("Rapport écrit :", chemin)
indicateurs

# %% [markdown]
# ## 12.6 Données de personnes : RGPD et confiance
# Les scans identifient chaque préparateur. Ces données relèvent du **RGPD** (règlement (UE) 2016/679) : finalité déclarée,
# information des salariés, durée de conservation limitée. En pratique : on publie des indicateurs **d'équipe**, on **pseudonymise**
# les identifiants dans les analyses, et on associe le délégué à la protection des données et les représentants du personnel avant de lancer le projet.
# Un tableau de bord vécu comme un outil de surveillance individuelle fera baisser la qualité des scans… et donc celle des données.

# %%
base.close()

# %% [markdown]
# ## Exercices
# **Niveau 1.** Combien de commandes ont un scan manquant, toutes étapes confondues ? Écrivez une fonction `controle_qualite(scans)` qui renvoie
# un tableau des anomalies (doubles scans, étapes manquantes, durées négatives, durées supérieures à 2 heures) par jour.
#
# **Niveau 2.** À partir des temps mesurés en 12.2, calculez la charge quotidienne de préparation et d'emballage, puis le nombre d'opérateurs
# nécessaires pour une occupation cible de 85 %. La recommandation du chapitre 11 (3 préparateurs, 2 postes d'emballage) tient-elle encore ?
#
# **Niveau 3 — Mini-projet.** Construisez un tableau de bord hebdomadaire : une figure en quatre panneaux (commandes par jour, promesse tenue,
# durées de préparation, taux J+1 par zone), une alerte automatique lorsqu'une ville passe sous 85 % de J+1 sur la semaine,
# et une note d'une demi-page sur les données qu'il faudrait ajouter pour aller plus loin.

# %%
# Exercice 1

# %%
# Exercice 2

# %%
# Exercice 3
