"""Construit et exécute les corrigés : chaque cellule « # Exercice n » de la source est remplacée par sa solution.
Usage : python construire_corriges.py 01 02 03 04 05"""
import sys, re, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

SOL = {
"01": {
1: '''# Exercice 1 — corrigé
D, Cc, t, p = 1200, 35, 0.25, 8.50
Q = (2 * D * Cc / (t * p)) ** 0.5
print(f"Quantité économique : {Q:.0f} unités, soit {D / Q:.1f} commandes par an")''',
2: '''# Exercice 2 — corrigé
comparaison = pd.DataFrame({"nov. 2025": ca_par_famille(cmd, articles, "2025-11"),
                            "nov. 2026": ca_par_famille(cmd, articles, "2026-11")})
comparaison["évolution"] = comparaison["nov. 2026"] / comparaison["nov. 2025"] - 1
print(comparaison.sort_values("évolution", ascending=False).round(3))
print("Famille qui progresse le plus :", comparaison["évolution"].idxmax())''',
3: '''# Exercice 3 — corrigé
def ca_par_client(cmd, mois, n=10):
    """Les n premiers clients d'un mois, par chiffre d'affaires (€)."""
    du_mois = cmd[cmd["date"].dt.to_period("M") == pd.Period(mois)]
    return du_mois.groupby("client")["montant_eur"].sum().nlargest(n).round(0)

top = ca_par_client(cmd, "2026-11")
print(top)
suivi = (cmd[cmd["client"].isin(top.index)]
           .pivot_table(index=cmd["date"].dt.to_period("M"), columns="client", values="montant_eur", aggfunc="sum") / 1000)
ax = suivi.plot(figsize=(10, 4), title="Chiffre d'affaires mensuel des 10 premiers clients (k€)")
ax.set_xlabel(""); ax.legend(ncol=5, fontsize=8); plt.tight_layout(); plt.show()''',
},
"02": {
1: '''# Exercice 1 — corrigé
print(articles.groupby("fournisseur").size().rename("articles"))
print(articles.groupby("famille")["prix_achat_eur"].mean().round(2).sort_values(ascending=False))''',
2: '''# Exercice 2 — corrigé
import numpy as np
part_top10 = par_client["part_ca"].head(10).sum()
print(f"Les 10 premiers clients font {part_top10:.1%} du chiffre d'affaires")
cmd["annee"] = np.where(cmd["date"] < "2025-12-01", "année 1", "année 2")
for an, g in cmd.groupby("annee"):
    ca = g.groupby("client")["montant_eur"].sum().sort_values(ascending=False)
    print(f"{an} : top 10 = {ca.head(10).sum() / ca.sum():.1%}")''',
3: '''# Exercice 3 — corrigé
cmd_fam["prix_achat_eur"] = cmd_fam["reference"].map(articles.set_index("reference")["prix_achat_eur"])
cmd_fam["achat_eur"] = cmd_fam["quantite"] * cmd_fam["prix_achat_eur"]
achats = cmd_fam.pivot_table(index="mois", columns="fournisseur", values="achat_eur", aggfunc="sum")
parts = achats.div(achats.sum(axis=1), axis=0)
evolution = parts.tail(6).mean() - parts.head(6).mean()
print((evolution * 100).round(2).sort_values(ascending=False).rename("évolution de la part (points)"))
ax = (parts * 100).plot(figsize=(10, 4), title="Part de chaque fournisseur dans les achats (%)")
ax.set_xlabel(""); plt.tight_layout(); plt.show()''',
},
"03": {
1: '''# Exercice 1 — corrigé
print("Client avec le plus de lignes de retour :", retours["client"].value_counts().idxmax(),
      f"({retours['client'].value_counts().max()} lignes)")
fam = articles.set_index("reference")["famille"]
taux = (-retours.groupby(retours["reference"].map(fam))["quantite"].sum()
        / propres.groupby(propres["reference"].map(fam))["quantite"].sum())
print(taux.sort_values(ascending=False).map("{:.2%}".format))''',
2: '''# Exercice 2 — corrigé
retirees = (rapport["doublons retirés"] + rapport["dates illisibles retirées"] + rapport["références inconnues retirées"]
            + rapport["quantités manquantes retirées"] + rapport["retours mis à part"])
print(rapport["lignes propres"] + retirees == rapport["lignes brutes"])
print("Les dates converties ne sont pas retirées : elles restent dans les lignes propres, une fois corrigées.")''',
3: '''# Exercice 3 — corrigé
pv = articles.set_index("reference")["prix_vente_eur"]
ecart = (propres["prix_unitaire_eur"] / propres["reference"].map(pv) - 1).abs()
rapport_final = rapport.copy()
rapport_final["prix incohérents (> 5 %) signalés"] = int((ecart > 0.05).sum())
print(rapport_final.to_frame())
print("Aucun écart de prix : le tarif appliqué est cohérent avec le référentiel." if (ecart > 0.05).sum() == 0
      else "Écarts à transmettre au service informatique.")''',
},
"04": {
1: '''# Exercice 1 — corrigé
abc_7090 = pd.cut(part_cumulee, [0, 0.70, 0.90, np.inf], labels=["A", "B", "C"], include_lowest=True)
print(pd.crosstab(abc, abc_7090, rownames=["80/95"], colnames=["70/90"]))
print("Articles qui changent de classe :", int((abc.astype(str) != abc_7090.astype(str)).sum()))''',
2: '''# Exercice 2 — corrigé
ca = (quantite_an * articles["prix_vente_eur"]).sort_values(ascending=False)
abc_ca = pd.cut(ca.cumsum() / ca.sum(), [0, 0.80, 0.95, np.inf], labels=["A", "B", "C"], include_lowest=True)
print(pd.crosstab(abc, abc_ca.reindex(abc.index), rownames=["valeur de consommation"], colnames=["chiffre d'affaires"]))
print("Les deux classements coïncident presque : la marge varie peu d'un article à l'autre. "
      "L'approvisionneur raisonne en valeur d'achat (argent immobilisé), le commercial en chiffre d'affaires.")''',
3: '''# Exercice 3 — corrigé
def classer_xyz(h):
    c = (h.std() / h.mean()).replace(np.inf, np.nan)
    return pd.cut(c, [0, 0.5, 1.0, np.inf], labels=["X", "Y", "Z"], include_lowest=True)
an1 = classer_xyz(hebdo[hebdo.index < "2025-12-01"])
an2 = classer_xyz(hebdo[hebdo.index >= "2025-12-01"])
print(pd.crosstab(an1, an2, rownames=["année 1"], colnames=["année 2"]))
change = (an1.astype(str) != an2.astype(str)).mean()
print(f"{change:.0%} des articles changent de classe XYZ d'une année sur l'autre : "
      "les classes doivent être recalculées au moins une fois par an, idéalement chaque trimestre.")''',
},
"05": {
1: '''# Exercice 1 — corrigé
print(livr.groupby("classe")[["complete", "a_l_heure", "otif"]].mean().round(3))
print("Le service est presque identique d'une classe à l'autre : la gestion ne privilégie pas encore les articles A.")''',
2: '''# Exercice 2 — corrigé
otif_mj = livr.pivot_table(index=livr["date_commande"].dt.to_period("M"), columns="jour_commande",
                           values="otif", aggfunc="mean", observed=True)
print((otif_mj * 100).round(1).tail(12))
print("Le lundi est le plus faible tous les mois ; juillet et août dégradent tous les jours (charge estivale).")''',
3: '''# Exercice 3 — corrigé
cibles = pd.DataFrame({
    "valeur": [historique["OTIF"].iloc[-1], historique["lignes complètes"].iloc[-1], historique["lignes à l'heure"].iloc[-1],
               rotation, len(surstocks)],
    "cible": [0.95, 0.98, 0.97, 10.0, 10],
    "sens": ["haut", "haut", "haut", "haut", "bas"],
}, index=["OTIF", "lignes complètes", "lignes à l'heure", "rotation (fois/an)", "articles en surstock"])

def statut(r, tolerance=0.03):
    ecart = (r["valeur"] - r["cible"]) / r["cible"] * (1 if r["sens"] == "haut" else -1)
    return "vert" if ecart >= 0 else ("orange" if ecart >= -tolerance else "rouge")

cibles["statut"] = cibles.apply(statut, axis=1)
print(cibles.round(3))
print("Commentaire : l'OTIF reste sous la cible à cause des retards du lundi et des livraisons incomplètes des articles importés ; "
      "la rotation (9,4) reste sous la cible de 10 ; une vingtaine d'articles surstockés immobilisent plus de 100 000 €.")''',
},
"06": {
1: """# Exercice 1 — corrigé
mae_k = {k: erreurs(test, y.rolling(k).mean().shift(1)[test.index], app)["MAE"] for k in (2, 4, 8, 12, 16)}
print(pd.Series(mae_k, name="MAE").round(2))
print("Ici, l'erreur baisse encore jusqu'à 16 semaines : la demande de HP-0264 est stable, sans tendance ni saison marquée. "
      "Sur un article saisonnier ou en tendance, une moyenne trop longue réagirait trop lentement et serait pénalisée ; trop courte, elle suit le bruit.")""",
2: """# Exercice 2 — corrigé
mae_alpha = pd.Series({a: erreurs(test, lissage_simple(y, a)[test.index], app)["MAE"] for a in grille}, name="MAE test")
ax = mae_alpha.plot(marker="o", figsize=(7, 3)); ax.axvline(alpha_opt, color="grey", ls="--")
ax.set_xlabel("α"); ax.set_ylabel("MAE sur le test"); plt.tight_layout(); plt.show()
print(f"α retenu sur l'apprentissage : {alpha_opt} ; meilleur α sur le test : {mae_alpha.idxmin()}")
print("Choisir α sur le test donnerait une erreur flatteuse mais trompeuse : le test doit rester une épreuve inconnue du modèle.")""",
3: """# Exercice 3 — corrigé
ecl = mensuel["Éclairage"]
a1, a2 = ecl.iloc[:12], ecl.iloc[12:]
c = a1 / a1.mean(); c.index = c.index.month
cs_e = ecl.index.month.map(c).to_numpy()
p_s = lissage_simple(ecl / cs_e, 0.3, depart=(ecl / cs_e).iloc[:12].mean()) * cs_e
p_ns = lissage_simple(ecl, 0.3, depart=ecl.iloc[:12].mean())
print(pd.DataFrame({"sans saisonnalité": erreurs(a2, p_ns.iloc[12:], a1),
                    "coefficients saisonniers": erreurs(a2, p_s.iloc[12:], a1)}).T.round(3))
print("Pour les familles saisonnières, les coefficients saisonniers réduisent nettement l'erreur ; pour les autres, le lissage simple suffit. "
      "Recalculer les coefficients chaque année.")""",
},
"08": {
1: """# Exercice 1 — corrigé
def repartir_v2(cout, capacite, besoin, part_max, part_ue=0.5):
    \"\"\"Comme repartir(), mais part_max est une Series : une part maximale par famille.\"\"\"
    m = pulp.LpProblem("achats_v2", pulp.LpMinimize)
    x = {(f, s): m.add_variable(f"x_{f}_{s}", lowBound=0) for f in besoin.index for s in capacite.index}
    m += pulp.lpSum(float(cout.loc[f, s]) * x[f, s] for f, s in x)
    for f in besoin.index:
        m += pulp.lpSum(x[f, s] for s in capacite.index) == float(besoin[f])
        for s in capacite.index:
            m += x[f, s] <= float(part_max[f]) * float(besoin[f])
    for s in capacite.index:
        m += pulp.lpSum(x[f, s] for f in besoin.index) <= float(capacite[s])
    ue = fournisseurs.index[fournisseurs["union_europeenne"]]
    m += pulp.lpSum(x[f, s] for f in besoin.index for s in ue) >= part_ue * float(besoin.sum())
    return m.solve(pulp.HiGHS(msg=False))

parts = pd.Series(0.5, index=besoin.index)
parts[["Freinage", "Filtration"]] = 0.6
r1 = repartir_v2(cout, capacite, besoin, parts)
print("Coût avec 60 % pour Freinage et Filtration :", eur(r1.objective))
print("Gain mensuel :", eur(res.objective - r1.objective), "; gain annuel :", eur(12 * (res.objective - r1.objective)))
print("Le gain est négligeable : la règle des 50 % ne coûte presque rien sur ces deux familles.")
print("Où pèse-t-elle ? Somme des valeurs duales des contraintes de risque, par famille (€ par unité) :")
print(duales.filter(like="risque_").groupby(lambda n: n.split("_")[1]).sum().round(2).sort_values())""",
2: """# Exercice 2 — corrigé
print("Valeur duale de la capacité de Lyon :", round(duales["capacite_F01"], 2), "€ par unité")
print("Lyon n'utilise pas toute sa capacité actuelle : une unité de plus ne rapporte rien.")
cap = capacite.copy(); cap["F01"] += 1500
r2 = repartir(cout, cap, besoin)[0]
print("Gain mensuel vérifié par le modèle :", eur(res.objective - r2.objective), "contre un forfait de 900 € : offre à refuser.")""",
3: """# Exercice 3 — corrigé
besoin_crise = (besoin * 1.10).round(-1)
cap_crise = capacite.copy(); cap_crise["F05"] = 0
r3 = repartir(cout, cap_crise, besoin_crise)[0]
print("Sans dépannage :", r3.status_str, "– capacité restante", cap_crise.sum(), "pour un besoin de", besoin_crise.sum())

# Achat de dépannage : une variable de manque par famille, payée 35 % de plus que le meilleur coût rendu
cout_depannage = cout.min(axis=1) * 1.35
m = pulp.LpProblem("crise", pulp.LpMinimize)
S = cap_crise.index[cap_crise > 0]
x = {(f, s): m.add_variable(f"x_{f}_{s}", lowBound=0) for f in besoin_crise.index for s in S}
d = {f: m.add_variable(f"depannage_{f}", lowBound=0) for f in besoin_crise.index}
m += pulp.lpSum(float(cout.loc[f, s]) * x[f, s] for f, s in x) + pulp.lpSum(float(cout_depannage[f]) * d[f] for f in d)
for f in besoin_crise.index:
    m += pulp.lpSum(x[f, s] for s in S) + d[f] == float(besoin_crise[f])
    for s in S:
        m += x[f, s] <= 0.5 * float(besoin_crise[f])
for s in S:
    m += pulp.lpSum(x[f, s] for f in besoin_crise.index) <= float(cap_crise[s])
ue = fournisseurs.index[fournisseurs["union_europeenne"]]
m += pulp.lpSum(x[f, s] for f in besoin_crise.index for s in ue) >= 0.5 * float(besoin_crise.sum())
r = m.solve(pulp.HiGHS(msg=False))
plan = pd.DataFrame({s: {f: x[f, s].value() for f in besoin_crise.index} for s in S}).round(0) + 0.0
plan["dépannage"] = pd.Series({f: d[f].value() for f in d}).round(0) + 0.0
print(r.status_str); print(plan)
reference = repartir(cout, capacite, besoin_crise)[0].objective
print("Coût mensuel de crise :", eur(r.objective), "; surcoût par rapport à la même demande sans crise :", eur(r.objective - reference),
      "; sur le trimestre :", eur(3 * (r.objective - reference)))""",
},
"09": {
1: """# Exercice 1 — corrigé
def recalculer(detour, k_transport=1.0):
    \"\"\"Met à jour les distances et les coûts globaux du notebook pour un coefficient de détour et un multiplicateur de coût de transport.\"\"\"
    global dist, c_km, C_NAVETTE, d_lyon_site, cout_affect
    dist = pd.DataFrame(detour * haversine(clients["latitude"].to_numpy()[:, None], clients["longitude"].to_numpy()[:, None],
                                           sites["latitude"].to_numpy()[None, :], sites["longitude"].to_numpy()[None, :]),
                        index=clients.index, columns=sites.index)
    c_km = k_transport * cout_livraison_actuel / (volume * dist[LYON]).sum()      # recalibré sur la dépense réelle
    C_NAVETTE = 0.3 * c_km
    d_lyon_site = detour * haversine(sites.loc[LYON, "latitude"], sites.loc[LYON, "longitude"], sites["latitude"], sites["longitude"])
    cout_affect = pd.DataFrame(volume.to_numpy()[:, None] * (c_km * dist.to_numpy() + C_NAVETTE * d_lyon_site.to_numpy()[None, :]),
                               index=clients.index, columns=sites.index)

for detour in (1.2, 1.4):
    recalculer(detour)
    print(f"Coefficient de détour {detour} :")
    print(pd.DataFrame({f"{n} site(s)": bilan(*localiser(n_sites=n)) for n in (1, 2)}).T[["sites", "total", "part J+1"]])
    print()
recalculer(1.3)
print("Le coût total actuel ne bouge pas : le coût au km est recalibré sur la dépense réelle. "
      "En revanche, la part J+1 change, car le seuil de 500 km porte sur la distance routière estimée : "
      "le coefficient de détour mérite donc d'être vérifié sur des trajets réels.")""",
2: """# Exercice 2 — corrigé
lignes = {}
for k in np.arange(1.0, 3.01, 0.25):
    recalculer(1.3, k_transport=k)
    t1, t2 = bilan(*localiser(n_sites=1)), bilan(*localiser(n_sites=2))
    lignes[k] = {"1 site": t1["total"], "2 sites": t2["total"], "second site": t2["sites"].split(" + ")[1]}
recalculer(1.3)
seuil = pd.DataFrame(lignes).T
seuil["écart (2 − 1)"] = seuil["2 sites"].astype(float) - seuil["1 site"].astype(float)
print(seuil)
print("Le second site devient rentable sur le seul coût lorsque l'écart passe sous zéro, "
      "c'est-à-dire pour un coût de transport environ", seuil.index[(seuil["écart (2 − 1)"] < 0).argmax()], "fois le coût actuel.")""",
3: """# Exercice 3 — corrigé
PF = "Paris-Nord"
I = list(clients.index)
cout_lyon = cout_affect[LYON]
cout_pf = volume * (c_km * dist[PF] + C_NAVETTE * d_lyon_site[PF] + 0.15)       # livraison + navette + manutention
m = pulp.LpProblem("plateforme", pulp.LpMinimize)
a_pf = {i: m.add_variable(f"pf_{i}", lowBound=0, upBound=1) for i in I}
m += pulp.lpSum(float(cout_lyon[i]) * (1 - a_pf[i]) + float(cout_pf[i]) * a_pf[i] for i in I) + 45_000
m += (pulp.lpSum(float(volume[i] * (dist.at[i, LYON] <= J1_KM)) * (1 - a_pf[i]) + float(volume[i] * (dist.at[i, PF] <= J1_KM)) * a_pf[i]
                 for i in I) >= 0.95 * float(volume.sum()))
r = m.solve(pulp.HiGHS(msg=False))
part_pf = sum(volume[i] * a_pf[i].value() for i in I) / volume.sum()
comparaison = pd.DataFrame({
    "coût total annuel": [tableau.loc["1 site(s)", "total"], b_service["total"], round(r.objective)],
    "part J+1 visée": ["71 %", "95 %", "95 %"],
}, index=["Lyon seul", "Lyon + entrepôt Orléans", "Lyon + plateforme Paris-Nord"])
print(r.status_str, f"– part du volume passant par la plateforme : {part_pf:.0%}")
print(comparaison)
print("Surcoût de la plateforme par rapport à Lyon seul :", eur(r.objective - tableau.loc["1 site(s)", "total"]),
      "; à comparer au surcoût de l'entrepôt d'Orléans :", eur(surcout))
print("À vérifier avant de recommander : la plateforme suppose une navette de nuit depuis Lyon ; "
      "elle ne détient pas de stock, donc un article en rupture à Lyon reste en rupture pour les clients du Nord.")""",
},
"10": {
1: """# Exercice 1 — corrigé
q, D, pts = donnees_du_jour("2026-11-27")          # la boucle de la semaine a remplacé q, D et pts : on recharge le vendredi

def orientation(a, b, c):
    \"\"\"Signe du produit vectoriel AB × AC : de quel côté de la droite AB se trouve C.\"\"\"
    return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

def croisements(tournee):
    xy = [(pts.at[k, "longitude"], pts.at[k, "latitude"]) for k in tournee]
    aretes = list(zip(xy[:-1], xy[1:]))
    n = 0
    for i in range(len(aretes)):
        for j in range(i + 2, len(aretes)):
            if i == 0 and j == len(aretes) - 1:
                continue                                   # ces deux arêtes partagent le dépôt
            (A, B), (C, E) = aretes[i], aretes[j]
            if orientation(A, B, C) * orientation(A, B, E) < 0 and orientation(C, E, A) * orientation(C, E, B) < 0:
                n += 1
    return n

t_ppv = plus_proche_voisin(q.index)
print("Croisements – plus proche voisin :", croisements(t_ppv), "; après 2-opt :", croisements(deux_opt(t_ppv)))
print("Le 2-opt supprime tous les croisements : c'est une condition nécessaire, mais pas suffisante, d'optimalité.")""",
2: """# Exercice 2 — corrigé
def semaine_cw():
    global q, D, pts
    res = {}
    for jour in pd.date_range("2026-11-23", "2026-11-28"):
        q, D, pts = donnees_du_jour(jour)
        c = clarke_wright(q)
        res[JOURS[jour.dayofweek] + f" {jour:%d/%m}"] = {"camionnettes": len(c), "km": round(sum(longueur(r) for r in c))}
    return pd.DataFrame(res).T

base = semaine_cw()
ARRET = 8
rapide = semaine_cw()
ARRET = 12                                           # on rétablit l'hypothèse du chapitre
print(pd.concat({"arrêt 12 min": base, "arrêt 8 min": rapide}, axis=1))
gain = (cout(base["camionnettes"], base["km"]) - cout(rapide["camionnettes"], rapide["km"])).sum()
print(f"Gain sur la semaine : {gain:.0f} € ; sur 50 semaines : {50 * gain:,.0f} €".replace(",", " "))
print("Flotte nécessaire :", base["camionnettes"].max(), "→", rapide["camionnettes"].max(), "camionnettes")""",
3: """# Exercice 3 — corrigé
ANNECY = set(clients.index[clients["ville"] == "Annecy"])
LIMITE = 180                                          # 10 h pour un départ à 7 h, en minutes

def respecte_fenetre(tournee):
    t = 0.0
    for a, b in zip(tournee[:-1], tournee[1:-1]):
        t += D.at[a, b] / VITESSE * 60                # arrivée chez b
        if b in ANNECY and t > LIMITE:
            return False
        t += ARRET
    return True

def clarke_wright_fenetre(q):
    tournees = {i: ["DEPOT", i, "DEPOT"] for i in q.index}
    tournee_de = {i: i for i in q.index}
    charge = {i: q[i] for i in q.index}
    economies = sorted(((D.at["DEPOT", i] + D.at["DEPOT", j] - D.at[i, j], i, j)
                        for i in q.index for j in q.index if i < j), reverse=True)
    for s, i, j in economies:
        ri, rj = tournee_de[i], tournee_de[j]
        if ri == rj:
            continue
        A, B = tournees[ri], tournees[rj]
        if A[-2] == i and B[1] == j:   nouvelle = A[:-1] + B[1:]
        elif A[1] == i and B[-2] == j: nouvelle = B[:-1] + A[1:]
        elif A[-2] == i and B[-2] == j: nouvelle = A[:-1] + B[1:-1][::-1] + ["DEPOT"]
        elif A[1] == i and B[1] == j:  nouvelle = ["DEPOT"] + A[1:-1][::-1] + B[1:]
        else:
            continue
        if not respecte_fenetre(nouvelle):
            nouvelle = nouvelle[::-1]                   # la tournée peut se parcourir dans l'autre sens
        if charge[ri] + charge[rj] > CAPACITE or duree(nouvelle) > DUREE_MAX or not respecte_fenetre(nouvelle):
            continue
        tournees[ri], charge[ri] = nouvelle, charge[ri] + charge[rj]
        del tournees[rj], charge[rj]
        for k in nouvelle[1:-1]:
            tournee_de[k] = ri
    finales = []
    for t in tournees.values():
        t2 = deux_opt(t)                                # on n'accepte l'amélioration que si elle respecte la fenêtre
        finales.append(t2 if respecte_fenetre(t2) else (t2[::-1] if respecte_fenetre(t2[::-1]) else t))
    return finales

lignes = {}
for jour in pd.date_range("2026-11-23", "2026-11-28"):
    q, D, pts = donnees_du_jour(jour)
    sans, avec = clarke_wright(q), clarke_wright_fenetre(q)
    assert all(respecte_fenetre(t) for t in avec)
    lignes[JOURS[jour.dayofweek] + f" {jour:%d/%m}"] = {
        "clients d'Annecy": len(ANNECY & set(q.index)),
        "sans fenêtre : cam.": len(sans), "sans fenêtre : km": round(sum(longueur(r) for r in sans)),
        "avec fenêtre : cam.": len(avec), "avec fenêtre : km": round(sum(longueur(r) for r in avec))}
fen = pd.DataFrame(lignes).T
print(fen)
surcout = (cout(fen["avec fenêtre : cam."], fen["avec fenêtre : km"]) - cout(fen["sans fenêtre : cam."], fen["sans fenêtre : km"])).sum()
print(f"Coût de la fenêtre horaire sur la semaine : {surcout:.0f} € ; sur 50 semaines : {50 * surcout:,.0f} €".replace(",", " "))""",
},
"11": {
1: """# Exercice 1 — corrigé
resultats = {}
for cv in (0.25, 0.50):
    CV = cv                                            # duree_aleatoire lit la variable globale CV
    for n_prep, n_emb in [(3, 1), (3, 2)]:
        m, demi = repliquer(n_prep, n_emb)
        resultats[(cv, f"{n_prep} prép. / {n_emb} emb.")] = {"promesse tenue": round(m["promesse tenue"], 3),
                                                            "± IC": round(demi["promesse tenue"], 3),
                                                            "délai moyen (h)": round(m["délai moyen (h)"], 2)}
CV = 0.25                                              # on rétablit l'hypothèse du chapitre
print(pd.DataFrame(resultats).T)
print("Résultat contre-intuitif : doubler la variabilité change peu la promesse tenue. L'organisation à un poste est limitée "
      "par la capacité moyenne de l'emballage (occupation proche de 100 %), pas par les aléas ; celle à deux postes a assez de marge "
      "pour les absorber.")

# Dans une zone moins saturée (emballage un peu plus rapide), l'effet de la variabilité apparaît sur le délai
duree_emb_initiale = duree_emb
duree_emb = lambda c: 2.05 + 0.28 * c["unites"]
for cv in (0.25, 0.50):
    CV = cv
    m, demi = repliquer(3, 1)
    print(f"CV = {cv:.2f} : occupation emballage {m['occupation emballage']:.0%}, promesse tenue {m['promesse tenue']:.1%},"
          f" délai moyen {m['délai moyen (h)']:.2f} h")
CV, duree_emb = 0.25, duree_emb_initiale""",
2: """# Exercice 2 — corrigé
EMB_DEBUT, EMB_FIN, DEPART = 9 * 60, 17 * 60 + 30, 17 * 60 + 30
m_dec, demi_dec = repliquer(3, 1)
EMB_DEBUT, EMB_FIN, DEPART = 8 * 60 + 30, 17 * 60, 17 * 60          # on rétablit l'hypothèse du chapitre
m_2, demi_2 = repliquer(3, 2)
print(pd.DataFrame({
    "promesse tenue": [m_dec["promesse tenue"], m_2["promesse tenue"]],
    "± IC": [demi_dec["promesse tenue"], demi_2["promesse tenue"]],
    "délai moyen (h)": [m_dec["délai moyen (h)"], m_2["délai moyen (h)"]],
    "coût par jour (€)": [3 * COUT_PREP + COUT_EMB, 3 * COUT_PREP + 2 * COUT_EMB],
}, index=["horaire décalé, départ 17 h 30", "second poste d'emballage"]).round(3))
print("Le décalage ne crée aucune capacité : le poste reste saturé. Il aide seulement si les commandes tardives sont nombreuses, "
      "et il dépend de l'accord du messager.")""",
3: """# Exercice 3 — corrigé
rng_c = np.random.default_rng(42)
par_jour_initial = par_jour
par_jour = {d: np.vstack([v, v[rng_c.integers(len(v), size=int(round(0.2 * len(v))))]]) for d, v in par_jour_initial.items()}
print("Commandes par jour après croissance :", round(np.mean([len(v) for v in par_jour.values()])))
lignes = []
for n_prep in (3, 4, 5):
    for n_emb in (1, 2, 3):
        m, demi = repliquer(n_prep, n_emb)
        lignes.append({"préparateurs": n_prep, "postes d'emballage": n_emb, "promesse tenue": m["promesse tenue"],
                       "borne basse IC": m["promesse tenue"] - demi["promesse tenue"],
                       "coût par jour (€)": n_prep * COUT_PREP + n_emb * COUT_EMB})
par_jour = par_jour_initial                            # on rétablit les données du chapitre
croissance = pd.DataFrame(lignes).round(3)
print(croissance)
ok = croissance[(croissance["promesse tenue"] >= 0.98) & (croissance["borne basse IC"] >= 0.97)]
print("Organisation retenue :", ok.sort_values("coût par jour (€)").iloc[0].to_dict())""",
},
"12": {
1: """# Exercice 1 — corrigé
def controle_qualite(brut):
    s = brut.copy()
    s["horodatage"] = pd.to_datetime(s["horodatage"], format="%Y-%m-%dT%H:%M:%S")
    s = s.sort_values(["id_commande", "evenement", "horodatage"])
    s["jour"] = s.groupby("id_commande")["horodatage"].transform("min").dt.date
    ecart = s.groupby(["id_commande", "evenement"])["horodatage"].diff()
    s["double"] = ecart.notna() & (ecart < pd.Timedelta(seconds=30))
    propre = s[~s["double"]]
    f = propre.pivot_table(index="id_commande", columns="evenement", values="horodatage", aggfunc="first").reindex(columns=etapes)
    f["jour"] = propre.groupby("id_commande")["jour"].first()
    f["etape_manquante"] = f[etapes].isna().any(axis=1)
    durees = pd.DataFrame({a + " → " + b: (f[b] - f[a]).dt.total_seconds() / 60 for a, b in zip(etapes[1:-1], etapes[2:])})
    f["duree_negative"] = (durees < -1).any(axis=1)
    f["duree_sup_2h"] = (durees[["DEBUT_PREP → FIN_PREP", "DEBUT_EMB → FIN_EMB"]] > 120).any(axis=1)
    t = f.groupby("jour")[["etape_manquante", "duree_negative", "duree_sup_2h"]].sum()
    t.insert(0, "doubles scans", s.groupby("jour")["double"].sum())
    t.insert(0, "commandes", f.groupby("jour").size())
    return t

qualite = controle_qualite(pd.read_csv("../donnees/scans_entrepot.csv"))
print(qualite)
print()
print("Commandes avec au moins une étape manquante :", int(qualite["etape_manquante"].sum()))""",
2: """# Exercice 2 — corrigé
HEURES_PREP, HEURES_EMB, CIBLE = 8.5, 8.5, 0.85
charge = pd.DataFrame({
    "préparation (h)": flux.groupby("date")["duree_prep"].sum() / 60,
    "emballage (h)": flux.groupby("date")["duree_emb"].sum() / 60,
})
print(charge.describe().loc[["mean", "max"]].round(1))
besoin_prep = charge["préparation (h)"] / (HEURES_PREP * CIBLE)
besoin_emb = charge["emballage (h)"] / (HEURES_EMB * CIBLE)
print(f"Préparateurs nécessaires : {besoin_prep.mean():.2f} en moyenne, {besoin_prep.max():.2f} le jour le plus chargé"
      f" → {int(np.ceil(besoin_prep.max()))}")
print(f"Postes d'emballage nécessaires : {besoin_emb.mean():.2f} en moyenne, {besoin_emb.max():.2f} le jour le plus chargé"
      f" → {int(np.ceil(besoin_emb.max()))}")
occ_pointe = charge["préparation (h)"].max() / (3 * HEURES_PREP)
print(f"Avec trois préparateurs, l'occupation atteint {charge['préparation (h)'].mean() / (3 * HEURES_PREP):.0%} en moyenne "
      f"et {occ_pointe:.0%} le jour le plus chargé : la cible de 85 % est tout juste dépassée. Les temps mesurés ont consommé la marge ; "
      "un quatrième préparateur n'est justifié que si la simulation du chapitre 11, relancée avec ces paramètres, montre des promesses manquées. "
      "Côté emballage, deux postes restent nécessaires.")""",
3: """# Exercice 3 — corrigé
base = sqlite3.connect("../sorties/horizon.db")
c = pd.read_sql("SELECT * FROM commandes_entrepot", base, parse_dates=etapes)
k = pd.read_sql("SELECT * FROM colis", base, parse_dates=["PRIS_EN_CHARGE", "LIVRE"])
base.close()
c["jour"] = c["RECUE"].dt.strftime("%d/%m")          # étiquettes texte : évite les conflits d'axes de dates entre panneaux
c["promise"] = c["RECUE"].dt.hour < 14
c["tenue"] = (c["FIN_EMB"].dt.normalize() == c["RECUE"].dt.normalize()) & (c["FIN_EMB"].dt.hour < 17)
k["semaine"] = k["PRIS_EN_CHARGE"].dt.isocalendar().week

fig, axes = plt.subplots(2, 2, figsize=(10, 6))
c.groupby("jour").size().plot.bar(ax=axes[0, 0], rot=45, title="Commandes reçues par jour")
(c[c["promise"]].groupby("jour")["tenue"].mean() * 100).plot(ax=axes[0, 1], marker="o", title="% promesse tenue (reçues avant 14 h)")
axes[0, 1].set_ylim(0, 105)
c["duree_prep"].plot.hist(bins=40, ax=axes[1, 0], title="Durée de préparation (min)"); axes[1, 0].set_ylabel("commandes")
(k.groupby("zone")["jours_ouvres"].apply(lambda s: (s <= 1).mean()) * 100).plot.barh(ax=axes[1, 1], title="% livrés en J+1 par zone")
for ax in axes.flat:
    ax.set_xlabel("")
plt.tight_layout(); plt.show()

taux = k.groupby(["semaine", "ville"]).agg(colis=("numero", "count"), taux_j1=("jours_ouvres", lambda s: (s <= 1).mean()))
alertes = taux[(taux["colis"] >= 5) & (taux["taux_j1"] < 0.85)].round(2)
print("Alertes (ville sous 85 % de J+1 sur la semaine, au moins 5 colis) :")
print(alertes)""",
},
}

for ch in sys.argv[1:]:
    src = next(p for p in sorted((ROOT / "sources").glob(f"{ch}_*.py")) if "corrige" not in p.name)
    txt = src.read_text(encoding="utf-8")
    for n, code in SOL[ch].items():
        txt, k = re.subn(rf"^# %%\n# Exercice {n}\n", "# %%\n" + code + "\n", txt, flags=re.M)
        assert k == 1, (ch, n)
    txt = txt.replace("# %% [markdown]\n", "# %% [markdown]\n# > **Corrigé — version enseignant.**\n#\n", 1)
    out_src = ROOT / "sources" / f"{src.stem}_corrige.py"
    out_src.write_text(txt, encoding="utf-8")
    dest = ROOT / "corriges" / f"{src.stem}_corrige.ipynb"
    r = subprocess.run([sys.executable, str(ROOT / "outils" / "percent2nb.py"), str(out_src), str(dest)],
                       capture_output=True, text=True, cwd=ROOT)
    erreurs = [l for l in r.stdout.splitlines() if l.startswith("!!")]
    if r.returncode != 0:
        print(r.stderr[-3000:]); continue
    print(ch, "→", dest.name, "| erreurs :", erreurs or "aucune")
    # garder la version exécutée comme corrigé
    (ROOT / "corriges" / f"{src.stem}_corrige_execute.ipynb").replace(dest)
    out_src.unlink()
    sortie = [l for l in r.stdout.splitlines()]
    debut = max(i for i, l in enumerate(sortie) if l.startswith("--[")) if sortie else 0
    print("\n".join(sortie[-40:]))
