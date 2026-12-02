"""Génère les flux de données « 4.0 » d'Horizon Pièces (chapitre 12). Données fictives.
- donnees/scans_entrepot.csv : journal des scans de l'entrepôt (événements horodatés) du 16 au 27 novembre 2026
- donnees/suivi_colis.json : réponse simulée de l'API du transporteur (messagerie) pour les mêmes jours
Usage : python outils/generer_flux_40.py"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
rng = np.random.default_rng(2030)

cmd = pd.read_csv(ROOT / "donnees" / "commandes_propres.csv", parse_dates=["date"])
clients = pd.read_csv(ROOT / "donnees" / "clients.csv").set_index("client")
jours = pd.bdate_range("2026-11-16", "2026-11-27")          # lundi au vendredi, deux semaines
cmds = (cmd[cmd["date"].isin(jours)].groupby(["date", "client"])
        .agg(lignes=("reference", "count"), unites=("quantite", "sum")).reset_index())

PROFIL = np.array([3, 9, 12, 11, 9, 6, 8, 10, 9, 8, 7, 4], dtype=float)   # 7 h → 18 h
CV = 0.25
def lognorm(m):
    s = np.sqrt(np.log(1 + CV ** 2))
    return m * rng.lognormal(-s ** 2 / 2, s)

def ordonnancer(t_dispo, durees, n_op, debut, fin, noms):
    """File FIFO simple avec n_op opérateurs travaillant de debut à fin (minutes du jour), sur plusieurs jours."""
    libre = [0.0] * n_op
    res = []
    for t, d in zip(t_dispo, durees):
        k = int(np.argmin(libre))
        s = max(t, libre[k])
        jour, h = divmod(s, 1440)
        if h < debut:
            s = jour * 1440 + debut
        elif h >= fin:
            s = (jour + 1) * 1440 + debut
        libre[k] = s + d
        res.append((s, s + d, noms[k]))
    return res

evts = []
colis = []
base = pd.Timestamp("2026-11-16")
for j, (date, g) in enumerate(cmds.groupby("date")):
    jour_idx = (date - base).days
    n = len(g)
    heures = rng.choice(np.arange(7, 19), size=n, p=PROFIL / PROFIL.sum())
    arrivee = np.sort(jour_idx * 1440 + heures * 60 + rng.uniform(0, 60, n))
    g = g.sample(frac=1, random_state=int(rng.integers(1e6))).reset_index(drop=True)
    g["arrivee"] = arrivee
    g["id_commande"] = [f"CMD-{date:%Y%m%d}-{i:03d}" for i in range(1, n + 1)]
    # temps « réels », un peu plus longs que les hypothèses du chapitre 11
    d_prep = [lognorm(4.5 + 1.7 * l + 0.1 * u) for l, u in zip(g["lignes"], g["unites"])]
    prep = ordonnancer(g["arrivee"], d_prep, 3, 8 * 60, 16 * 60 + 30, ["P01", "P02", "P03"])
    d_emb = [lognorm(2.15 + 0.3 * u) for u in g["unites"]]
    ordre = np.argsort([p[1] for p in prep])
    emb_tmp = ordonnancer([prep[i][1] for i in ordre], [d_emb[i] for i in ordre], 2, 8 * 60 + 30, 17 * 60, ["E01", "E02"])
    emb = [None] * n
    for pos, i in enumerate(ordre):
        emb[i] = emb_tmp[pos]
    for i, r in g.iterrows():
        terminal_prep = {"P01": "T03", "P02": "T04", "P03": "T07"}[prep[i][2]]
        terminal_emb = {"E01": "T11", "E02": "T12"}[emb[i][2]]
        evts += [
            (r["arrivee"], r["id_commande"], r["client"], "RECUE", "SYS", "ERP"),
            (prep[i][0], r["id_commande"], r["client"], "DEBUT_PREP", prep[i][2], terminal_prep),
            (prep[i][1], r["id_commande"], r["client"], "FIN_PREP", prep[i][2], terminal_prep),
            (emb[i][0], r["id_commande"], r["client"], "DEBUT_EMB", emb[i][2], terminal_emb),
            (emb[i][1], r["id_commande"], r["client"], "FIN_EMB", emb[i][2], terminal_emb),
        ]
        # colis confiés au messager (clients hors de la zone des camionnettes)
        lat, lon = clients.loc[r["client"], ["latitude", "longitude"]]
        la1, lo1, la2, lo2 = map(np.radians, (45.73, 4.93, lat, lon))
        dist = 1.3 * 6371 * 2 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
        if dist <= 150:
            continue
        jour_fin, h_fin = divmod(emb[i][1], 1440)
        jour_depart = jour_fin if h_fin <= 17 * 60 else jour_fin + 1
        depart = pd.Timestamp("2026-11-16") + pd.Timedelta(days=int(jour_depart)) + pd.Timedelta(hours=17, minutes=int(rng.integers(0, 25)))
        while depart.dayofweek >= 5:
            depart += pd.Timedelta(days=1)
        p_j1 = 0.93 if dist <= 600 else 0.15
        n_jours = 1 if rng.random() < p_j1 else 2 + int(rng.random() < 0.2)
        livraison = depart.normalize() + pd.offsets.BDay(n_jours) + pd.Timedelta(hours=8) + pd.Timedelta(minutes=int(rng.integers(0, 600)))
        e = [{"code": "PRIS_EN_CHARGE", "horodatage": depart.isoformat(), "lieu": "Saint-Priest"},
             {"code": "EN_TRANSIT", "horodatage": (depart + pd.Timedelta(hours=3)).isoformat(), "lieu": "Hub messagerie"}]
        if rng.random() < 0.04:                          # client absent : échec puis livraison le jour ouvré suivant
            e.append({"code": "ECHEC_LIVRAISON", "horodatage": livraison.isoformat(), "lieu": clients.loc[r["client"], "ville"],
                      "motif": "destinataire absent"})
            livraison = livraison.normalize() + pd.offsets.BDay(1) + pd.Timedelta(hours=9, minutes=int(rng.integers(0, 300)))
        e.append({"code": "LIVRE", "horodatage": livraison.isoformat(), "lieu": clients.loc[r["client"], "ville"]})
        colis.append({"numero": f"HP{date:%m%d}{i:04d}", "commande": r["id_commande"], "client": r["client"],
                      "poids_kg": round(float(0.6 + 1.9 * r["unites"] * rng.uniform(0.7, 1.3)), 1),
                      "evenements": e})

scans = pd.DataFrame(evts, columns=["minute", "id_commande", "client", "evenement", "operateur", "terminal"])
scans["horodatage"] = base + pd.to_timedelta(scans["minute"], unit="min")
scans["horodatage"] = scans["horodatage"].dt.round("s")

# --- défauts réalistes ---
# 1) le terminal T07 a une horloge en avance d'une heure le 19 novembre (passage mal réglé à l'heure d'hiver)
mask = (scans["terminal"] == "T07") & (scans["horodatage"].dt.date == pd.Timestamp("2026-11-19").date())
scans.loc[mask, "horodatage"] += pd.Timedelta(hours=1)
# 2) doubles scans (bip répété quelques secondes plus tard)
dbl = scans[scans["evenement"] != "RECUE"].sample(frac=0.012, random_state=1).copy()
dbl["horodatage"] += pd.to_timedelta(rng.integers(1, 6, len(dbl)), unit="s")
# 3) scans de fin de préparation oubliés
oubli = scans[scans["evenement"] == "FIN_PREP"].sample(frac=0.006, random_state=2).index
scans = pd.concat([scans.drop(index=oubli), dbl]).sort_values("horodatage")
scans["horodatage"] = scans["horodatage"].dt.strftime("%Y-%m-%dT%H:%M:%S")
scans[["horodatage", "id_commande", "client", "evenement", "operateur", "terminal"]].to_csv(ROOT / "donnees" / "scans_entrepot.csv", index=False)

reponse = {"transporteur": "Messagerie fictive", "version_api": "2.1", "genere_le": "2026-12-01T06:00:00",
           "pagination": {"page": 1, "par_page": len(colis), "total": len(colis)}, "colis": colis}
(ROOT / "donnees" / "suivi_colis.json").write_text(json.dumps(reponse, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(scans), "scans ;", len(colis), "colis")
