"""Construit notebooks/07_stocks.ipynb (énoncé) à partir de cellules définies ici."""
import nbformat as nbf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Chapitre 7 — Combien et quand commander ?

**Cas fil rouge : Horizon Pièces** (entreprise fictive), distributeur de pièces automobiles près de Lyon.

À la fin de ce notebook, vous saurez :

1. calculer la quantité économique de commande (formule de Wilson) et le coût total associé ;
2. calculer un stock de sécurité et un point de commande pour un taux de service visé, en tenant compte de la variabilité de la demande **et** du délai fournisseur ;
3. vérifier par simulation (Monte-Carlo) que la politique obtenue tient ses promesses ;
4. paramétrer d'un coup tous les articles d'une classe ABC.

> **Prérequis** : chapitres 2 (pandas) et 3 (nettoyage). Exécutez les cellules dans l'ordre (*Exécution > Tout exécuter* dans Colab).
""")

code(r"""
# Sur Google Colab uniquement : récupère les données du livre.
# Ailleurs (Jupyter, Anaconda), cette cellule ne fait rien.
import os, sys, subprocess
if "google.colab" in sys.modules:
    if not os.path.exists("../donnees"):
        subprocess.run(["git", "clone", "-q", "https://github.com/ifassiouen-blip/python-supply-chain.git", "/content/python-supply-chain"], check=False)
        os.chdir("/content/python-supply-chain/notebooks")
""")

code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

pd.set_option("display.float_format", lambda x: f"{x:,.2f}".replace(",", " "))
rng = np.random.default_rng(7)          # graine fixe : résultats reproductibles

# Dans Colab, les données sont lues depuis le dépôt GitHub du livre ;
# en local, depuis le dossier ../donnees
try:
    articles = pd.read_csv("../donnees/articles.csv")
    commandes = pd.read_csv("../donnees/commandes.csv")
except FileNotFoundError:
    URL = "https://raw.githubusercontent.com/<compte>/python-supply-chain/main/donnees/"
    articles = pd.read_csv(URL + "articles.csv")
    commandes = pd.read_csv(URL + "commandes.csv")

print(articles.shape, commandes.shape)
articles.head(3)
""")

md(r"""
## 7.1 Préparer la demande hebdomadaire

On reprend le nettoyage du chapitre 3 en version courte : doublons, dates à deux formats, références inconnues, quantités manquantes. **Les retours (quantités négatives) ne sont pas de la demande** : on les écarte du calcul.
""")

code(r"""
def nettoyer(cmd, art):
    cmd = cmd.drop_duplicates().copy()
    iso = pd.to_datetime(cmd["date"], format="%Y-%m-%d", errors="coerce")
    fr = pd.to_datetime(cmd["date"], format="%d/%m/%Y", errors="coerce")
    cmd["date"] = iso.fillna(fr)                       # jamais dayfirst=True sur des dates ISO !
    cmd = cmd[cmd["reference"].isin(art["reference"])]
    cmd = cmd.dropna(subset=["quantite"])
    return cmd[cmd["quantite"] > 0]

cmd = nettoyer(commandes, articles)
print(f"{len(commandes) - len(cmd)} lignes écartées ; période {cmd['date'].min():%d/%m/%Y} → {cmd['date'].max():%d/%m/%Y}")

# Demande hebdomadaire : une ligne par semaine, une colonne par référence (0 si pas de vente)
dem = (cmd.pivot_table(index=pd.Grouper(key="date", freq="W-SUN"), columns="reference",
                       values="quantite", aggfunc="sum", fill_value=0)
          .reindex(columns=articles["reference"], fill_value=0))
print(dem.shape, "→ semaines × références")
""")

md(r"""
On choisit comme exemple l'article qui pèse le plus en valeur de consommation (classe A).
""")

code(r"""
art = articles.set_index("reference")
valeur_annuelle = dem.mean() * 52 * art["prix_achat_eur"]
ref = valeur_annuelle.idxmax()
a = art.loc[ref]
d = dem[ref]

print(f"Article : {ref} – {a['designation']} – fournisseur {a['fournisseur']}")
print(f"Demande hebdomadaire moyenne : {d.mean():.1f} u ; écart-type : {d.std():.1f} u")
print(f"Délai fournisseur : {a['delai_moyen_jours']} j (écart-type {a['ecart_type_delai_jours']} j)")

ax = d.plot(figsize=(9, 3), title=f"Demande hebdomadaire – {ref}")
ax.set_ylabel("unités"); ax.set_xlabel("")
plt.tight_layout(); plt.show()
""")

md(r"""
## 7.2 Combien commander ? La quantité économique (Wilson)

On cherche la quantité $Q$ qui minimise la somme du **coût de passation** (une commande coûte $C_c$) et du **coût de possession** (garder une unité un an coûte $t \times p$) :

$$CT(Q) = \frac{D}{Q}\,C_c + \frac{Q}{2}\,t\,p \qquad\Longrightarrow\qquad Q^* = \sqrt{\frac{2\,D\,C_c}{t\,p}}$$

avec $D$ la demande annuelle, $p$ le prix d'achat unitaire et $t$ le taux annuel de possession. Hypothèse ici : $t = 20\,\%$.
""")

code(r"""
t_possession = 0.20                       # 20 % par an (hypothèse à valider avec le contrôle de gestion)
D = d.mean() * 52                         # demande annuelle estimée
Cc, p = a["cout_commande_eur"], a["prix_achat_eur"]

def cout_total(Q):
    return D / Q * Cc + Q / 2 * t_possession * p

Q_etoile = np.sqrt(2 * D * Cc / (t_possession * p))
print(f"D = {D:,.0f} u/an ; Q* = {Q_etoile:,.0f} u ; soit {D / Q_etoile:.1f} commandes par an")
print(f"Coût total annuel à Q* : {cout_total(Q_etoile):,.0f} €")

Q = np.linspace(Q_etoile * 0.3, Q_etoile * 2.5, 200)
plt.figure(figsize=(7, 3.5))
plt.plot(Q, D / Q * Cc, "--", label="passation")
plt.plot(Q, Q / 2 * t_possession * p, "--", label="possession")
plt.plot(Q, cout_total(Q), lw=2, label="coût total")
plt.axvline(Q_etoile, color="grey", lw=1)
plt.xlabel("quantité commandée Q (unités)"); plt.ylabel("€ / an"); plt.legend(); plt.tight_layout(); plt.show()
""")

md(r"""
**À retenir.** La courbe est très plate autour de $Q^*$ : commander 20 % de plus ou de moins ne coûte presque rien. On peut donc arrondir $Q^*$ à un conditionnement (carton, palette) sans scrupule.
""")

code(r"""
for ecart in (0.8, 1.2, 1.5):
    surcout = cout_total(Q_etoile * ecart) / cout_total(Q_etoile) - 1
    print(f"Q = {ecart:.0%} de Q* → surcoût de {surcout:.1%}")
""")

md(r"""
## 7.3 Quand commander ? Stock de sécurité et point de commande

On commande quand le stock disponible (stock physique + commandes en cours − réservations) atteint le **point de commande** $PC$. Ce stock doit couvrir la demande pendant le délai $L$, plus une marge contre les aléas : le **stock de sécurité** $SS$.

Si la demande par semaine a une moyenne $\bar d$ et un écart-type $\sigma_d$, et le délai (en semaines) une moyenne $L$ et un écart-type $\sigma_L$ :

$$\sigma_{DL} = \sqrt{L\,\sigma_d^2 + \bar d^{\,2}\,\sigma_L^2} \qquad SS = z\,\sigma_{DL} \qquad PC = \bar d\,L + SS$$

où $z$ est le quantile de la loi normale pour le **taux de service visé** $\alpha$ (probabilité de ne pas tomber en rupture pendant un cycle) : $z = \Phi^{-1}(\alpha)$.
""")

code(r"""
alpha = 0.95                                  # taux de service par cycle visé
z = norm.ppf(alpha)                           # ppf = quantile ; surtout pas cdf !
d_moy, s_d = d.mean(), d.std()
L = a["delai_moyen_jours"] / 7                # délai en SEMAINES, comme la demande
s_L = a["ecart_type_delai_jours"] / 7

s_DL_sans = np.sqrt(L) * s_d                                  # délai supposé fixe
s_DL = np.sqrt(L * s_d**2 + d_moy**2 * s_L**2)                # délai variable
SS_sans, SS = z * s_DL_sans, z * s_DL
PC = d_moy * L + SS

print(f"z = {z:.3f} ; L = {L:.2f} sem. ; σ_L = {s_L:.2f} sem.")
print(f"SS si le délai était fixe : {SS_sans:,.0f} u")
print(f"SS avec délai variable    : {SS:,.0f} u  (+{SS / SS_sans - 1:.0%})")
print(f"Point de commande         : {PC:,.0f} u")
print(f"Valeur immobilisée du SS  : {SS * p:,.0f} €")
""")

md(r"""
**Et avec une prévision ?** Le calcul ci-dessus suppose qu'on prévoit la demande par sa moyenne. Si l'on dispose d'une prévision (chapitre 6),
le risque ne vient plus de la variabilité de la demande, mais de **l'erreur de prévision** : on remplace $\sigma_d$ par l'écart-type
des erreurs de prévision à une semaine, mesuré hors apprentissage.
""")

code(r"""
def lissage_simple(y, alpha):
    prev = np.empty(len(y)); prev[0] = y.iloc[:8].mean()
    for t in range(1, len(y)):
        prev[t] = alpha * y.iloc[t - 1] + (1 - alpha) * prev[t - 1]
    return pd.Series(prev, index=y.index)

erreurs_prev = (d - lissage_simple(d, 0.1)).iloc[78:]          # 26 semaines de test du chapitre 6
s_e = erreurs_prev.std()
SS_prev = z * np.sqrt(L * s_e**2 + d_moy**2 * s_L**2)
print(f"Écart-type de la demande : {s_d:.1f} u ; écart-type des erreurs de prévision : {s_e:.1f} u")
print(f"SS fondé sur la demande : {SS:,.0f} u ; fondé sur l'erreur de prévision : {SS_prev:,.0f} u")
""")

md(r"""
**Le prix du service.** Le stock de sécurité grimpe très vite quand on vise un taux de service proche de 100 %.
""")

code(r"""
taux = np.linspace(0.80, 0.995, 60)
plt.figure(figsize=(7, 3.5))
plt.plot(taux * 100, norm.ppf(taux) * s_DL * p / 1000)
plt.xlabel("taux de service visé (%)"); plt.ylabel("valeur du stock de sécurité (milliers €)")
plt.tight_layout(); plt.show()
for x in (0.90, 0.95, 0.98, 0.99):
    print(f"{x:.0%} → SS = {norm.ppf(x) * s_DL:,.0f} u")
""")

md(r"""
## 7.4 Vérifier par simulation (Monte-Carlo)

Les formules reposent sur des hypothèses (demande normale, contrôle permanent du stock). Une **simulation** permet de vérifier la politique « commander $Q^*$ quand le stock disponible passe sous $PC$ » sur des milliers de semaines tirées au hasard dans l'historique réel.

On mesure deux indicateurs différents, souvent confondus :

- **taux de service par cycle** : part des cycles de réapprovisionnement sans aucune rupture (c'est ce que vise $z$) ;
- **taux de satisfaction en quantité** (*fill rate*) : part de la demande servie immédiatement.
""")

code(r"""
# Profil journalier réel : demande par jour calendaire (0 le dimanche et les jours sans vente)
jour = (cmd[cmd["reference"] == ref].groupby("date")["quantite"].sum()
          .reindex(pd.date_range("2024-12-02", "2026-11-29", freq="D"), fill_value=0))
semaines_hist = jour.values.reshape(-1, 7)          # 104 semaines réelles × 7 jours

def simuler(s, Q, semaines_hist, L_j, sL_j, nb_semaines=2000, revue=1, graine=1):
    # Politique (s, Q) : on contrôle le stock tous les `revue` jours ; si la position de stock
    # (stock net + commandes en cours) est <= s, on commande Q. Demande : semaines réelles
    # tirées au hasard dans l'historique. Délai : loi normale (jours). Ruptures en reliquats.
    g = np.random.default_rng(graine)
    demande = semaines_hist[g.integers(0, len(semaines_hist), nb_semaines)].ravel()
    stock, en_cours, arrivees = s + Q, 0, {}
    servi = stock_cumule = commandes = cycles = cycles_rupture = 0
    rupture = False
    for j, dmd in enumerate(demande):
        recu = arrivees.pop(j, 0)
        if recu:
            stock += recu; en_cours -= recu
            cycles += 1; cycles_rupture += rupture; rupture = False
        servi += min(dmd, max(stock, 0))
        stock -= dmd
        rupture = rupture or stock < 0
        stock_cumule += max(stock, 0)
        if j % revue == 0:
            while stock + en_cours <= s:
                delai = max(1, round(g.normal(L_j, sL_j)))
                arrivees[j + delai] = arrivees.get(j + delai, 0) + Q
                en_cours += Q; commandes += 1
    return {"service_cycle": round(float(1 - cycles_rupture / max(cycles, 1)), 3),
            "fill_rate": round(float(servi / demande.sum()), 3),
            "stock_moyen": round(float(stock_cumule / len(demande)), 1),
            "commandes_an": round(float(commandes / len(demande) * 365), 1)}

res = simuler(PC, round(Q_etoile), semaines_hist, a["delai_moyen_jours"], a["ecart_type_delai_jours"])
res
""")

md(r"""
**Et si l'ERP ne contrôle le stock qu'une fois par semaine ?** Entre deux contrôles, la demande continue : la période à protéger devient $L + R$ (délai + intervalle de revue $R$). La simulation compare trois situations.
""")

code(r"""
R = 1                                              # revue hebdomadaire (1 semaine)
s_DLR = np.sqrt((L + R) * s_d**2 + d_moy**2 * s_L**2)
PC_R = d_moy * (L + R) + z * s_DLR

comparaison = pd.DataFrame({
    "contrôle permanent, PC sur L": simuler(PC, round(Q_etoile), semaines_hist, a["delai_moyen_jours"], a["ecart_type_delai_jours"]),
    "contrôle hebdomadaire, PC sur L": simuler(PC, round(Q_etoile), semaines_hist, a["delai_moyen_jours"], a["ecart_type_delai_jours"], revue=7),
    "contrôle hebdomadaire, PC sur L + R": simuler(PC_R, round(Q_etoile), semaines_hist, a["delai_moyen_jours"], a["ecart_type_delai_jours"], revue=7),
}).T
comparaison.insert(0, "point de commande", np.round([PC, PC, PC_R]).astype(int))
comparaison
""")

md(r"""
## 7.5 Passer à l'échelle : paramétrer tous les articles

Une fonction appliquée à chaque référence donne la table de paramétrage à charger dans l'ERP. Taux de service différenciés par classe ABC (chapitre 4) : A = 98 %, B = 95 %, C = 90 %.
""")

code(r"""
def classe_abc(valeur):
    part = valeur.sort_values(ascending=False).cumsum() / valeur.sum()
    return pd.cut(part, [0, 0.80, 0.95, np.inf], labels=["A", "B", "C"], include_lowest=True)

def parametrer(ref, alpha, t=t_possession, R=1):
    # R = intervalle de revue en semaines (1 = contrôle hebdomadaire, 0 = contrôle permanent)
    a, d = art.loc[ref], dem[ref]
    D = d.mean() * 52
    Q = np.sqrt(2 * D * a["cout_commande_eur"] / (t * a["prix_achat_eur"]))
    L, sL = a["delai_moyen_jours"] / 7, a["ecart_type_delai_jours"] / 7
    s = np.sqrt((L + R) * d.std()**2 + d.mean()**2 * sL**2)
    SS = norm.ppf(alpha) * s
    return pd.Series({"Q_eco": int(np.ceil(Q)), "stock_securite": int(np.ceil(SS)),
                      "point_commande": int(np.ceil(d.mean() * (L + R) + SS)),
                      "valeur_SS_eur": round(SS * a["prix_achat_eur"])})

classes = classe_abc(valeur_annuelle)
cible = classes.map({"A": 0.98, "B": 0.95, "C": 0.90}).astype(float)
table = pd.DataFrame({r: parametrer(r, cible[r]) for r in articles["reference"]}).T
table.insert(0, "classe", classes.reindex(table.index))
table.head()
""")

code(r"""
synthese = table.groupby("classe", observed=True).agg(
    articles=("Q_eco", "size"), valeur_SS_eur=("valeur_SS_eur", "sum"))
synthese["part_valeur_SS"] = synthese["valeur_SS_eur"] / synthese["valeur_SS_eur"].sum()
synthese
""")

md(r"""
## 7.6 Pièges fréquents

1. **Mélanger les unités** : demande par semaine et délai en jours. Tout convertir dans la même unité avant de calculer.
2. **`norm.cdf` au lieu de `norm.ppf`** : on cherche le quantile $z$ (≈ 1,645 pour 95 %), pas une probabilité.
3. **Oublier la variabilité du délai** : pour un fournisseur lointain, c'est souvent elle qui pèse le plus.
4. **Confondre taux de service par cycle et taux de satisfaction en quantité** : ce ne sont pas les mêmes chiffres.
5. **Calculer sur des données non nettoyées** : doublons et retours faussent la moyenne et surtout l'écart-type.
6. **Appliquer la loi normale aux articles à demande intermittente** (beaucoup de semaines à zéro) : la simulation est alors plus fiable que la formule.

> ### Vérifier le code produit par une IA
> Si vous demandez ce calcul à un assistant d'IA, contrôlez au minimum : l'unité de chaque variable ; la présence du terme $\bar d^{\,2}\sigma_L^2$ ; l'usage de `ppf` ; le traitement des retours ; et **refaites tourner la simulation** pour vérifier le taux de service obtenu. Un code qui s'exécute sans erreur n'est pas un code juste.
""")

md(r"""
## 7.7 Exercices

**Niveau 1 — Application.** Pour l'article `HP-0002`, calculez $D$, $Q^*$, le stock de sécurité et le point de commande pour un taux de service de 95 % (revue continue).

**Niveau 2 — Analyse.**
- (a) Le contrôle de gestion estime finalement le taux de possession à 30 %. Que deviennent $Q^*$ et le coût total de l'article exemple ? Commentez.
- (b) Pour l'article exemple, tracez le taux de satisfaction en quantité simulé en fonction du taux de service par cycle visé (de 80 % à 98 %). Les deux indicateurs évoluent-ils de la même façon ?

**Niveau 3 — Mini-projet.** Le directeur logistique veut réduire de 15 % la valeur totale des stocks de sécurité sans dégrader le service ressenti par les clients des articles A. Proposez de nouveaux réglages (taux de service par classe, fiabilité des délais…), chiffrez le gain avec `parametrer`, puis vérifiez par simulation le taux de satisfaction obtenu sur 10 articles A et 10 articles C. Rédigez une recommandation d'une demi-page.
""")

code(r"""
# Exercice 1 — à vous de jouer
""")
code(r"""
# Exercice 2 (a)
""")
code(r"""
# Exercice 2 (b)
""")
code(r"""
# Exercice 3 — mini-projet
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
(ROOT / "notebooks").mkdir(exist_ok=True)
nbf.write(nb, ROOT / "notebooks" / "07_stocks.ipynb")
print("notebooks/07_stocks.ipynb écrit,", len(C), "cellules")
