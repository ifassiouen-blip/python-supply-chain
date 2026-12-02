"""Construit corriges/07_stocks_corrige.ipynb : l'énoncé + les solutions des exercices."""
import nbformat as nbf
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
nb = nbf.read(ROOT / "notebooks" / "07_stocks.ipynb", as_version=4)
sol = {
"# Exercice 1 — à vous de jouer": r'''# Exercice 1 — corrigé
r1 = "HP-0002"; a1, d1 = art.loc[r1], dem[r1]
D1 = d1.mean() * 52
Q1 = np.sqrt(2 * D1 * a1["cout_commande_eur"] / (t_possession * a1["prix_achat_eur"]))
L1, sL1 = a1["delai_moyen_jours"] / 7, a1["ecart_type_delai_jours"] / 7
SS1 = norm.ppf(0.95) * np.sqrt(L1 * d1.std()**2 + d1.mean()**2 * sL1**2)
PC1 = d1.mean() * L1 + SS1
print(f"{r1} : D = {D1:.0f} u/an ; Q* = {Q1:.1f} u ; SS = {SS1:.1f} u ; PC = {PC1:.1f} u")
print(f"Semaines sans vente : {(d1 == 0).mean():.0%} → demande intermittente : "
      "la loi normale est discutable, vérifier par simulation (piège n° 6).")''',
"# Exercice 2 (a)": r'''# Exercice 2 (a) — corrigé
for t_ in (0.20, 0.30):
    Qt = np.sqrt(2 * D * Cc / (t_ * p))
    CTt = D / Qt * Cc + Qt / 2 * t_ * p
    print(f"t = {t_:.0%} : Q* = {Qt:,.0f} u ; coût total = {CTt:,.0f} €/an")
print(f"Q* est multiplié par √(0,20/0,30) = {np.sqrt(0.2/0.3):.3f} ; le coût total par √1,5 = {np.sqrt(1.5):.3f}.")
print("Commenter : un stock plus cher à détenir pousse à commander plus souvent, en plus petites quantités.")''',
"# Exercice 2 (b)": r'''# Exercice 2 (b) — corrigé
alphas = np.arange(0.80, 0.995, 0.02)
resultats = []
for al in alphas:
    s_al = d_moy * L + norm.ppf(al) * s_DL
    r = simuler(s_al, round(Q_etoile), semaines_hist, a["delai_moyen_jours"], a["ecart_type_delai_jours"])
    resultats.append((al, r["service_cycle"], r["fill_rate"]))
res_b = pd.DataFrame(resultats, columns=["visé", "service par cycle simulé", "satisfaction en quantité simulée"])
ax = res_b.plot(x="visé", marker="o", figsize=(7, 3.5))
ax.plot([0.8, 0.99], [0.8, 0.99], "k:", lw=1, label="cible")
ax.set_xlabel("taux de service par cycle visé"); ax.legend(); plt.tight_layout(); plt.show()
print("Le taux de satisfaction en quantité reste au-dessus de 97 % même quand le service par cycle visé"
      " est de 80 % : les ruptures, quand elles arrivent, portent sur de petites quantités.")
res_b''',
"# Exercice 3 — mini-projet": r'''# Exercice 3 — corrigé (une solution possible)
def valeur_totale(cibles, reduction_sigmaL=1.0):
    tot = 0.0
    for r in articles["reference"]:
        a_ = art.loc[r].copy()
        if reduction_sigmaL != 1.0 and a_["cout_commande_eur"] == 80:     # fournisseurs importés
            a_["ecart_type_delai_jours"] *= reduction_sigmaL
        d_ = dem[r]
        L_, sL_ = a_["delai_moyen_jours"] / 7, a_["ecart_type_delai_jours"] / 7
        sig = np.sqrt((L_ + 1) * d_.std()**2 + d_.mean()**2 * sL_**2)
        tot += norm.ppf(cibles[classes[r]]) * sig * a_["prix_achat_eur"]
    return tot

base_ = valeur_totale({"A": 0.98, "B": 0.95, "C": 0.90})
scen = {
    "B 90 %, C 85 %": valeur_totale({"A": 0.98, "B": 0.90, "C": 0.85}),
    "B 90 %, C 80 %": valeur_totale({"A": 0.98, "B": 0.90, "C": 0.80}),
    "taux inchangés, σ délai importés ÷ 2": valeur_totale({"A": 0.98, "B": 0.95, "C": 0.90}, 0.5),
    "B 90 %, C 85 % + σ délai ÷ 2": valeur_totale({"A": 0.98, "B": 0.90, "C": 0.85}, 0.5),
    "A 95 %, B 90 %, C 85 %": valeur_totale({"A": 0.95, "B": 0.90, "C": 0.85}),
}
print(f"Valeur actuelle des stocks de sécurité : {base_:,.0f} €")
for k, v in scen.items():
    print(f"{k:<38} : {v:,.0f} € ({v / base_ - 1:+.1%})")

# Vérification par simulation (contrôle hebdomadaire) sur 10 articles A et 10 articles C
def verifier(r, alpha):
    a_, d_ = art.loc[r], dem[r]
    jr = (cmd[cmd["reference"] == r].groupby("date")["quantite"].sum()
            .reindex(pd.date_range("2024-12-02", "2026-11-29", freq="D"), fill_value=0))
    pr = parametrer(r, alpha)
    return simuler(pr["point_commande"], max(1, int(pr["Q_eco"])), jr.values.reshape(-1, 7),
                   a_["delai_moyen_jours"], a_["ecart_type_delai_jours"], revue=7)["fill_rate"]
echant_A = classes[classes == "A"].index[:10]
echant_C = classes[classes == "C"].index[:10]
print(f"Satisfaction moyenne simulée – A à 98 % : {np.mean([verifier(r, 0.98) for r in echant_A]):.1%}")
print(f"Satisfaction moyenne simulée – A à 95 % : {np.mean([verifier(r, 0.95) for r in echant_A]):.1%}")
print(f"Satisfaction moyenne simulée – C à 85 % : {np.mean([verifier(r, 0.85) for r in echant_C]):.1%}")''',
}
for c in nb.cells:
    if c.cell_type == "code" and c.source.strip() in sol:
        c.source = sol[c.source.strip()]
nb.cells.append(nbf.v4.new_markdown_cell(
"""**Recommandation (éléments attendus).** Baisser les seuls taux de B et C ne suffit pas : ces classes pèsent environ un quart de la valeur des stocks de sécurité. """
"""Deux leviers complémentaires atteignent l'objectif : (1) fiabiliser les délais des fournisseurs importés (réduire leur écart-type), et """
"""(2) constater, grâce à la simulation, que le contrôle hebdomadaire avec point de commande sur L + R sur-protège les articles A : """
"""un taux par cycle de 95 % y donne encore un taux de satisfaction en quantité proche de 100 %. Le service perçu par les clients des articles A n'est donc pas dégradé. """
"""À présenter avec les chiffres obtenus ci-dessus et les limites : hypothèse de loi normale, données d'un seul exercice, coûts de rupture non chiffrés."""))
nb.cells.insert(0, nbf.v4.new_markdown_cell("> **Corrigé** — version enseignant. Les solutions des exercices sont en fin de notebook."))
(ROOT / "corriges").mkdir(exist_ok=True)
nbf.write(nb, ROOT / "corriges" / "07_stocks_corrige.ipynb")
print("corrige écrit")
