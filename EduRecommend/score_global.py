"""SCORE GLOBAL S : une seule note pour comparer les modèles, avec sa marge d'erreur.

    S = 0,40 NDCG@10 + 0,15 Precision@10 + 0,15 Recall@10 + 0,10 HitRate@10 + 0,20 Couverture

Chaque mesure est d'abord NORMALISÉE PAR LA POPULARITÉ, le modèle de référence :
    m̃(modèle) = m(modèle) / m(popularité)
La popularité vaut donc toujours S = 1, et S = 1,23 se lit « 23 % mieux que la popularité,
toutes mesures pondérées ». Contrairement à une division par le meilleur modèle, la note d'un
modèle ne change pas quand on en ajoute ou retire un autre.
(Si la popularité vaut 0 sur une mesure, cette mesure est divisée par le meilleur modèle.)

Trois garde-fous, demandés pour ne pas conclure trop vite :
  1. INTERVALLE DE CONFIANCE par bootstrap sur les étudiants : on retire des étudiants au
     hasard (avec remise), on recalcule les cinq mesures et S, et on recommence. Le tirage est
     le même pour tous les modèles (bootstrap APPARIÉ) : on mesure donc directement
     l'incertitude de l'ÉCART entre deux modèles. La couverture est recalculée sur les étudiants
     tirés (c'est une mesure de catalogue, pas une moyenne).
  2. RÈGLE D'ÉGALITÉ : si l'intervalle à 95 % de l'écart entre le meilleur S et un autre modèle
     contient 0, les deux ne sont pas départageables ; on retient alors le plus simple.
  3. SENSIBILITÉ AUX POIDS : pour chaque poids, la valeur à laquelle le classement s'inverse
     (les autres poids gardant leurs proportions), et la part de tirages de poids au hasard
     autour des poids proposés où chaque modèle gagne.

Ce fichier ne dépend ni de Streamlit ni d'OULAD.

Fonctions à appeler :
    mesures(par_etudiant, listes, taille_catalogue, lignes=None) -> {modèle: {mesure: valeur}}
    score(M, poids=POIDS, reference="pop")                      -> {modèle: S}
    analyser(par_etudiant, listes, taille_catalogue, ...)       -> dictionnaire complet (JSON)
"""
import numpy as np

__all__ = ["POIDS", "MESURES", "SIMPLICITE", "mesures", "score", "analyser"]

POIDS = {"ndcg": 0.40, "precision": 0.15, "rappel": 0.15, "hit": 0.10, "couverture": 0.20}
MESURES = list(POIDS)
PAR_ETUDIANT = ["ndcg", "precision", "rappel", "hit"]     # moyennes sur les étudiants
SIMPLICITE = ["pop", "knn", "hybrid"]                     # du plus simple au plus élaboré


def mesures(par_etudiant, listes, taille_catalogue, lignes=None):
    """Les cinq mesures de chaque modèle.

    par_etudiant : {modèle: {mesure: tableau numpy, une valeur par étudiant}}, les étudiants
                   dans le MÊME ordre pour tous les modèles
    listes       : {modèle: tableau (étudiants x N) des ressources recommandées, -1 = case vide}
    lignes       : positions des étudiants à prendre (un tirage bootstrap) ; None = tous"""
    M = {}
    for m, vals in par_etudiant.items():
        r = slice(None) if lignes is None else lignes
        M[m] = {k: float(np.mean(vals[k][r])) for k in PAR_ETUDIANT}
        vus = np.unique(listes[m][r])
        M[m]["couverture"] = float(np.sum(vus >= 0)) / taille_catalogue
    return M


def _references(M, reference):
    """Valeur par laquelle on divise chaque mesure."""
    ref = {}
    for k in MESURES:
        meilleur = max(M[m][k] for m in M)
        if reference in M and M[reference][k] > 0:
            ref[k] = M[reference][k]
        else:                       # référence absente ou nulle : on divise par le meilleur
            ref[k] = meilleur if meilleur > 0 else 1.0
    return ref


def score(M, poids=POIDS, reference="pop"):
    """S de chaque modèle. reference="pop" : normalisation par la popularité ;
    reference=None : normalisation par le meilleur modèle (l'ancienne version)."""
    ref = _references(M, reference)
    return {m: sum(poids[k] * M[m][k] / ref[k] for k in MESURES) for m in M}


def _repondere(poids, nom, valeur):
    """Poids où `nom` vaut `valeur` et où les autres gardent leurs proportions."""
    reste = 1.0 - poids[nom]
    return {k: (valeur if k == nom else poids[k] * (1.0 - valeur) / reste) for k in poids}


def _bascule(M, a, b, nom, poids, reference):
    """Valeur du poids `nom` pour laquelle S(a) = S(b) ; None si le classement ne s'inverse pas
    entre 0 et 1. L'écart S(a) - S(b) varie en ligne droite avec ce poids."""
    ecart = lambda v: (lambda s: s[a] - s[b])(score(M, _repondere(poids, nom, v), reference))
    e0, e1 = ecart(0.0), ecart(1.0)
    if e0 == e1:
        return None
    v = e0 / (e0 - e1)
    return round(v, 3) if 0.0 < v < 1.0 else None      # 0 ou 1 : simple égalité, pas une inversion


def _plus_simple(modeles, simplicite):
    return min(modeles, key=lambda m: simplicite.index(m) if m in simplicite else len(simplicite))


def analyser(par_etudiant, listes, taille_catalogue, poids=POIDS, reference="pop",
             n_bootstrap=2000, n_tirages_poids=20000, simplicite=SIMPLICITE, graine=12345):
    """Tout ce qu'il faut pour choisir un modèle dans UNE situation (avec ou sans historique) :
    mesures, S, intervalles de confiance, écarts appariés, sensibilité, modèle retenu."""
    rng = np.random.default_rng(graine)
    modeles = list(par_etudiant)
    n = len(next(iter(par_etudiant.values()))["ndcg"])
    M = mesures(par_etudiant, listes, taille_catalogue)
    S = score(M, poids, reference)
    classement = sorted(modeles, key=S.get, reverse=True)
    meilleur = classement[0]

    # ---- 1) bootstrap apparié : le même tirage d'étudiants pour tous les modèles
    tirages = {m: np.empty(n_bootstrap) for m in modeles}
    for b in range(n_bootstrap):
        lignes = rng.integers(0, n, n)
        Sb = score(mesures(par_etudiant, listes, taille_catalogue, lignes), poids, reference)
        for m in modeles:
            tirages[m][b] = Sb[m]
    ic = {m: [round(float(np.percentile(tirages[m], 2.5)), 4),
              round(float(np.percentile(tirages[m], 97.5)), 4)] for m in modeles}
    ecarts = []
    for m in classement[1:]:
        d = tirages[meilleur] - tirages[m]
        bas, haut = np.percentile(d, [2.5, 97.5])
        ecarts.append({"modeles": [meilleur, m], "ecart": round(S[meilleur] - S[m], 4),
                       "IC95": [round(float(bas), 4), round(float(haut), 4)],
                       "part_tirages_favorables": round(float(np.mean(d > 0)), 3),
                       "departageables": bool(bas > 0)})

    # ---- 2) règle d'égalité
    ex_aequo = [meilleur] + [e["modeles"][1] for e in ecarts if not e["departageables"]]
    retenu = _plus_simple(ex_aequo, simplicite)
    if len(ex_aequo) == 1:
        raison = f"{meilleur} a le meilleur score global, et son avance dépasse la marge d'erreur."
    else:
        raison = (f"{' et '.join(ex_aequo)} ne sont pas départageables : l'intervalle de confiance "
                  f"de leur écart de score global contient 0. Le plus simple, {retenu}, est retenu.")

    # ---- 3) sensibilité aux poids
    bascules = {f"{meilleur}-{m}": {k: _bascule(M, meilleur, m, k, poids, reference) for k in MESURES}
                for m in classement[1:]}
    alpha = np.array([poids[k] for k in MESURES]) * 50      # tirages centrés sur les poids proposés
    victoires = {m: 0 for m in modeles}
    for w in rng.dirichlet(alpha, n_tirages_poids):
        s = score(M, dict(zip(MESURES, w)), reference)
        victoires[max(s, key=s.get)] += 1

    return {
        "mesures": {m: {k: round(v, 4) for k, v in M[m].items()} for m in modeles},
        "S": {m: round(S[m], 4) for m in classement},
        "IC95": ic,
        "ecarts": ecarts,
        "ex_aequo": ex_aequo,
        "retenu": retenu,
        "raison": raison,
        "sensibilite": {
            "bascule_des_poids": bascules,
            "part_victoires_poids_aleatoires": {m: round(v / n_tirages_poids, 3)
                                                for m, v in victoires.items()},
        },
        "parametres": {"poids": poids, "normalisation": f"par le modèle {reference}" if reference
                       else "par le meilleur modèle", "n_bootstrap": n_bootstrap},
    }
