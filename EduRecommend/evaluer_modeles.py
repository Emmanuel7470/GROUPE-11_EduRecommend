"""ÉVALUATION des modèles de recommandation : qui a le meilleur score global ?

Lancer avec :  python evaluer_modeles.py        (environ 1 minute sur OULAD)
Résultat     :  precision_modeles.json, lu par app.py pour le bouton « Meilleur modèle ».

Ce fichier ne connaît pas OULAD : la fonction evaluer() reçoit les trois tableaux au format
standard (voir donnees_oulad.py) et tous ses réglages en paramètres. Seul le bloc tout en bas,
exécuté quand on lance le fichier, va chercher les données OULAD.

Deux situations sont mesurées, car le meilleur modèle n'est pas le même :

1. AVEC HISTORIQUE (split temporel) — pour chaque période, on coupe les interactions à
   `part_apprentissage`  (70 % par défaut), groupe par groupe. Les modèles apprennent
   sur le début ; on regarde si leurs N recommandations (mode découverte) font partie des
   ressources que l'étudiant consulte POUR LA PREMIÈRE FOIS ensuite.

2. SANS HISTORIQUE (nouvel inscrit) — un étudiant sur `part_nouveaux` est retiré et traité
   comme s'il n'avait jamais rien consulté ; on compare les N recommandations à tout ce qu'il
   a réellement consulté. Le KNN user n'est pas évalué ici : sans historique, il ne recommande rien.

Mesures : les cinq colonnes de la table model_evaluations de la base.
    precision   : part des N recommandations qui étaient de bonnes recommandations
    rappel      : part des ressources à retrouver que la liste a effectivement retrouvées
    hit         : part des étudiants ayant reçu au moins une bonne recommandation
    ndcg        : comme la précision, mais une bonne recommandation compte d'autant plus
                  qu'elle est placée haut dans la liste (position 1 vaut 1, position 10 vaut 0,29)
    couverture  : part du catalogue que le modèle recommande au moins une fois à quelqu'un.
Les quatre premières sont des moyennes sur les étudiants. Elles sont ensuite combinées en un
score global S, avec intervalle de confiance et analyse de sensibilité (voir score_global.py).

ÉVALUATION FIGÉE : seules les données d'origine sont évaluées. Les consultations faites dans
l'application et les ressources ajoutées par l'administrateur n'y entrent jamais (elles sont
dans la base MySQL, que ce fichier ne lit pas) : deux lancements donnent les mêmes chiffres.

Ici seulement, on se place volontairement « dans le passé » pour pouvoir vérifier les
recommandations. L'application, elle, utilise tout l'historique.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

from hybride import encode_profile, fit_profiles, hybrid_scores
from knn_users import fit_knn, knn_scores
from popularite import popularity_scores
from reco_utils import build_matrix, discovery_from_scores
from score_global import POIDS, analyser

__all__ = ["evaluer", "measure"]

TOUT = "tout"           # nom de la période unique quand les ressources n'ont pas de colonne periode


def measure(recommended, expected, n):
    """(precision, rappel, hit, ndcg) d'une liste ORDONNÉE de positions recommandées,
    face aux positions attendues. L'ordre ne compte que pour le ndcg."""
    good = [1.0 if int(i) in expected else 0.0 for i in recommended]
    hits = sum(good)
    # NDCG : chaque bonne recommandation rapporte 1 / log2(rang + 1), donc moins si elle est
    # placée bas. On divise par le meilleur score possible (toutes les bonnes en tête).
    dcg = sum(g / np.log2(rank + 2) for rank, g in enumerate(good))
    idcg = sum(1.0 / np.log2(rank + 2) for rank in range(min(n, len(expected))))
    return hits / n, hits / len(expected), float(hits > 0), (dcg / idcg if idcg else 0.0)


def evaluer(interactions, ressources, etudiants=None, caracteristiques=None, *,
            groupes=None, periodes=None, part_apprentissage=0.7, n=10, echantillon=1500,
            part_nouveaux=5, graine=0, poids_score=POIDS, n_bootstrap=2000, transformation=np.log1p,
            bavard=True):
    """Évalue popularité, KNN user et hybride. Renvoie le dictionnaire écrit dans le JSON.

    interactions, ressources, etudiants : les trois tableaux du format standard
    caracteristiques  : {colonne de etudiants: poids} pour l'hybride ; None = aucune
    groupes           : groupes (modules) évalués ; None = tous
    periodes          : périodes (présentations) évaluées ; None = toutes. Sans colonne
                        periode dans `ressources`, tout forme une seule période.
    part_apprentissage: part du temps servant à apprendre dans le split temporel
    n                 : taille de la liste recommandée
    echantillon       : nombre maximal d'étudiants évalués par période et par situation
    part_nouveaux     : 1 étudiant sur `part_nouveaux` joue le « nouvel inscrit »
    graine            : graine du hasard : mêmes chiffres à chaque lancement
    transformation    : mise à l'échelle des poids dans la matrice (voir reco_utils.build_matrix)"""
    rng = np.random.default_rng(graine)
    afficher = print if bavard else (lambda *a, **k: None)

    cat = ressources.copy()
    if "periode" not in cat.columns:
        cat["periode"] = TOUT
    if groupes is not None:
        cat = cat[cat["groupe"].isin(groupes)]
    if periodes is not None:
        cat = cat[cat["periode"].isin(periodes)]
    groupe_de = cat.set_index("id_ressource")["groupe"]
    periode_de = cat.set_index("id_ressource")["periode"]
    clicks = interactions[interactions["id_ressource"].isin(cat["id_ressource"])].copy()
    clicks["groupe"] = clicks["id_ressource"].map(groupe_de)
    clicks["periode"] = clicks["id_ressource"].map(periode_de)

    info = etudiants if etudiants is not None else pd.DataFrame(columns=["id_etudiant"])

    rows = []           # une ligne par (situation, modèle, étudiant) : l'identifiant permet
                        # de comparer deux modèles SUR LES MÊMES étudiants (écarts appariés)
    listes = []         # les ressources recommandées, dans le même ordre que rows
    taille_catalogue = 0
    for pres, c in clicks.groupby("periode"):
        sites = np.array(sorted(cat[cat["periode"] == pres]["id_ressource"]))
        site_index = {int(s): i for i, s in enumerate(sites)}
        site_groups = groupe_de.loc[sites].to_numpy()
        taille_catalogue += len(sites)
        info_p = info[info["periode"] == pres] if "periode" in info.columns else info
        profiles = info_p.drop_duplicates("id_etudiant").set_index("id_etudiant")

        def profile_of(student):
            return profiles.loc[student].to_dict() if student in profiles.index else {}

        def allowed_for(seen_sites):
            """Masque des ressources des groupes de l'étudiant (comme dans l'application)."""
            return np.isin(site_groups, list({groupe_de[s] for s in seen_sites}))

        def noter(situation, model, s, rec, expected):
            rows.append((situation, model, f"{pres}-{s}", pres, *measure(rec, expected, n)))
            listes.append([(pres, int(i)) for i in rec])

        # ---------------- 1) AVEC HISTORIQUE : passé -> futur ----------------
        cutoff = c.groupby("groupe")["date"].transform(lambda d: d.quantile(part_apprentissage))
        train, test = c[c["date"] <= cutoff], c[c["date"] > cutoff]
        students = sorted(train["id_etudiant"].unique())
        student_index = {s: i for i, s in enumerate(students)}
        X = build_matrix(train, student_index, site_index, transformation)
        pool_idx = np.arange(len(students))
        pop = popularity_scores(train, site_index)
        nn = fit_knn(X, pool_idx)
        P, columns = fit_profiles(profiles, students, caracteristiques)

        seen = train.groupby("id_etudiant")["id_ressource"].agg(set)
        future = test.groupby("id_etudiant")["id_ressource"].agg(set)
        # étudiants évaluables : un historique ET au moins une ressource nouvelle consultée ensuite
        users = [s for s in future.index if s in student_index and len(future[s] - seen[s])]
        users = list(rng.choice(users, size=min(echantillon, len(users)), replace=False)) if users else []
        for s in users:
            u = student_index[s]
            expected = {site_index[x] for x in future[s] - seen[s]}
            allowed = allowed_for(seen[s])
            p_u = encode_profile(profile_of(s), columns, caracteristiques)
            scores = {"pop": pop, "knn": knn_scores(u, X, nn, pool_idx),
                      "hybrid": hybrid_scores(u, X, pool_idx, P, p_u)}
            for model, sc in scores.items():
                rec = [] if sc is None else discovery_from_scores(u, X, sc, n, allowed)
                noter("avec_historique", model, s, rec, expected)

        # ---------------- 2) SANS HISTORIQUE : étudiants traités comme des nouveaux inscrits ----------------
        all_students = sorted(c["id_etudiant"].unique())
        full_index = {s: i for i, s in enumerate(all_students)}
        X_full = build_matrix(c, full_index, site_index, transformation)
        # une LISTE (et non un ensemble) : son ordre ne dépend que de la graine, même avec des
        # identifiants en texte, dont l'ordre dans un ensemble change d'un lancement à l'autre
        held_out = list(rng.choice(all_students, size=len(all_students) // part_nouveaux, replace=False))
        held_set = set(held_out)
        pool_students = [s for s in all_students if s not in held_set]
        pool_full = np.array([full_index[s] for s in pool_students], dtype=int)
        P_pool, columns_pool = fit_profiles(profiles, pool_students, caracteristiques)
        pop_pool = popularity_scores(c[~c["id_etudiant"].isin(held_set)], site_index)
        X_new = vstack([X_full, csr_matrix((1, X_full.shape[1]))], format="csr")     # dernière ligne : aucune interaction
        new_row = X_full.shape[0]
        consulted = c.groupby("id_etudiant")["id_ressource"].agg(set)
        for s in held_out[:echantillon]:
            expected = {site_index[x] for x in consulted[s]}
            allowed = allowed_for(consulted[s])
            p_u = encode_profile(profile_of(s), columns_pool, caracteristiques)
            scores = {"pop": pop_pool,
                      "hybrid": hybrid_scores(new_row, X_new, pool_full, P_pool, p_u)}
            for model, sc in scores.items():
                rec = [] if sc is None else discovery_from_scores(new_row, X_new, sc, n, allowed)
                noter("sans_historique", model, s, rec, expected)
        afficher(f"période {pres} : {len(users)} étudiants évalués avec historique, "
                 f"{min(len(held_out), echantillon)} sans")

    results = pd.DataFrame(rows, columns=["situation", "modele", "etudiant", "periode",
                                          "precision", "rappel", "hit", "ndcg"])
    out = {"protocole": f"top {n}, mode découverte ; avec historique : split temporel à "
                        f"{int(part_apprentissage * 100)} % ; sans historique : 1 étudiant sur "
                        f"{part_nouveaux} traité comme nouvel inscrit",
           "parametres": {"groupes": sorted(map(str, cat["groupe"].unique())),
                          "periodes": sorted(map(str, clicks["periode"].unique())),
                          "part_apprentissage": part_apprentissage, "n": n, "echantillon": echantillon,
                          "part_nouveaux": part_nouveaux, "graine": graine,
                          "caracteristiques": list(caracteristiques or {})},
           "nb_etudiants": {k: int(v) for k, v in (results.groupby("situation").size()
                                                   // results.groupby("situation")["modele"].nunique()).items()},
           "score_global": {}}

    # ---- les cinq mesures et le score global, situation par situation
    codes = {}
    for situation in results["situation"].unique():
        sub = results[results.situation == situation]
        students = sorted(sub["etudiant"].unique())
        pos = {s: i for i, s in enumerate(students)}
        par_etudiant, tableaux = {}, {}
        for model in dict.fromkeys(sub["modele"]):
            sm = sub[sub.modele == model]
            ordre = np.array([pos[s] for s in sm["etudiant"]])
            par_etudiant[model] = {}
            for k in ("precision", "rappel", "hit", "ndcg"):
                v = np.empty(len(students))
                v[ordre] = sm[k].to_numpy()
                par_etudiant[model][k] = v
            tab = np.full((len(students), n), -1, dtype=np.int64)     # -1 = case vide
            for i, ligne in zip(ordre, sm.index):
                for j, cle in enumerate(listes[ligne]):
                    tab[i, j] = codes.setdefault(cle, len(codes))
            tableaux[model] = tab
        analyse = analyser(par_etudiant, tableaux, taille_catalogue, poids=poids_score,
                           n_bootstrap=n_bootstrap)
        out[situation] = analyse.pop("mesures")
        out["score_global"][situation] = analyse

    # ---- détail par période, pour vérifier que le classement ne tient pas à une seule
    par_pres = results.groupby(["situation", "modele", "periode"])["precision"].mean().round(4)
    out["par_presentation"] = {}
    for (situation, model, pres), value in par_pres.items():
        out["par_presentation"].setdefault(situation, {}).setdefault(model, {})[pres] = float(value)

    # ---- écarts appariés mesure par mesure (précision et NDCG), avec leur marge à 95 %
    out["comparaisons"] = {}
    for mesure in ("precision", "ndcg"):
        for situation in results["situation"].unique():
            wide = results[results.situation == situation].pivot(index="etudiant", columns="modele",
                                                                 values=mesure)
            models = list(wide.columns)
            for i, a in enumerate(models):
                for b in models[i + 1:]:
                    d = wide[a] - wide[b]
                    marge = 1.96 * d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else float("inf")
                    gagnant = a if d.mean() > marge else (b if -d.mean() > marge else None)
                    out["comparaisons"].setdefault(situation, []).append(
                        {"mesure": mesure, "modeles": [a, b], "ecart": round(float(d.mean()), 4),
                         "marge_95": round(float(marge), 4), "gagnant": gagnant})

    for situation, a in out["score_global"].items():
        afficher(f"\n{situation} : " + ", ".join(f"{m} S = {v:.3f} [{a['IC95'][m][0]:.3f} ; "
                                                 f"{a['IC95'][m][1]:.3f}]" for m, v in a["S"].items()))
        afficher(f"   retenu : {a['retenu']} — {a['raison']}")
    return out


if __name__ == "__main__":
    # Seul endroit qui connaît OULAD : on charge ses données et on fixe ses réglages.
    import donnees_oulad as oulad

    interactions, ressources, etudiants = oulad.charger(avec_noms=False)
    resultat = evaluer(interactions, ressources, etudiants, oulad.CARACTERISTIQUES,
                       groupes=oulad.MODULES, periodes=None, part_apprentissage=0.7)
    sortie = Path(__file__).resolve().parent / "precision_modeles.json"
    sortie.write_text(json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRésultats enregistrés dans {sortie.name}")
