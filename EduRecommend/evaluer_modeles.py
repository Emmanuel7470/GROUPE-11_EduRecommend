"""ÉVALUATION des modèles de recommandation : qui a la meilleure précision ?

Lancer avec :  python evaluer_modeles.py        (2 à 3 minutes)
Résultat     :  precision_modeles.json, lu par app.py pour le bouton « Meilleur modèle ».

Deux situations sont mesurées, car le meilleur modèle n'est pas le même :

1. AVEC HISTORIQUE (split temporel) — pour chaque présentation, on coupe les clics à 70 % du
   temps (par module). Les modèles apprennent sur le début ; on regarde si leurs 10 recommandations
   (mode découverte) font partie des ressources que l'étudiant consulte POUR LA PREMIÈRE FOIS ensuite.

2. SANS HISTORIQUE (nouvel inscrit) — 20 % des étudiants sont retirés et traités comme s'ils
   n'avaient jamais cliqué ; on compare les 10 recommandations à tout ce qu'ils ont réellement
   consulté. Le KNN user n'est pas évalué ici : sans historique, il ne recommande rien.

Mesures : les cinq colonnes de la table model_evaluations de la base.
    precision   : part des 10 recommandations qui étaient de bonnes recommandations
    rappel      : part des ressources à retrouver que la liste a effectivement retrouvées
    hit         : part des étudiants ayant reçu au moins une bonne recommandation
    ndcg        : comme la précision, mais une bonne recommandation compte d'autant plus
                  qu'elle est placée haut dans la liste (position 1 vaut 1, position 10 vaut 0,29)
    couverture  : part du catalogue que le modèle recommande au moins une fois à quelqu'un.
                  Ce n'est pas une moyenne par étudiant : elle se calcule sur tout le monde à la
                  fois. Une couverture basse signale un modèle qui propose toujours la même chose.
Les quatre premières sont des moyennes sur les étudiants.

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

BASE_DIR = Path(__file__).resolve().parent
MODULES = ["BBB", "DDD", "FFF"]
N = 10                  # taille de la liste recommandée
TRAIN_SHARE = 0.7       # part du temps utilisée pour apprendre
SAMPLE = 1500           # étudiants évalués par présentation (tirés au hasard)
HELD_OUT_SHARE = 5      # 1 étudiant sur 5 joue le rôle du « nouvel inscrit »
rng = np.random.default_rng(0)      # graine fixe : on retrouve les mêmes chiffres à chaque lancement


def measure(recommended, expected):
    """(precision, rappel, hit, ndcg) d'une liste ORDONNÉE de positions recommandées,
    face aux positions attendues. L'ordre ne compte que pour le ndcg."""
    good = [1.0 if int(i) in expected else 0.0 for i in recommended]
    hits = sum(good)
    # NDCG : chaque bonne recommandation rapporte 1 / log2(rang + 1), donc moins si elle est
    # placée bas. On divise par le meilleur score possible (toutes les bonnes en tête).
    dcg = sum(g / np.log2(rank + 2) for rank, g in enumerate(good))
    idcg = sum(1.0 / np.log2(rank + 2) for rank in range(min(N, len(expected))))
    return hits / N, hits / len(expected), float(hits > 0), (dcg / idcg if idcg else 0.0)


def main():
    cat = pd.read_csv(BASE_DIR / "edurecommend_ressources_filtrees.csv")
    clicks = pd.read_csv(BASE_DIR / "edurecommend_clics_filtres.csv")
    clicks = clicks[clicks["id_site"].isin(cat["id_site"])]
    info = pd.read_excel(BASE_DIR / "edurecommend_caracteristiques_etudiants.xlsx")
    info = info[info["code_module"].isin(MODULES)].sort_values("code_presentation")
    module_of = cat.set_index("id_site")["code_module"]

    rows = []           # une ligne par (situation, modèle, étudiant) : l'identifiant permet
                        # de comparer deux modèles SUR LES MÊMES étudiants (écarts appariés)
    recommandees = {}   # (situation, modèle) -> ressources recommandées au moins une fois
    taille_catalogue = 0
    for pres, c in clicks.groupby("code_presentation"):
        sites = np.array(sorted(cat[cat["code_presentation"] == pres]["id_site"]))
        site_index = {int(s): i for i, s in enumerate(sites)}
        site_modules = module_of.loc[sites].to_numpy()
        taille_catalogue += len(sites)
        profiles = info[info["code_presentation"] == pres].drop_duplicates("id_student").set_index("id_student")

        def profile_of(student):
            return profiles.loc[student].to_dict() if student in profiles.index else {}

        def allowed_for(seen_sites):
            """Masque des ressources des modules de l'étudiant (comme dans l'application)."""
            return np.isin(site_modules, list({module_of[s] for s in seen_sites}))

        # ---------------- 1) AVEC HISTORIQUE : passé (70 %) -> futur (30 %) ----------------
        cutoff = c.groupby("code_module")["date"].transform(lambda d: d.quantile(TRAIN_SHARE))
        train, test = c[c["date"] <= cutoff], c[c["date"] > cutoff]
        students = sorted(train["id_student"].unique())
        student_index = {s: i for i, s in enumerate(students)}
        X = build_matrix(train, student_index, site_index)
        pool_idx = np.arange(len(students))
        pop = popularity_scores(train, site_index)
        nn = fit_knn(X, pool_idx)
        P, columns = fit_profiles(profiles, students)

        seen = train.groupby("id_student")["id_site"].agg(set)
        future = test.groupby("id_student")["id_site"].agg(set)
        # étudiants évaluables : un historique ET au moins une ressource nouvelle consultée ensuite
        users = [s for s in future.index if s in student_index and len(future[s] - seen[s])]
        users = list(rng.choice(users, size=min(SAMPLE, len(users)), replace=False))
        for s in users:
            u = student_index[s]
            expected = {site_index[x] for x in future[s] - seen[s]}
            allowed = allowed_for(seen[s])
            scores = {
                "pop": pop,
                "knn": knn_scores(u, X, nn, pool_idx),
                "hybrid": hybrid_scores(u, X, pool_idx, P, encode_profile(profile_of(s), columns)),
            }
            for model, sc in scores.items():
                rec = [] if sc is None else discovery_from_scores(u, X, sc, N, allowed)
                rows.append(("avec_historique", model, f"{pres}-{s}", *measure(rec, expected)))
                recommandees.setdefault(("avec_historique", model), set()).update(
                    (pres, int(i)) for i in rec)

        # ---------------- 2) SANS HISTORIQUE : étudiants traités comme des nouveaux inscrits ----------------
        all_students = sorted(c["id_student"].unique())
        full_index = {s: i for i, s in enumerate(all_students)}
        X_full = build_matrix(c, full_index, site_index)
        held_out = set(rng.choice(all_students, size=len(all_students) // HELD_OUT_SHARE, replace=False))
        pool_students = [s for s in all_students if s not in held_out]
        pool_full = np.array([full_index[s] for s in pool_students])
        P_pool, columns_pool = fit_profiles(profiles, pool_students)
        pop_pool = popularity_scores(c[~c["id_student"].isin(held_out)], site_index)
        X_new = vstack([X_full, csr_matrix((1, X_full.shape[1]))], format="csr")     # dernière ligne : aucun clic
        new_row = X_full.shape[0]
        consulted = c.groupby("id_student")["id_site"].agg(set)
        for s in list(held_out)[:SAMPLE]:
            expected = {site_index[x] for x in consulted[s]}
            allowed = allowed_for(consulted[s])
            scores = {
                "pop": pop_pool,
                "hybrid": hybrid_scores(new_row, X_new, pool_full, P_pool, encode_profile(profile_of(s), columns_pool)),
            }
            for model, sc in scores.items():
                rec = [] if sc is None else discovery_from_scores(new_row, X_new, sc, N, allowed)
                rows.append(("sans_historique", model, f"{pres}-{s}", *measure(rec, expected)))
                recommandees.setdefault(("sans_historique", model), set()).update(
                    (pres, int(i)) for i in rec)
        print(f"présentation {pres} : {len(users)} étudiants évalués")

    results = pd.DataFrame(rows, columns=["situation", "modele", "etudiant",
                                          "precision", "rappel", "hit", "ndcg"])
    table = results.groupby(["situation", "modele"], sort=False)[
        ["precision", "rappel", "hit", "ndcg"]].mean().round(4)
    table["couverture"] = [round(len(recommandees.get(idx, ())) / taille_catalogue, 4)
                           for idx in table.index]
    print("\n", table.to_string())

    out = {"protocole": f"top {N}, mode découverte ; avec historique : split temporel à {int(TRAIN_SHARE * 100)} % ; "
                        f"sans historique : 1 étudiant sur {HELD_OUT_SHARE} traité comme nouvel inscrit",
           "nb_etudiants": {k: int(v) for k, v in (results.groupby("situation").size()
                                                   // results.groupby("situation")["modele"].nunique()).items()}}
    for (situation, model), r in table.iterrows():
        out.setdefault(situation, {})[model] = {k: float(v) for k, v in r.items()}

    # ---- détail par présentation, pour vérifier que le classement ne tient pas à une seule
    results["presentation"] = results["etudiant"].str.split("-").str[0]
    par_pres = results.groupby(["situation", "modele", "presentation"])["precision"].mean().round(4)
    out["par_presentation"] = {}
    for (situation, model, pres), value in par_pres.items():
        out["par_presentation"].setdefault(situation, {}).setdefault(model, {})[pres] = float(value)

    # ---- départager les modèles : écart entre deux modèles sur les MÊMES étudiants.
    # Sans cela on classerait des modèles séparés par moins que l'incertitude de la mesure.
    print("\n écarts entre modèles (mêmes étudiants, marge à 95 %)")
    out["comparaisons"] = {}
    for mesure in ("precision", "ndcg"):
        for situation in results["situation"].unique():
            wide = results[results.situation == situation].pivot(index="etudiant", columns="modele",
                                                                 values=mesure)
            models = list(wide.columns)
            for i, a in enumerate(models):
                for b in models[i + 1:]:
                    d = wide[a] - wide[b]
                    marge = 1.96 * d.std(ddof=1) / len(d) ** 0.5
                    gagnant = a if d.mean() > marge else (b if -d.mean() > marge else None)
                    out["comparaisons"].setdefault(situation, []).append(
                        {"mesure": mesure, "modeles": [a, b], "ecart": round(float(d.mean()), 4),
                         "marge_95": round(float(marge), 4), "gagnant": gagnant})
                    verdict = f"{gagnant} devant" if gagnant else "ÉGALITÉ (non départageables)"
                    print(f"   {mesure:9} {situation:16} {a:>6} - {b:<6} : {100 * d.mean():+.2f} "
                          f"± {100 * marge:.2f} points  ->  {verdict}")
    (BASE_DIR / "precision_modeles.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nRésultats enregistrés dans precision_modeles.json")


if __name__ == "__main__":
    main()
