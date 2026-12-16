"""RÉGLAGE de K et ALPHA sur un découpage de VALIDATION, séparé du test.

Pourquoi : K et ALPHA doivent être choisis sur des données qui ne servent pas à publier
le résultat, sinon on juge un réglage sur ce qui l'a produit. Ce script met donc en place
un troisième jeu de données, et n'utilise JAMAIS le test.

Comme evaluer_modeles.py, ce fichier ne connaît pas OULAD : regler() reçoit les trois tableaux
au format standard (voir donnees_oulad.py) et ses réglages en paramètres ; seul le bloc du bas
charge OULAD.

1. AVEC HISTORIQUE — découpage temporel emboîté, par groupe (module) et par période :
       interactions <= 55 %          apprentissage de validation
       55 % < interactions <= 70 %   validation (ce qu'on cherche à prédire ici)
       interactions > 70 %           TEST, jamais touché par ce script
   La période de validation est entièrement AVANT celle du test, comme un réglage fait
   aujourd'hui sur le passé pour être appliqué demain.

2. SANS HISTORIQUE — partage des étudiants en trois groupes tirés au hasard :
       VALIDATION 20 %   réglage       (pool = les 80 % restants)
       TEST       20 %   (pool = les 80 % restants)
       RESTE      60 %   toujours dans le pool
   Les deux situations ont donc le même pool de 80 %, comme dans l'évaluation officielle.

Les scores sont recalculés ici au lieu d'appeler knn_scores et hybrid_scores pour chaque
valeur de la grille : les similarités ne dépendent ni de K ni d'ALPHA, donc on les calcule
une fois par étudiant. verifier_fidelite() contrôle que cela donne exactement les mêmes
scores que les modèles eux-mêmes.

Lancer avec :  python regler_hyperparametres.py        (environ 10 minutes)
Résultat     :  reglages_valides.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from hybride import encode_profile, fit_profiles, hybrid_scores
from knn_users import fit_knn, knn_scores
from reco_utils import build_matrix, discovery_from_scores

__all__ = ["regler", "K_GRID", "ALPHA_GRID"]

K_GRID = [30, 50, 100, 200, 400, 800, 1600]
ALPHA_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TOUT = "tout"               # période unique quand les ressources n'ont pas de colonne periode


# ---------------------------------------------------------------- scores, recalculés une fois
def knn_sims(u, X, nn, pool_idx, k_max):
    """(positions dans le pool, similarités) des k_max voisins les plus proches de `u`, triés.
    Reproduit knn_scores : voisins pris par cosinus, l'étudiant lui-même retiré."""
    if X[u].nnz == 0 or len(pool_idx) == 0:
        return None, None
    dist, ind = nn.kneighbors(X[u], n_neighbors=min(k_max + 1, len(pool_idx)))
    dist, ind = dist[0], ind[0]
    keep = pool_idx[ind] != u
    return ind[keep], np.clip(1.0 - dist[keep], 0.0, 1.0)


def scores_from_weights(XT, ind, sims):
    """Somme des lignes des voisins pondérée par leur similarité, divisée par la somme des
    similarités. XT : la matrice du pool transposée (ressources x étudiants du pool)."""
    if len(sims) == 0 or sims.sum() <= 1e-12:
        return None
    w = np.zeros(XT.shape[1])
    w[ind] = sims
    return XT.dot(w) / sims.sum()


def hybrid_sims(u, X, pool_idx, P, p_u):
    """(similarité de clics, similarité de profil, a-t-il un historique) pour tout le pool.
    Reproduit le début de hybrid_scores ; ni K ni ALPHA n'interviennent encore."""
    has_history = X[u].nnz > 0
    weight = 0.0 if p_u is None else float(np.sum(p_u))
    has_profile = weight > 0 and P.shape[1] > 0
    if len(pool_idx) == 0 or not (has_history or has_profile):
        return None, None, has_history
    sim_clicks = np.clip(cosine_similarity(X[u], X[pool_idx]).ravel(), 0.0, 1.0) if has_history \
        else np.zeros(len(pool_idx))
    sim_profile = P.dot(p_u) / weight if has_profile else np.zeros(len(pool_idx))
    return sim_clicks, sim_profile, has_history


def hybrid_at(u, pool_idx, sim_clicks, sim_profile, has_history, XT, XT_bin, k, alpha):
    """Scores hybrides pour un K et un ALPHA donnés. Reproduit la fin de hybrid_scores :
    mélange, ex æquo du K-ième gardés, et comptage binaire des voisins sans historique."""
    if sim_clicks is None:
        return None
    has_profile = sim_profile.any()
    a = alpha if (has_history and has_profile) else (1.0 if has_history else 0.0)
    sims = a * sim_clicks + (1.0 - a) * sim_profile
    sims = sims.copy()
    sims[pool_idx == u] = 0.0
    threshold = np.partition(sims, -k)[-k] if len(sims) > k else 0.0
    keep = (sims >= threshold) & (sims > 1e-12)
    if not keep.any():
        return None
    return scores_from_weights(XT_bin if not has_history else XT, np.flatnonzero(keep), sims[keep])


# ---------------------------------------------------------------- contrôle de fidélité
def verifier_fidelite(u, X, nn, pool_idx, P, p_u, XT, XT_bin, k_grid):
    """Les scores recalculés sont-ils exactement ceux des modèles ? (écart maximal attendu : ~1e-15)"""
    worst = 0.0
    ks = sorted({k_grid[0], k_grid[len(k_grid) // 2]})
    for k in ks:
        ind, sims = knn_sims(u, X, nn, pool_idx, k)
        mine = None if ind is None else scores_from_weights(XT, ind[:k], sims[:k])
        theirs = knn_scores(u, X, nn, pool_idx, k=k)
        worst = max(worst, 0.0 if mine is None and theirs is None else np.abs(mine - theirs).max())
    sc, sp, hh = hybrid_sims(u, X, pool_idx, P, p_u)
    for k in ks:
        for alpha in (0.5, 0.7, 1.0):
            mine = hybrid_at(u, pool_idx, sc, sp, hh, XT, XT_bin, k, alpha)
            theirs = hybrid_scores(u, X, pool_idx, P, p_u, k=k, alpha=alpha)
            worst = max(worst, 0.0 if mine is None and theirs is None else np.abs(mine - theirs).max())
    return worst


# ---------------------------------------------------------------- la validation
def regler(interactions, ressources, etudiants=None, caracteristiques=None, *,
           groupes=None, periodes=None, part_validation=0.55, part_apprentissage=0.70,
           part_nouveaux=0.20, n=10, echantillon=1500, k_grid=K_GRID, alpha_grid=ALPHA_GRID,
           graine=0, transformation=np.log1p, bavard=True):
    """Choisit K (KNN, hybride) et ALPHA (hybride) sur la validation. Renvoie le dictionnaire
    écrit dans reglages_valides.json. 
    part_validation = fin de l'apprentissage de validation, part_apprentissage = début du test."""
    rng = np.random.default_rng(graine)
    afficher = print if bavard else (lambda *a, **k: None)
    N, VALID_SHARE, TRAIN_SHARE = n, part_validation, part_apprentissage
    HELD_OUT_SHARE, SAMPLE, K_GRID_, ALPHA_GRID_ = part_nouveaux, echantillon, list(k_grid), list(alpha_grid)
    cat = ressources.copy()
    if "periode" not in cat.columns:
        cat["periode"] = TOUT
    if groupes is not None:
        cat = cat[cat["groupe"].isin(groupes)]
    if periodes is not None:
        cat = cat[cat["periode"].isin(periodes)]
    module_of = cat.set_index("id_ressource")["groupe"]
    clicks = interactions[interactions["id_ressource"].isin(cat["id_ressource"])].copy()
    clicks["groupe"] = clicks["id_ressource"].map(module_of)
    clicks["periode"] = clicks["id_ressource"].map(cat.set_index("id_ressource")["periode"])
    info = etudiants if etudiants is not None else pd.DataFrame(columns=["id_etudiant"])
    k_max = max(K_GRID_)
    rows, checked = [], []

    for pres, c in clicks.groupby("periode"):
        sites = np.array(sorted(cat[cat["periode"] == pres]["id_ressource"]))
        site_index = {int(s): i for i, s in enumerate(sites)}
        site_modules = module_of.loc[sites].to_numpy()
        info_p = info[info["periode"] == pres] if "periode" in info.columns else info
        profiles = info_p.drop_duplicates("id_etudiant").set_index("id_etudiant")

        def profile_of(student, columns):
            return encode_profile(profiles.loc[student].to_dict() if student in profiles.index else {},
                                  columns, caracteristiques)

        def allowed_for(seen_sites):
            return np.isin(site_modules, list({module_of[s] for s in seen_sites}))

        # ---------- 1) AVEC HISTORIQUE : apprendre sur 0-55 %, valider sur 55-70 %
        cut_v = c.groupby("groupe")["date"].transform(lambda d: d.quantile(VALID_SHARE))
        cut_t = c.groupby("groupe")["date"].transform(lambda d: d.quantile(TRAIN_SHARE))
        train, valid = c[c["date"] <= cut_v], c[(c["date"] > cut_v) & (c["date"] <= cut_t)]
        students = sorted(train["id_etudiant"].unique())
        student_index = {s: i for i, s in enumerate(students)}
        X = build_matrix(train, student_index, site_index, transformation)
        pool_idx = np.arange(len(students))
        nn = fit_knn(X, pool_idx)
        P, columns = fit_profiles(profiles, students, caracteristiques)
        XT = X[pool_idx].T.tocsr()
        XT_bin = (X[pool_idx] > 0).astype(float).T.tocsr()

        seen = train.groupby("id_etudiant")["id_ressource"].agg(set)
        future = valid.groupby("id_etudiant")["id_ressource"].agg(set)
        users = [s for s in future.index if s in student_index and len(future[s] - seen[s])]
        users = list(rng.choice(users, size=min(SAMPLE, len(users)), replace=False)) if users else []
        for n_done, s in enumerate(users):
            u = student_index[s]
            expected = {site_index[x] for x in future[s] - seen[s]}
            allowed = allowed_for(seen[s])
            p_u = profile_of(s, columns)
            if n_done < 3:
                checked.append(verifier_fidelite(u, X, nn, pool_idx, P, p_u, XT, XT_bin, K_GRID_))
            ind, sims = knn_sims(u, X, nn, pool_idx, k_max)
            for k in K_GRID_:
                sc = None if ind is None else scores_from_weights(XT, ind[:k], sims[:k])
                rec = [] if sc is None else discovery_from_scores(u, X, sc, N, allowed)
                rows.append(("avec_historique", "knn", k, 0.0, f"{pres}-{s}",
                             len(expected & {int(i) for i in rec}) / N))
            sim_c, sim_p, hh = hybrid_sims(u, X, pool_idx, P, p_u)
            for k in K_GRID_:
                for alpha in ALPHA_GRID_:
                    sc = hybrid_at(u, pool_idx, sim_c, sim_p, hh, XT, XT_bin, k, alpha)
                    rec = [] if sc is None else discovery_from_scores(u, X, sc, N, allowed)
                    rows.append(("avec_historique", "hybrid", k, alpha, f"{pres}-{s}",
                                 len(expected & {int(i) for i in rec}) / N))
        afficher(f"{pres} avec historique : {len(users)} étudiants validés", flush=True)

        # ---------- 2) SANS HISTORIQUE : 3 groupes d'étudiants, le pool fait 80 % dans les deux cas
        all_students = sorted(c["id_etudiant"].unique())
        full_index = {s: i for i, s in enumerate(all_students)}
        X_full = build_matrix(c, full_index, site_index, transformation)
        n_held = int(len(all_students) * HELD_OUT_SHARE)
        shuffled = list(rng.permutation(all_students))
        valid_list = shuffled[:n_held]                          # réglage (une liste : ordre reproductible)
        valid_students = set(valid_list)
        pool_students = [s for s in all_students if s not in valid_students]
        pool_full = np.array([full_index[s] for s in pool_students], dtype=int)
        P_pool, columns_pool = fit_profiles(profiles, pool_students, caracteristiques)
        XT_c = X_full[pool_full].T.tocsr()
        XT_c_bin = (X_full[pool_full] > 0).astype(float).T.tocsr()
        X_new = csr_matrix((1, X_full.shape[1]))                # un seul étudiant, aucun clic
        consulted = c.groupby("id_etudiant")["id_ressource"].agg(set)
        for s in valid_list[:SAMPLE]:
            expected = {site_index[x] for x in consulted[s]}
            allowed = allowed_for(consulted[s])
            p_u = profile_of(s, columns_pool)
            sim_c, sim_p, hh = hybrid_sims(0, X_new, np.arange(len(pool_full)), P_pool, p_u)
            for k in K_GRID_:
                sc = hybrid_at(0, np.arange(len(pool_full)), sim_c, sim_p, hh, XT_c, XT_c_bin, k, 0.7)
                rec = [] if sc is None else discovery_from_scores(0, X_new, sc, N, allowed)
                rows.append(("sans_historique", "hybrid", k, 0.0, f"{pres}-{s}",
                             len(expected & {int(i) for i in rec}) / N))
        afficher(f"{pres} sans historique : {min(len(valid_students), SAMPLE)} étudiants validés", flush=True)

    if checked:
        afficher(f"\ncontrôle de fidélité : écart maximal avec les modèles = {max(checked):.2e}")
        assert max(checked) < 1e-9, "les scores recalculés ne correspondent pas aux modèles"

    r = pd.DataFrame(rows, columns=["situation", "modele", "K", "alpha", "etudiant", "precision"])
    out = {}
    for situation, modele in (("avec_historique", "knn"), ("avec_historique", "hybrid"),
                              ("sans_historique", "hybrid")):
        sub = r[(r.situation == situation) & (r.modele == modele)]
        # une colonne par réglage, une ligne par étudiant : les écarts sont appariés
        wide = sub.pivot(index="etudiant", columns=["K", "alpha"], values="precision")
        means = wide.mean().sort_values(ascending=False)
        top = means.index[0]
        # RÈGLE DU PLUS SIMPLE : parmi les réglages qui ne sont pas distinguables du meilleur
        # (écart apparié inférieur à une erreur-type), on garde le plus petit K. Prendre le
        # maximum d'une surface bruitée reviendrait à régler sur le bruit.
        tied = [col for col in means.index
                if (wide[top] - wide[col]).mean() <
                (wide[top] - wide[col]).std(ddof=1) / len(wide) ** 0.5 or col == top]
        best_k, best_alpha = min(tied, key=lambda col: (col[0], abs(col[1] - 0.7)))
        hybride_avec = modele == "hybrid" and situation == "avec_historique"
        if sub.empty:
            continue
        afficher(f"\n=== {situation} / {modele} — validation sur {len(wide)} étudiants")
        afficher(f"   meilleur brut : K = {top[0]}" + (f", ALPHA = {top[1]:.1f}" if hybride_avec else "")
              + f" ({100 * means[top]:.2f} %) ; {len(tied)} réglages non distinguables de lui")
        for col, value in means.head(6).items():
            d = wide[top] - wide[col]
            se = d.std(ddof=1) / len(wide) ** 0.5
            marque = "  <-- retenu" if col == (best_k, best_alpha) else ""
            afficher(f"   K = {col[0]:>4}" + (f", ALPHA = {col[1]:.1f}" if hybride_avec else " " * 14) +
                  f" : {100 * value:.2f} %   écart au meilleur {100 * d.mean():>5.2f} "
                  f"± {100 * se:.2f}{marque}")
        out[f"{situation}_{modele}_grille"] = [
            {"K": int(k), "ALPHA": float(alpha), "precision_validation": round(float(v), 4)}
            for (k, alpha), v in means.items()]
        out[f"{situation}_{modele}"] = {"K": int(best_k),
                                        "ALPHA": float(best_alpha) if hybride_avec else None,
                                        "precision_validation": round(float(means[(best_k, best_alpha)]), 4),
                                        "meilleur_brut": {"K": int(top[0]),
                                                          "ALPHA": float(top[1]) if hybride_avec else None,
                                                          "precision_validation": round(float(means[top]), 4)}}
    out["protocole"] = (f"réglage sur validation séparée : avec historique, apprentissage sur les clics "
                        f"jusqu'à {int(VALID_SHARE * 100)} % et validation entre {int(VALID_SHARE * 100)} % "
                        f"et {int(TRAIN_SHARE * 100)} % (le test, au-delà, n'est pas utilisé) ; sans "
                        f"historique, un groupe d'étudiants distinct de celui du test")
    out["grilles"] = {"K": K_GRID_, "ALPHA": ALPHA_GRID_}
    out["regle"] = ("parmi les réglages dont l'écart au meilleur est inférieur à une erreur-type "
                    "(écarts appariés), on retient le plus petit K, et l'ALPHA le plus proche de 0,7")
    return out


if __name__ == "__main__":
    # Seul endroit qui connaît OULAD : on charge ses données et on fixe ses réglages.
    import donnees_oulad as oulad

    interactions, ressources, etudiants = oulad.charger(avec_noms=False)
    resultat = regler(interactions, ressources, etudiants, oulad.CARACTERISTIQUES, groupes=oulad.MODULES)
    sortie = Path(__file__).resolve().parent / "reglages_valides.json"
    sortie.write_text(json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRéglages retenus enregistrés dans {sortie.name}")
