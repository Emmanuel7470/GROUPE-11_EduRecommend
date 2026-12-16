"""MESURE ORIENTÉE APPRENTISSAGE : nos recommandations vont-elles vers ce qui sert à réussir ?

Lancer avec :  python mesure_apprentissage.py        (quelques minutes sur OULAD)
Résultat     :  mesures_apprentissage.json, affiché dans « Analyse du système ».

C'est un COMPLÉMENT au score global, qui ne change pas (evaluer_modeles.py) : les mêmes
modèles, le même découpage dans le temps et le même mode découverte, mais deux questions de plus.

1. UNE AUTRE DÉFINITION DE LA « BONNE » RECOMMANDATION
   Score global : une recommandation est bonne si l'étudiant consulte la ressource ensuite.
   Ici : elle est bonne si la ressource fait partie de celles que les étudiants qui ont RÉUSSI
   ont consultées en priorité AVANT l'évaluation suivante. Concrètement, pour un groupe et une
   période, on coupe au même instant que l'évaluation d'origine (70 % du temps), on prend la
   première évaluation datée qui suit, et on classe les ressources selon la part des étudiants
   ayant réussi qui les ont consultées entre la coupure et cette évaluation. Les `taille_cible`
   premières forment la cible ; on en retire ce que l'étudiant a déjà vu (mode découverte).
   « Réussi » se lit de deux façons, calculées toutes les deux :
     - resultat_final : résultat final Pass ou Distinction (la définition de la cliente) ;
     - note_evaluation : note d'au moins `note_reussite` à cette évaluation précise.
   Une troisième variante, plus exigeante, est ajoutée car les deux listes se ressemblent beaucoup :
     - propre_aux_reussis : les ressources dont la part de consultation chez les étudiants ayant
       réussi (résultat final) dépasse le plus celle chez les autres étudiants.
   L'étudiant évalué n'entre jamais dans le calcul de sa propre cible (on le retire du comptage).
   Sans historique (nouvel inscrit), la fenêtre va du début de la période à la première
   évaluation datée, et la cible est calculée sur les autres étudiants.
   La cible « classique » du score global est recalculée sur les mêmes étudiants, pour comparer.

2. RÉSULTATS FINAUX ET RESSOURCES RECOMMANDÉES SUIVIES
   À la coupure, chaque étudiant reçoit ses 10 recommandations (KNN, le modèle retenu avec
   historique ; la popularité sert de point de comparaison). On compte combien il en a
   consulté ensuite, et on compare les résultats finaux de ceux qui en ont suivi beaucoup et
   de ceux qui en ont suivi peu, globalement puis À ACTIVITÉ ÉGALE (même nombre de nouvelles
   ressources consultées après la coupure).
   C'EST UNE CORRÉLATION, PAS UNE CAUSALITÉ : les étudiants les plus solides cliquent peut-être
   simplement davantage. La comparaison à activité égale en retire une partie, pas tout.

Comme evaluer_modeles.py, ce fichier ne connaît pas OULAD : mesurer_apprentissage() reçoit des
tableaux au format standard. Seul le bloc du bas va chercher les fichiers OULAD. Évaluation
figée : rien de ce que l'application enregistre dans la base n'y entre.

Formats supplémentaires (en plus des trois tableaux de donnees_oulad.py) :
    evaluations : id_evaluation, groupe, periode, date       (date vide = évaluation ignorée)
    resultats   : id_etudiant, groupe, periode, resultat     (+ date_desinscription facultative)
    notes       : id_etudiant, id_evaluation, note           (facultatif : sans lui, seule la
                                                              variante resultat_final est calculée)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

from evaluer_modeles import TOUT, measure
from hybride import encode_profile, fit_profiles, hybrid_scores
from knn_users import fit_knn, knn_scores
from popularite import popularity_scores
from reco_utils import build_matrix, discovery_from_scores

__all__ = ["mesurer_apprentissage", "REUSSITE"]

REUSSITE = ("Pass", "Distinction")         # résultats finaux comptés comme une réussite
MESURES = ("precision", "rappel", "hit", "ndcg")
AVERTISSEMENT = ("Corrélation et non causalité : les étudiants les plus solides cliquent peut-être "
                 "simplement davantage. La comparaison à activité égale en retire une partie, pas tout.")


# ----------------------------------------------------------------------------- cibles
def _comptage(fenetre, reussis, site_index):
    """Pour chaque ressource, nombre d'étudiants `reussis` qui l'ont consultée dans `fenetre`.
    Renvoie (comptes, vues) : vues[s] = positions consultées par l'étudiant s dans la fenêtre."""
    vues = {s: np.array(sorted(site_index[x] for x in g), dtype=int)
            for s, g in fenetre.groupby("id_etudiant")["id_ressource"]}
    comptes = np.zeros(len(site_index))
    for s in reussis:
        if s in vues:
            comptes[vues[s]] += 1
    return comptes, vues


def _cible(comptes, vues, reussis, s, taille):
    """Les `taille` ressources les plus consultées par les étudiants ayant réussi, sans s."""
    c = comptes
    if s in reussis and s in vues:                   # l'étudiant ne compte pas pour sa propre cible
        c = comptes.copy()
        c[vues[s]] -= 1
    ordre = np.lexsort((np.arange(len(c)), -c))      # du plus consulté au moins ; ex æquo : ordre fixe
    return {int(i) for i in ordre[:taille] if c[i] > 0}


def _cible_propre(comptes_r, n_r, comptes_a, n_a, vues, reussis, s, taille):
    """Les `taille` ressources dont la part de consultation chez les étudiants ayant réussi
    dépasse le plus celle chez les autres (écart de parts > 0), sans compter l'étudiant s.
    Les parts se calculent parmi les étudiants ACTIFS dans la fenêtre (au moins une
    consultation) : sinon les étudiants qui ont abandonné, qui ne cliquent plus, feraient
    paraître « propre aux réussis » n'importe quelle ressource un peu consultée."""
    cr, ca = comptes_r, comptes_a
    if s is not None and s in vues:
        if s in reussis:
            n_r -= 1
            cr = cr.copy()
            cr[vues[s]] -= 1
        else:
            n_a -= 1
            ca = ca.copy()
            ca[vues[s]] -= 1
    ecart = cr / max(n_r, 1) - ca / max(n_a, 1)
    ordre = np.lexsort((np.arange(len(ecart)), -ecart))
    return {int(i) for i in ordre[:taille] if ecart[i] > 0}


def _moyenne_ic(v):
    v = np.asarray(v, dtype=float)
    m = float(v.mean()) if len(v) else float("nan")
    e = 1.96 * v.std(ddof=1) / len(v) ** 0.5 if len(v) > 1 else float("nan")
    return {"moyenne": round(m, 4), "IC95": [round(m - e, 4), round(m + e, 4)]}


def _taux(r):
    """Taux de réussite d'une série de résultats finaux, avec un intervalle de Wilson à 95 %."""
    n = len(r)
    if n == 0:
        return {"n": 0, "taux_reussite": None, "IC95": None, "repartition": {}}
    k = int(r.isin(REUSSITE).sum())
    p, z = k / n, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    demi = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"n": n, "taux_reussite": round(p, 4), "IC95": [round(centre - demi, 4), round(centre + demi, 4)],
            "repartition": {k_: round(float(v), 4) for k_, v in r.value_counts(normalize=True).items()}}


# ----------------------------------------------------------------------------- calcul
def mesurer_apprentissage(interactions, ressources, etudiants, caracteristiques, evaluations, resultats,
                          notes=None, *, groupes=None, periodes=None, part_apprentissage=0.7, n=10,
                          taille_cible=20, note_reussite=40, echantillon=None, part_nouveaux=5,
                          tranches_activite=10, graine=0, transformation=np.log1p, bavard=True):
    """Renvoie le dictionnaire écrit dans mesures_apprentissage.json (voir l'en-tête du fichier).

    taille_cible   : nombre de ressources « prioritaires des étudiants ayant réussi » par évaluation
    note_reussite  : note minimale pour la variante note_evaluation (40 = seuil de l'Open University)
    echantillon    : nombre maximal d'étudiants par période et par situation ; None = tous
    tranches_activite : nombre de tranches d'activité pour la comparaison « à activité égale »
    Les autres paramètres ont le même sens que dans evaluer_modeles.evaluer."""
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
    res = resultats.copy()
    if "periode" not in res.columns:
        res["periode"] = TOUT
    res_de = res.set_index(["id_etudiant", "groupe", "periode"])["resultat"].to_dict()
    desinscrit = ({} if "date_desinscription" not in res.columns else
                  res.dropna(subset=["date_desinscription"])
                     .set_index(["id_etudiant", "groupe", "periode"])["date_desinscription"].to_dict())
    evals = evaluations.dropna(subset=["date"]).copy()
    if "periode" not in evals.columns:
        evals["periode"] = TOUT
    variantes = ["resultat_final"] + (["note_evaluation"] if notes is not None else [])
    note_de = ({} if notes is None else
               notes.dropna(subset=["note"]).groupby(["id_evaluation", "id_etudiant"])["note"].max().to_dict())

    def reussis_pour(g, pres, id_eval, candidats):
        """{variante: ensemble des étudiants ayant réussi} parmi `candidats`."""
        out = {"resultat_final": {s for s in candidats if res_de.get((s, g, pres)) in REUSSITE}}
        if notes is not None:
            out["note_evaluation"] = {s for s in candidats
                                      if note_de.get((id_eval, s), -1) >= note_reussite}
        return out

    lignes = []       # (situation, cible, modele, etudiant, periode, precision, rappel, hit, ndcg)
    tailles = []      # (situation, cible, taille de la cible de l'étudiant)
    suivis = []       # une ligne par étudiant : recommandations suivies, activité, résultat final
    evaluations_utilisees = []
    for pres, c in clicks.groupby("periode"):
        sites = np.array(sorted(cat[cat["periode"] == pres]["id_ressource"]))
        site_index = {int(s): i for i, s in enumerate(sites)}
        site_groups = groupe_de.loc[sites].to_numpy()
        info_p = info[info["periode"] == pres] if "periode" in info.columns else info
        profiles = info_p.drop_duplicates("id_etudiant").set_index("id_etudiant")

        def profile_of(student):
            return profiles.loc[student].to_dict() if student in profiles.index else {}

        def groupes_de(seen_sites):
            return {groupe_de[x] for x in seen_sites}

        def noter(situation, cible, model, s, rec, attendu):
            if attendu:
                lignes.append((situation, cible, model, f"{pres}-{s}", pres, *measure(rec, attendu, n)))

        # ---------------- 1) AVEC HISTORIQUE : coupure à part_apprentissage, comme evaluer()
        coupure = c.groupby("groupe")["date"].quantile(part_apprentissage).to_dict()
        cutoff = c["groupe"].map(coupure)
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

        # la cible de chaque groupe : fenêtre (coupure, première évaluation datée qui suit]
        cibles_groupe, autres_g = {}, {}
        for g, t0 in coupure.items():
            suivantes = evals[(evals["groupe"] == g) & (evals["periode"] == pres) & (evals["date"] > t0)]
            if suivantes.empty:
                continue
            ev = suivantes.sort_values(["date", "id_evaluation"]).iloc[0]
            fen = c[(c["groupe"] == g) & (c["date"] > t0) & (c["date"] <= ev["date"])]
            inscrits = {s for (s, g_, p_) in res_de if g_ == g and p_ == pres}
            cibles_groupe[g] = {v: (*_comptage(fen, r, site_index), r)
                                for v, r in reussis_pour(g, pres, ev["id_evaluation"], inscrits).items()}
            # contrôle : la liste des étudiants ayant réussi ressemble-t-elle à celle des autres ?
            # (si oui, la cible resultat_final mesure surtout ce que tout le monde consulte)
            comptes_r, vues, reussis = cibles_groupe[g]["resultat_final"]
            comptes_a = _comptage(fen, inscrits - reussis, site_index)[0]
            actifs = set(vues)
            autres_g[g] = (comptes_r, len(reussis & actifs), comptes_a, len((inscrits - reussis) & actifs),
                           vues, reussis)
            liste_r = _cible(comptes_r, vues, reussis, None, taille_cible)
            liste_autres = _cible(comptes_a, vues, set(), None, taille_cible)
            liste_propre = _cible_propre(*autres_g[g], None, taille_cible)
            evaluations_utilisees.append({"situation": "avec_historique", "groupe": str(g), "periode": str(pres),
                                          "coupure": float(t0), "id_evaluation": str(ev["id_evaluation"]),
                                          "date_evaluation": float(ev["date"]),
                                          "en_commun_avec_les_autres": len(liste_r & liste_autres),
                                          "propre_en_commun_avec_resultat_final": len(liste_propre & liste_r)})

        # étudiants évaluables : un historique, un résultat final connu, encore inscrits à la coupure
        def evaluable(s):
            gs = groupes_de(seen[s])
            return any((s, g, pres) in res_de and desinscrit.get((s, g, pres), np.inf) > coupure[g] for g in gs)
        users = [s for s in students if evaluable(s)]
        if echantillon is not None and len(users) > echantillon:
            users = list(rng.choice(users, size=echantillon, replace=False))
        for s in users:
            u = student_index[s]
            gs = groupes_de(seen[s])
            allowed = np.isin(site_groups, list(gs))
            p_u = encode_profile(profile_of(s), columns, caracteristiques)
            scores = {"pop": pop, "knn": knn_scores(u, X, nn, pool_idx),
                      "hybrid": hybrid_scores(u, X, pool_idx, P, p_u)}
            recs = {m: ([] if sc is None else list(discovery_from_scores(u, X, sc, n, allowed)))
                    for m, sc in scores.items()}
            deja = {site_index[x] for x in seen[s]}
            nouvelles = {site_index[x] for x in future.get(s, set())} - deja
            attendus = {"classique": nouvelles}
            for v in variantes:
                cible = set()
                for g in gs & set(cibles_groupe):
                    comptes, vues, reussis = cibles_groupe[g][v]
                    cible |= _cible(comptes, vues, reussis, s, taille_cible)
                attendus[v] = cible - deja
            attendus["propre_aux_reussis"] = set().union(
                *[_cible_propre(*autres_g[g], s, taille_cible) for g in gs & set(autres_g)]) - deja
            for cible, attendu in attendus.items():
                tailles.append(("avec_historique", cible, len(attendu)))
                for m, rec in recs.items():
                    noter("avec_historique", cible, m, s, rec, attendu)
            # partie 2 : combien de ses recommandations l'étudiant a-t-il consultées ensuite ?
            g0 = sorted(g for g in gs if (s, g, pres) in res_de)[0]
            suivis.append({"etudiant": f"{pres}-{s}", "periode": pres, "groupe": g0,
                           "resultat": res_de[(s, g0, pres)], "activite": len(nouvelles & set(np.flatnonzero(allowed))),
                           **{f"suivies_{m}": len(set(map(int, rec)) & nouvelles) for m, rec in recs.items()},
                           **{f"recues_{m}": len(rec) for m, rec in recs.items()}})

        # ---------------- 2) SANS HISTORIQUE : nouvel inscrit, cible avant la première évaluation
        all_students = sorted(c["id_etudiant"].unique())
        full_index = {s: i for i, s in enumerate(all_students)}
        X_full = build_matrix(c, full_index, site_index, transformation)
        held_out = list(rng.choice(all_students, size=len(all_students) // part_nouveaux, replace=False))
        held_set = set(held_out)
        pool_students = [s for s in all_students if s not in held_set]
        pool_full = np.array([full_index[s] for s in pool_students], dtype=int)
        P_pool, columns_pool = fit_profiles(profiles, pool_students, caracteristiques)
        pop_pool = popularity_scores(c[~c["id_etudiant"].isin(held_set)], site_index)
        X_new = vstack([X_full, csr_matrix((1, X_full.shape[1]))], format="csr")
        new_row = X_full.shape[0]
        consulted = c.groupby("id_etudiant")["id_ressource"].agg(set)
        cibles_froid = {}
        for g in c["groupe"].unique():
            ev_g = evals[(evals["groupe"] == g) & (evals["periode"] == pres)]
            if ev_g.empty:
                continue
            ev = ev_g.sort_values(["date", "id_evaluation"]).iloc[0]
            fen = c[(c["groupe"] == g) & (c["date"] <= ev["date"]) & ~c["id_etudiant"].isin(held_set)]
            pool_g = {s for (s, g_, p_) in res_de if g_ == g and p_ == pres and s not in held_set}
            reussis_g = reussis_pour(g, pres, ev["id_evaluation"], pool_g)
            cibles_froid[g] = {v: _cible(*_comptage(fen, r, site_index), r, None, taille_cible)
                               for v, r in reussis_g.items()}
            r = reussis_g["resultat_final"]
            comptes_r, vues = _comptage(fen, r, site_index)
            comptes_a = _comptage(fen, pool_g - r, site_index)[0]
            actifs = set(vues)
            cibles_froid[g]["propre_aux_reussis"] = _cible_propre(
                comptes_r, len(r & actifs), comptes_a, len((pool_g - r) & actifs), vues, r, None, taille_cible)
            evaluations_utilisees.append({"situation": "sans_historique", "groupe": str(g), "periode": str(pres),
                                          "id_evaluation": str(ev["id_evaluation"]),
                                          "date_evaluation": float(ev["date"])})
        froids = [s for s in held_out if any((s, g, pres) in res_de for g in groupes_de(consulted[s]))]
        if echantillon is not None:
            froids = froids[:echantillon]
        for s in froids:
            gs = groupes_de(consulted[s])
            allowed = np.isin(site_groups, list(gs))
            p_u = encode_profile(profile_of(s), columns_pool, caracteristiques)
            scores = {"pop": pop_pool, "hybrid": hybrid_scores(new_row, X_new, pool_full, P_pool, p_u)}
            recs = {m: ([] if sc is None else list(discovery_from_scores(new_row, X_new, sc, n, allowed)))
                    for m, sc in scores.items()}
            attendus = {"classique": {site_index[x] for x in consulted[s]}}
            for v in variantes + ["propre_aux_reussis"]:
                attendus[v] = set().union(*[cibles_froid[g][v] for g in gs & set(cibles_froid)])
            for cible, attendu in attendus.items():
                tailles.append(("sans_historique", cible, len(attendu)))
                for m, rec in recs.items():
                    noter("sans_historique", cible, m, s, rec, attendu)
        afficher(f"période {pres} : {len(users)} étudiants avec historique, {len(froids)} sans")

    # ----------------------------------------------------------------------------- partie 1
    lignes = pd.DataFrame(lignes, columns=["situation", "cible", "modele", "etudiant", "periode", *MESURES])
    tailles = pd.DataFrame(tailles, columns=["situation", "cible", "taille"])
    out = {"protocole": (f"top {n}, mode découverte ; coupure à {int(part_apprentissage * 100)} % du temps "
                         f"(comme le score global) ; cible = les {taille_cible} ressources les plus consultées "
                         "par les étudiants ayant réussi entre la coupure et l'évaluation suivante, moins "
                         "celles déjà vues ; sans historique : du début à la première évaluation"),
           "parametres": {"groupes": sorted(map(str, cat["groupe"].unique())),
                          "part_apprentissage": part_apprentissage, "n": n, "taille_cible": taille_cible,
                          "note_reussite": note_reussite, "reussite": list(REUSSITE),
                          "echantillon": echantillon, "part_nouveaux": part_nouveaux, "graine": graine},
           "cibles": {"classique": "ressources consultées ensuite par l'étudiant (cible du score global)",
                      "resultat_final": f"prioritaires des étudiants au résultat final {' ou '.join(REUSSITE)}",
                      "note_evaluation": f"prioritaires des étudiants ayant au moins {note_reussite} "
                                         "à l'évaluation suivante",
                      "propre_aux_reussis": "consultées nettement plus par les étudiants au résultat final "
                                            f"{' ou '.join(REUSSITE)} que par les autres (plus grand écart de "
                                            "part de consultation)"},
           "evaluations_utilisees": evaluations_utilisees}
    for situation, sub in lignes.groupby("situation", sort=False):
        bloc = {}
        ordre_cibles = ["classique", "resultat_final", "note_evaluation", "propre_aux_reussis"]
        for cible, sc in sorted(sub.groupby("cible"), key=lambda x: ordre_cibles.index(x[0])):
            t = tailles[(tailles.situation == situation) & (tailles.cible == cible)]["taille"]
            d = {"nb_etudiants": int(sc["etudiant"].nunique()),
                 "taille_moyenne_cible": round(float(t[t > 0].mean()), 1),
                 "modeles": {m: {k: _moyenne_ic(sm[k]) for k in MESURES}
                             for m, sm in sc.groupby("modele", sort=False)},
                 "comparaisons": []}
            for mesure in ("precision", "ndcg"):
                wide = sc.pivot(index="etudiant", columns="modele", values=mesure)
                modeles = list(wide.columns)
                for i, a in enumerate(modeles):
                    for b in modeles[i + 1:]:
                        e = _moyenne_ic(wide[a] - wide[b])
                        lo, hi = e["IC95"]
                        d["comparaisons"].append({"mesure": mesure, "modeles": [a, b], "ecart": e["moyenne"],
                                                  "IC95": e["IC95"],
                                                  "gagnant": a if lo > 0 else (b if hi < 0 else None)})
            bloc[cible] = d
        out[situation] = bloc

    # ----------------------------------------------------------------------------- partie 2
    suivis = pd.DataFrame(suivis)
    out["resultats_finaux"] = {"avertissement": AVERTISSEMENT}
    if len(suivis):
        # tranches d'activité : quantiles du nombre de nouvelles ressources consultées après la
        # coupure, découpés sur les VALEURS (deux étudiants de même activité sont dans la même tranche)
        suivis["tranche"] = pd.qcut(suivis["activite"], tranches_activite, labels=False, duplicates="drop") + 1
        bornes = suivis.groupby("tranche")["activite"].agg(["min", "max"])
        for m in ("knn", "pop"):
            col = f"suivies_{m}"
            ok = suivis[suivis[f"recues_{m}"] > 0]
            groupes_suivi = {"aucune (0)": ok[ok[col] == 0], "peu (1-2)": ok[ok[col].between(1, 2)],
                             "beaucoup (3 ou plus)": ok[ok[col] >= 3]}
            global_ = {k: _taux(v["resultat"]) for k, v in groupes_suivi.items()}
            # à activité égale : « beaucoup » contre « peu ou aucune », tranche par tranche, puis moyenne
            # pondérée (poids de Mantel-Haenszel n1·n0/(n1+n0)) avec sa marge d'erreur à 95 %
            par_tranche, num, den, var = [], 0.0, 0.0, 0.0
            for tr, st in ok.groupby("tranche"):
                hi_, lo_ = st[st[col] >= 3]["resultat"], st[st[col] <= 2]["resultat"]
                n1, n0 = len(hi_), len(lo_)
                ligne = {"tranche": int(tr), "activite": [int(bornes.loc[tr, "min"]), int(bornes.loc[tr, "max"])],
                         "beaucoup": _taux(hi_), "peu_ou_aucune": _taux(lo_)}
                if n1 and n0:
                    p1, p0 = hi_.isin(REUSSITE).mean(), lo_.isin(REUSSITE).mean()
                    w = n1 * n0 / (n1 + n0)
                    num += w * (p1 - p0)
                    den += w
                    var += w * w * (p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
                    ligne["ecart"] = round(float(p1 - p0), 4)
                par_tranche.append(ligne)
            ecart = num / den if den else float("nan")
            marge = 1.96 * np.sqrt(var) / den if den else float("nan")
            brut = global_["beaucoup (3 ou plus)"]["taux_reussite"] - _taux(
                ok[ok[col] <= 2]["resultat"])["taux_reussite"] if len(ok) else None
            out["resultats_finaux"][m] = {
                "nb_etudiants": int(len(ok)),
                "suivies_moyenne": round(float(ok[col].mean()), 3),
                "par_groupe": global_,
                "ecart_brut": None if brut is None else round(float(brut), 4),
                "a_activite_egale": {"tranches": par_tranche, "ecart": round(float(ecart), 4),
                                     "IC95": [round(float(ecart - marge), 4), round(float(ecart + marge), 4)]}}
        out["resultats_finaux"]["note"] = ("ecart = taux de réussite (Pass ou Distinction) des étudiants ayant "
                                           "consulté au moins 3 de leurs 10 recommandations, moins celui des "
                                           "autres ; à activité égale = même comparaison dans chaque tranche "
                                           "d'activité, puis moyenne pondérée")

    for situation in ("avec_historique", "sans_historique"):
        for cible, d in out.get(situation, {}).items():
            afficher(f"{situation} · {cible} : " + ", ".join(
                f"{m} P = {v['precision']['moyenne']:.3f}" for m, v in d["modeles"].items()))
    for m in ("knn", "pop"):
        r = out["resultats_finaux"].get(m)
        if r:
            a = r["a_activite_egale"]
            afficher(f"résultats finaux ({m}) : écart brut {r['ecart_brut']:+.3f}, à activité égale "
                     f"{a['ecart']:+.3f} [{a['IC95'][0]:+.3f} ; {a['IC95'][1]:+.3f}]")
    return out


if __name__ == "__main__":
    # Seul endroit qui connaît OULAD.
    import donnees_oulad as oulad

    dossier = oulad.DOSSIER
    interactions, ressources, etudiants = oulad.charger(avec_noms=False)
    evaluations = (pd.read_csv(dossier / "assessments.csv")
                   .rename(columns={"id_assessment": "id_evaluation", "code_module": "groupe",
                                    "code_presentation": "periode"})
                   [["id_evaluation", "groupe", "periode", "date"]])
    notes = (pd.read_csv(dossier / "studentAssessment.csv", na_values=["?"])
             .rename(columns={"id_assessment": "id_evaluation", "id_student": "id_etudiant", "score": "note"})
             [["id_etudiant", "id_evaluation", "note"]])
    # résultat final PAR MODULE (charger_etudiants n'en garde qu'un par étudiant et par période)
    info = pd.read_excel(oulad.FICHIER_ETUDIANTS)
    resultats = (info[info["code_module"].isin(oulad.MODULES)]
                 .rename(columns={"id_student": "id_etudiant", "code_module": "groupe",
                                  "code_presentation": "periode", "final_result": "resultat",
                                  "date_unregistration": "date_desinscription"})
                 [["id_etudiant", "groupe", "periode", "resultat", "date_desinscription"]]
                 .drop_duplicates(["id_etudiant", "groupe", "periode"]))
    resultat = mesurer_apprentissage(interactions, ressources, etudiants, oulad.CARACTERISTIQUES,
                                     evaluations, resultats, notes, groupes=oulad.MODULES)
    sortie = Path(__file__).resolve().parent / "mesures_apprentissage.json"
    sortie.write_text(json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRésultats enregistrés dans {sortie.name}")
