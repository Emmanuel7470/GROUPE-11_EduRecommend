"""Quelles ressources recevront un PDF réel ? Celles que les NOUVEAUX INSCRITS reçoivent le plus souvent.

Lancer avec :  python reperer_ressources_frequentes.py        (quelques minutes sur OULAD)
Résultat     :  ressources_reelles_candidates.csv.

Pour qui ? Pour la démonstration finale, les comptes OULAD sont retirés de l'interface : les seuls
utilisateurs sont des personnes HORS OULAD, qui s'inscrivent et partent de zéro. Les PDF réels
doivent donc se trouver là où ELLES regardent. (L'ancienne version comptait les recommandations
des étudiants OULAD avec tout leur historique : ces étudiants avaient déjà vu les ressources les
plus consultées, qui n'apparaissaient jamais dans leurs listes, alors que c'est précisément ce
qu'un nouvel inscrit reçoit en premier. Simulation : 0,4 % des recommandations d'un nouvel
inscrit tombaient sur un PDF réel, contre 28,5 % avec la méthode ci-dessous.)

Principe : on simule des nouveaux inscrits, exactement comme l'application les traite.
  1. Profils : TOUTES les combinaisons du formulaire d'inscription (tranche d'âge, région,
     indice de précarité, niveau d'études), chacune inscrite à chaque groupe (module). Aucun
     étudiant OULAD n'est simulé : l'historique OULAD sert seulement de base aux modèles
     (popularité, voisins), comme dans l'application.
  2. Parcours : le nouvel inscrit reçoit les listes des trois modèles (mode découverte, top 10,
     ressources de son module, toutes périodes confondues), ouvre la première recommandation
     (KNN dès qu'il a un historique, sinon hybride, sinon popularité), et recommence
     `etapes` fois. Sans historique, le KNN ne recommande rien, comme dans l'application.
  3. On compte combien de fois chaque ressource apparaît dans toutes ces listes, et on classe
     les ressources GROUPE PAR GROUPE (un nouvel inscrit voit toutes les périodes de son module).
     Seuls les types qui peuvent porter un PDF sont gardés. À égalité, et pour les ressources
     qui n'apparaissent jamais, c'est la popularité qui départage.

Le fichier classe les candidates par PRIORITÉ :
    priorité 1 : les 15 premières par groupe (le choix recommandé)
    priorité 2 : jusqu'à 20 par groupe
    priorité 3 : jusqu'à 30 par groupe (utile au mode « réelles seulement »)
La colonne apparitions_top10 dit combien de fois la ressource a été recommandée aux nouveaux
inscrits simulés .
C'est l'équipe qui choisit ensuite les PDF à rattacher, dans l'espace administrateur.

Comme evaluer_modeles.py, la fonction reperer() ne connaît que le format standard ; seul le
bloc du bas charge OULAD.
"""
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

from hybride import encode_profile, fit_profiles, hybrid_scores
from knn_items import fit_knn_items, similar_items
from knn_users import fit_knn, knn_scores
from popularite import popularity_scores
from reco_utils import build_matrix, discovery_from_scores, update_student_row

__all__ = ["reperer", "profils_du_formulaire", "NIVEAUX_PRIORITE"]

NIVEAUX_PRIORITE = {1: 15, 2: 20, 3: 30}       # priorité -> nombre de ressources par groupe
TYPES_PDF = ("resource", "url", "oucontent")     # types auxquels un PDF se rattache bien


def profils_du_formulaire(modalites):
    """Toutes les combinaisons d'un formulaire : {caractéristique: [modalités]} -> liste de dicts."""
    cles = list(modalites)
    return [dict(zip(cles, valeurs)) for valeurs in product(*(modalites[c] for c in cles))]


def reperer(interactions, ressources, etudiants=None, caracteristiques=None, *, profils=None, n=10,
            etapes=3, types=TYPES_PDF, niveaux=NIVEAUX_PRIORITE, similaires=0, transformation=np.log1p,
            bavard=True):
    """Tableau des ressources candidates, une ligne par ressource, avec sa priorité.

    interactions, ressources, etudiants : format standard ; ils servent de BASE aux modèles
    profils : profils des nouveaux inscrits simulés ({caractéristique: valeur}) ; None = un seul
              profil vide (le modèle hybride se comporte alors comme la popularité)
    etapes  : nombre de consultations simulées après l'inscription (0 = sans historique seulement)
    similaires : nombre de ressources similaires (KNN items) affichées sous chaque recommandation ;
              elles sont comptées aussi, puisque l'étudiant les voit (0 = on ne les compte pas)"""
    afficher = print if bavard else (lambda *a, **k: None)
    res = ressources.set_index("id_ressource")
    periode = res["periode"] if "periode" in res.columns else pd.Series("tout", index=res.index)
    items = np.array(sorted(res.index))
    item_index = {int(r): i for i, r in enumerate(items)}
    groupe = res.loc[items, "groupe"].to_numpy()
    type_ = res.loc[items, "type"].to_numpy()

    # la base des modèles : l'historique, comme dans l'application, plus une ligne vide
    # pour le nouvel inscrit (sa ligne se remplit au fil de ses consultations)
    students = sorted(interactions["id_etudiant"].unique())
    X = build_matrix(interactions, {s: i for i, s in enumerate(students)}, item_index, transformation)
    pool = np.arange(len(students))
    nn = fit_knn(X, pool)
    pop = popularity_scores(interactions, item_index)
    info = etudiants if etudiants is not None else pd.DataFrame(columns=["id_etudiant"])
    if "periode" in info.columns:      # comme l'application : le profil de la période la plus récente
        info = info.sort_values("periode")
    P, colonnes = fit_profiles(info.drop_duplicates("id_etudiant", keep="last").set_index("id_etudiant"),
                               students, caracteristiques)
    X_new = vstack([X, csr_matrix((1, X.shape[1]))], format="csr")
    u = X.shape[0]

    if similaires:
        nn_items, Xt = fit_knn_items(X)
    voisines = {}        # ressources similaires d'une ressource : calculées une fois

    profils = profils if profils else [{}]
    knn_cache = {}       # le KNN ne dépend que des consultations, pas du profil
    compte = Counter()
    for g in sorted(res["groupe"].unique()):
        allowed = groupe == g
        for k, profil in enumerate(profils):
            p_u = encode_profile(profil, colonnes, caracteristiques)
            vus = {}
            for etape in range(etapes + 1):
                Xs = X_new if not vus else update_student_row(X_new, u, vus, transformation)
                cle = (g, tuple(sorted(vus)))
                if cle not in knn_cache:
                    sc = knn_scores(u, Xs, nn, pool)
                    knn_cache[cle] = [] if sc is None else list(discovery_from_scores(u, Xs, sc, n, allowed))
                listes = {"knn": knn_cache[cle],
                          "hybrid": [] if (sh := hybrid_scores(u, Xs, pool, P, p_u)) is None
                          else list(discovery_from_scores(u, Xs, sh, n, allowed)),
                          "pop": list(discovery_from_scores(u, Xs, pop, n, allowed))}
                for liste in listes.values():
                    compte.update(int(items[i]) for i in liste)
                    if similaires:
                        for i in liste:
                            if i not in voisines:
                                voisines[i] = [int(items[j]) for j in similar_items(i, Xt, nn_items, similaires)]
                            compte.update(voisines[i])
                suivante = listes["knn"] or listes["hybrid"] or listes["pop"]
                if not suivante:
                    break
                vus[int(suivante[0])] = 1.0          # il ouvre la première recommandation
            if bavard and k % 500 == 0:
                afficher(f"groupe {g} : {k} / {len(profils)} profils", flush=True)

    # classement groupe par groupe : apparitions, puis popularité ; priorité = plus petit niveau
    lignes = []
    for g in sorted(res["groupe"].unique()):
        cand = [i for i in range(len(items)) if groupe[i] == g and type_[i] in types]
        cand.sort(key=lambda i: (-compte[int(items[i])], -pop[i], int(items[i])))
        for rang, i in enumerate(cand[:max(niveaux.values())], start=1):
            r = int(items[i])
            lignes.append(dict(priorite=min(nv for nv, q in niveaux.items() if rang <= q), groupe=g,
                               periode=periode.loc[r], id_ressource=r, type=type_[i],
                               nom=res.loc[r, "nom"] if "nom" in res.columns else None,
                               apparitions_top10=compte[r], rang_dans_le_groupe=rang))
    afficher(f"{len(profils)} profils x {res['groupe'].nunique()} groupes simulés, "
             f"{etapes} consultation(s) chacun")
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    import donnees_oulad as oulad

    interactions, ressources, etudiants = oulad.charger(agreger=True)
    # les nouveaux inscrits : toutes les réponses possibles du formulaire d'inscription
    formulaire = {"age_band": oulad.TRANCHES_AGE, "region": oulad.REGIONS,
                  "imd_band": oulad.TRANCHES_IMD, "highest_education": oulad.NIVEAUX}
    candidates = reperer(interactions, ressources, etudiants, oulad.CARACTERISTIQUES,
                         profils=profils_du_formulaire(formulaire))
    sortie = Path(__file__).resolve().parent / "ressources_reelles_candidates.csv"
    candidates.rename(columns={"id_ressource": "id_site", "groupe": "module",
                               "periode": "presentation", "nom": "nom_fictif"}).to_csv(sortie, index=False)
    print(f"\n{len(candidates)} ressources candidates enregistrées dans {sortie.name} :")
    print(candidates.groupby(["priorite", "groupe"]).size().unstack(fill_value=0))
    print("recommandées au moins une fois :",
          candidates[candidates.apparitions_top10 > 0].groupby("groupe").size().to_dict())
