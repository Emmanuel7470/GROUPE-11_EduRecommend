"""Modèle 3 : HYBRIDE = KNN user-based + caractéristiques personnelles de l'étudiant.

Idée : deux étudiants se ressemblent s'ils consultent les mêmes ressources (comme dans
knn_users.py) ET s'ils ont le même profil. Les caractéristiques du profil sont un PARAMÈTRE
(`features`) : ce fichier ne sait pas lesquelles existent. Avec OULAD on lui passe
donnees_oulad.CARACTERISTIQUES (tranche d'âge, région, indice de précarité, niveau d'études) ;
sur d'autres données, d'autres colonnes ; et sans aucune caractéristique, le modèle se réduit
au KNN user (similarité de clics seule).

    similarité hybride = ALPHA x similarité de clics + (1 - ALPHA) x similarité de profil

- similarité de clics  : cosinus entre les lignes de la matrice X          (entre 0 et 1) ;
- similarité de profil : part des caractéristiques identiques, pondérée    (entre 0 et 1).

Ensuite, exactement comme le KNN user : on garde les K étudiants les plus proches et
score(ressource) = somme(similarité du voisin x son intensité) / somme des similarités.

Cas particuliers (ALPHA est adapté automatiquement) :
- étudiant SANS historique (cold start) : voisins choisis sur le profil seul. L'hybride peut
  donc recommander là où le KNN user ne dit rien (résultat proche de la popularité) ;
- étudiant SANS profil renseigné        : voisins choisis sur les clics seuls (= KNN user) ;
- ni historique ni profil               : scores = None, listes vides (on n'invente rien).

Fonctions à appeler (`features` = {colonne: poids}, ex. {"region": 1.0} ; None = aucune) :
    fit_profiles(info, students, features)          -> (P, columns) : profils encodés du pool
    encode_profile(profile, columns, features)      -> vecteur du profil d'UN étudiant
    hybrid_scores(u, X, pool_idx, P, p_u, k, alpha) -> vecteur de scores, ou None
    hybrid_discovery(u, X, scores, n_reco)          -> positions recommandées (jamais vues)
    hybrid_revision(u, X, scores, n_reco, ratio)    -> (positions déjà vues, positions nouvelles)
"""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from reco_utils import (EMPTY, N_RECO, REVISION_SEEN_RATIO,
                        discovery_from_scores, revision_from_scores)

__all__ = ["K", "K_COLD", "ALPHA", "fit_profiles", "encode_profile",
           "hybrid_scores", "hybrid_discovery", "hybrid_revision"]

# Les trois valeurs ci-dessous ont été réglées ensemble sur un jeu de VALIDATION séparé du
# test (regler_hyperparametres.py), pour qu'aucune ne soit choisie sur les données qui servent
# ensuite à publier le résultat.
K = 50         # voisins quand l'étudiant a un historique
K_COLD = 400   # voisins quand il n'en a pas : les profils se ressemblent beaucoup entre eux,
               # il en faut bien plus pour que le comptage des voisins soit stable
               # (80,0 % en validation contre 79,4 % à K = 50).
ALPHA = 0.6    # poids des clics ; (1 - ALPHA) = poids du profil.



def _is_missing(value):
    """Vrai si la caractéristique n'est pas renseignée (None, NaN ou texte vide)."""
    return value is None or value != value or str(value).strip() == ""


def fit_profiles(info, students, features=None):
    """Encode le profil des étudiants du pool en « one-hot » (une colonne par modalité).

    `info`     : tableau indexé par id_etudiant, une ligne par étudiant, colonnes = caractéristiques
                 (peut être vide, ou None)
    `students` : identifiants des étudiants du pool, DANS L'ORDRE de `pool_idx`
    `features` : {caractéristique: poids} ; None ou {} = aucune caractéristique (P sans colonne)
    Retourne (P, columns) :
      P       : matrice creuse (étudiants du pool x modalités), 1 si l'étudiant a la modalité
      columns : dictionnaire (caractéristique, valeur) -> numéro de colonne dans P
    """
    features = features or {}
    columns, rows, cols = {}, [], []
    if info is None or len(info) == 0 or not features:
        return csr_matrix((len(students), 0)), columns
    info = info.reindex(students)      # même ordre que le pool ; étudiant inconnu = ligne vide
    for feature in features:
        if feature not in info.columns:
            continue                   # caractéristique absente du fichier : on l'ignore
        for row, value in enumerate(info[feature].tolist()):
            if _is_missing(value):
                continue               # valeur manquante : aucune colonne allumée
            col = columns.setdefault((feature, str(value)), len(columns))
            rows.append(row)
            cols.append(col)
    P = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(students), len(columns)))
    return P, columns


def encode_profile(profile, columns, features=None):
    """Vecteur du profil d'UN étudiant : le poids de la caractéristique dans la colonne de sa
    modalité, 0 ailleurs. `profile` = dictionnaire, ex. {"age_band": "0-35", "region": "Wales"}.
    Une caractéristique non renseignée (ou une valeur inconnue du pool) est simplement ignorée.
    `features` doit être celui passé à fit_profiles."""
    p = np.zeros(len(columns))
    for feature, weight in (features or {}).items():
        if profile is None:
            break
        value = profile.get(feature)
        if _is_missing(value):
            continue
        col = columns.get((feature, str(value)))
        if col is not None:
            p[col] = weight
    return p


def hybrid_scores(u, X, pool_idx, P, p_u, k=None, alpha=ALPHA, k_cold=K_COLD):
    """Score hybride de TOUTES les ressources pour l'étudiant `u` (aucun masque appliqué ici).

    `pool_idx` : positions dans X des étudiants parmi lesquels on cherche les voisins
    `P`        : profils encodés du pool (lignes dans le même ordre que `pool_idx`)
    `p_u`      : profil encodé de l'étudiant `u` (voir encode_profile)
    `k`        : nombre de voisins ; par défaut K avec historique, K_COLD sans
    Retourne None s'il n'y a ni historique ni profil (rien sur quoi s'appuyer)."""
    pool_idx = np.asarray(pool_idx)
    has_history = X[u].nnz > 0
    if k is None:
        k = K if has_history else k_cold     # les deux situations ne demandent pas le même voisinage
    profile_weight = 0.0 if p_u is None else float(np.sum(p_u))
    has_profile = profile_weight > 0 and P.shape[1] > 0
    if len(pool_idx) == 0 or not (has_history or has_profile):
        return None

    # 1) similarité de clics : cosinus entre l'étudiant et chaque étudiant du pool
    sim_clicks = np.zeros(len(pool_idx))
    if has_history:
        sim_clicks = np.clip(cosine_similarity(X[u], X[pool_idx]).ravel(), 0.0, 1.0)

    # 2) similarité de profil : part (pondérée) des caractéristiques renseignées qui sont identiques
    sim_profile = np.zeros(len(pool_idx))
    if has_profile:
        sim_profile = P.dot(p_u) / profile_weight

    # 3) mélange ; s'il manque l'une des deux informations, l'autre compte pour 100 %
    if has_history and has_profile:
        a = alpha
    elif has_history:
        a = 1.0
    else:
        a = 0.0
    sims = a * sim_clicks + (1.0 - a) * sim_profile
    sims[pool_idx == u] = 0.0          # l'étudiant n'est pas son propre voisin

    # 4) les K plus proches voisins. Les ex æquo du K-ième sont gardés : sans historique,
    #    beaucoup d'étudiants ont exactement le même profil et un tri arbitraire serait injuste.
    threshold = np.partition(sims, -k)[-k] if len(sims) > k else 0.0
    keep = (sims >= threshold) & (sims > 1e-12)
    if not keep.any():
        return None

    # 5) même formule que le KNN user : moyenne des intensités des voisins, pondérée par la similarité
    neighbors = X[pool_idx[keep]]
    if not has_history:
        # Cold start : on compte les voisins qui ont consulté la ressource (1 ou 0) plutôt que leur
        # intensité de clics, comme le fait le modèle de popularité (mesuré : classement plus fiable).
        neighbors = (neighbors > 0).astype(float)
    return neighbors.T.dot(sims[keep]) / sims[keep].sum()


def hybrid_discovery(u, X, scores, n_reco=N_RECO, allowed=None):
    """DÉCOUVERTE : les meilleures ressources que l'étudiant `u` n'a jamais consultées.
    `allowed` (optionnel) : masque booléen des ressources autorisées (module, type…)."""
    if scores is None:
        return EMPTY
    return discovery_from_scores(u, X, scores, n_reco, allowed)


def hybrid_revision(u, X, scores, n_reco=N_RECO, ratio=REVISION_SEEN_RATIO, allowed=None):
    """RÉVISION : retourne (part déjà vue, part nouvelle), chacune classée par score hybride."""
    if scores is None:
        return EMPTY, EMPTY
    return revision_from_scores(u, X, scores, n_reco, ratio, allowed)
