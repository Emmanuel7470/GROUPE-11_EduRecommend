"""Modèle 2 : KNN USER-BASED (issu du notebook oulad_knn_reco.ipynb).

« Dis-moi qui te ressemble, je te dirai ce que tu devrais consulter » :
1. similarité cosinus entre l'étudiant et les autres (profil de consultation, pas volume) ;
2. on garde les K plus proches voisins ;
3. score(ressource) = somme(similarité du voisin x son intensité) / somme des similarités.

Cold start : un étudiant sans historique n'a pas de voisins fiables -> les scores valent None
et les listes recommandées sont vides (on n'invente rien).

Fonctions à appeler :
    fit_knn(X, pool_idx)                        -> modèle de recherche de voisins
    knn_scores(u, X, nn, pool_idx, k)           -> vecteur de scores, ou None (cold start)
    knn_discovery(u, X, scores, n_reco)         -> positions recommandées (jamais vues)
    knn_revision(u, X, scores, n_reco, ratio)   -> (positions déjà vues, positions nouvelles)
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors

from reco_utils import (EMPTY, N_RECO, REVISION_SEEN_RATIO,
                        discovery_from_scores, revision_from_scores)

__all__ = ["K", "fit_knn", "knn_scores", "knn_discovery", "knn_revision"]

K = 800   # nombre de voisins. Réglé sur un jeu de validation séparé du test
          # (regler_hyperparametres.py) : 8,42 % contre 8,08 % à K = 30.
          # Un grand voisinage convient ici car la similarité pondère déjà chaque voisin.


def fit_knn(X, pool_idx):
    """Prépare la recherche de voisins parmi les étudiants du « pool » (positions dans X).
    metric='cosine' : similarité cosinus ; algorithm='brute' : compare à tout le monde
    (adapté aux matrices creuses)."""
    nn = NearestNeighbors(metric="cosine", algorithm="brute")
    nn.fit(X[pool_idx])
    return nn


def knn_scores(u, X, nn, pool_idx, k=K):
    """Score KNN de TOUTES les ressources pour l'étudiant `u` (aucun masque appliqué ici).
    Retourne None si l'étudiant n'a aucun voisin utile (cold start)."""
    pool_idx = np.asarray(pool_idx)
    if X[u].nnz == 0 or len(pool_idx) == 0:     # aucun historique : pas de voisins fiables
        return None
    # k+1 voisins demandés car l'étudiant peut être lui-même dans le pool : on le retire
    dist, ind = nn.kneighbors(X[u], n_neighbors=min(k + 1, len(pool_idx)))
    dist, ind = dist[0], ind[0]
    neighbors = pool_idx[ind]

    keep = neighbors != u
    neighbors = neighbors[keep][:k]
    sims = np.clip(1.0 - dist[keep][:k], 0.0, 1.0)   # similarité cosinus = 1 - distance cosinus
    if len(sims) == 0 or sims.sum() <= 1e-12:
        return None

    return X[neighbors].T.dot(sims) / sims.sum()


def knn_discovery(u, X, scores, n_reco=N_RECO, allowed=None):
    """DÉCOUVERTE : les meilleures ressources que l'étudiant `u` n'a jamais consultées.
    `allowed` (optionnel) : masque booléen des ressources autorisées (module, type…)."""
    if scores is None:
        return EMPTY
    return discovery_from_scores(u, X, scores, n_reco, allowed)


def knn_revision(u, X, scores, n_reco=N_RECO, ratio=REVISION_SEEN_RATIO, allowed=None):
    """RÉVISION : retourne (part déjà vue, part nouvelle), chacune classée par score KNN."""
    if scores is None:
        return EMPTY, EMPTY
    return revision_from_scores(u, X, scores, n_reco, ratio, allowed)
