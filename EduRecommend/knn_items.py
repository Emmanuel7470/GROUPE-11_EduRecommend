"""Modèle 4 : KNN ITEM-BASED = « ressources similaires ».

« Les étudiants qui ont consulté cette ressource ont aussi consulté… » :
1. on retourne la matrice X : une ligne par RESSOURCE, une colonne par étudiant ;
2. similarité cosinus entre la ressource et toutes les autres (mêmes étudiants, mêmes
   intensités de consultation -> ressources proches) ;
3. on garde les N plus proches (3 par défaut).

Ce modèle ne dépend pas de l'étudiant connecté : il décrit le lien entre deux ressources.
Une ressource que personne n'a consultée n'a aucun voisin -> liste vide (on n'invente rien).

Fonctions à appeler :
    fit_knn_items(X)                         -> (nn_items, Xt) : modèle + matrice ressources x étudiants
    similar_items(i, Xt, nn_items, n)        -> positions des n ressources les plus similaires à `i`
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors

from reco_utils import EMPTY

__all__ = ["N_SIMILAR", "fit_knn_items", "similar_items"]

N_SIMILAR = 3    # nombre de ressources similaires affichées


def fit_knn_items(X):
    """Prépare la recherche de ressources voisines.
    `X` : matrice étudiants x ressources (celle de build_matrix).
    Retourne (nn_items, Xt) où Xt est la transposée : ressources x étudiants."""
    Xt = X.T.tocsr()
    nn_items = NearestNeighbors(metric="cosine", algorithm="brute")
    nn_items.fit(Xt)
    return nn_items, Xt


def similar_items(i, Xt, nn_items, n=N_SIMILAR, allowed=None):
    """Positions des `n` ressources les plus similaires à la ressource en position `i`,
    de la plus proche à la moins proche.
    `allowed` (optionnel) : masque booléen des ressources autorisées (module, type…)."""
    n_items = Xt.shape[0]
    if n <= 0 or Xt[i].nnz == 0:                 # ressource jamais consultée : pas de voisins
        return EMPTY
    # n+1 voisins demandés car la ressource est sa propre voisine la plus proche : on la retire.
    # Avec un masque, on demande tout le classement pour pouvoir filtrer ensuite.
    n_ask = n_items if allowed is not None else min(n + 1, n_items)
    dist, ind = nn_items.kneighbors(Xt[i], n_neighbors=n_ask)
    dist, ind = dist[0], ind[0]
    sims = 1.0 - dist                            # similarité cosinus = 1 - distance cosinus

    keep = (ind != i) & (sims > 1e-12)           # ni elle-même, ni une ressource sans rapport
    if allowed is not None:
        keep &= np.asarray(allowed, dtype=bool)[ind]
    return ind[keep][:n]
