"""Modèle 1 : POPULARITÉ (issu du notebook oulad_knn_reco.ipynb).

Une ressource est « populaire » si beaucoup d'étudiants DIFFÉRENTS l'ont consultée
(on compte des étudiants distincts, pas des clics). Le résultat ne dépend pas de qui est
l'étudiant, à part ce qu'il a déjà vu : c'est le point de comparaison du KNN.

Fonctions à appeler :
    popularity_scores(train, item_index)          -> vecteur de scores (1 par ressource)
    popularity_discovery(u, X, pop, n_reco)       -> positions recommandées (jamais vues)
    popularity_revision(u, X, pop, n_reco, ratio) -> (positions déjà vues, positions nouvelles)
"""
import numpy as np

from reco_utils import (EMPTY, N_RECO, REVISION_SEEN_RATIO,
                        discovery_from_scores, revision_from_scores)

__all__ = ["popularity_scores", "popularity_discovery", "popularity_revision"]


def popularity_scores(train, item_index):
    """Pour chaque ressource : nombre d'étudiants distincts qui l'ont consultée.
    `train` = interactions au format standard (colonnes id_etudiant, id_ressource).
    `item_index` = identifiant de ressource -> position. Dans l'application, on lui donne
    TOUT l'historique."""
    counts = train.groupby("id_ressource")["id_etudiant"].nunique()
    scores = np.zeros(len(item_index))
    scores[counts.index.map(item_index).to_numpy()] = counts.to_numpy()
    return scores


def popularity_discovery(u, X, pop, n_reco=N_RECO, allowed=None):
    """DÉCOUVERTE : les ressources les plus populaires que l'étudiant `u` n'a jamais consultées.
    `allowed` (optionnel) : masque booléen des ressources autorisées (module, type…)."""
    return discovery_from_scores(u, X, pop, n_reco, allowed)


def popularity_revision(u, X, pop, n_reco=N_RECO, ratio=REVISION_SEEN_RATIO, allowed=None):
    """RÉVISION : retourne (part déjà vue, part nouvelle).
    - part déjà vue : SES ressources les plus cliquées
    - part nouvelle : les plus populaires qu'il n'a pas vues"""
    own = X[u].toarray().ravel()           # intensité de clics de l'étudiant sur chaque ressource
    return revision_from_scores(u, X, pop, n_reco, ratio, allowed, seen_scores=own)
