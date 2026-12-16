"""Briques communes aux modèles de recommandation .

Issu du notebook oulad_knn_reco.ipynb. Ce fichier ne dépend ni de Streamlit ni d'OULAD : il ne
connaît que le format standard décrit dans donnees_oulad.py (colonnes id_etudiant,
id_ressource, poids).

Convention : une matrice X (scipy csr_matrix) a une ligne par étudiant et une colonne par
ressource ; chaque case vaut transformation(somme des poids), log(1 + poids) par défaut. Les
fonctions renvoient des POSITIONS de colonnes (pas des identifiants) : c'est à l'appelant de
les retraduire en identifiants de ressources.
"""
import numpy as np
from scipy.sparse import csr_matrix, vstack

N_RECO = 10                   # nombre de ressources recommandées par défaut
REVISION_SEEN_RATIO = 0.5     # mode révision : part de ressources DÉJÀ vues (0.5 = moitié-moitié)
EMPTY = np.array([], dtype=int)   # « liste vide » de positions


def build_matrix(df, student_index, item_index, transform=np.log1p):
    """Construit la matrice creuse étudiants x ressources à partir des interactions `df`
    (format standard : colonnes id_etudiant, id_ressource, poids).

    `transform` : ce qu'on applique à la somme des poids d'un couple (étudiant, ressource).
    Par défaut log(1 + poids) : 200 clics ne pèsent pas 200 fois plus que 1 clic. Pour des notes
    déjà bornées (quiz sur 20, sur 100), on peut passer par exemple `lambda v: v / 20`.
"""
    # 1) un étudiant interagit parfois plusieurs jours avec la même ressource : on additionne
    agg = df.groupby(["id_etudiant", "id_ressource"], as_index=False)["poids"].sum()
    # 2) identifiant -> position dans la matrice
    rows = agg.id_etudiant.map(student_index).values
    cols = agg.id_ressource.map(item_index).values
    # 3) mise à l'échelle des poids
    vals = transform(agg.poids.values.astype(float))
    return csr_matrix((vals, (rows, cols)), shape=(len(student_index), len(item_index)))


def student_split(students, periode, share=0.20, seed_base=20261117):
    """Partage REPRODUCTIBLE des étudiants d'une période en deux groupes disjoints,
    chacun de `share` des étudiants : (validation, test).

    Le réglage de K et d'ALPHA se fait sur le premier groupe, la mesure publiée sur le second.
    La graine dépend de la période, donc le
    partage est le même à chaque lancement."""
    rng = np.random.default_rng(seed_base + int.from_bytes(str(periode).encode(), "big") % 100000)
    shuffled = [int(x) for x in rng.permutation(sorted(students))]
    n = int(len(shuffled) * share)
    return set(shuffled[:n]), set(shuffled[n:2 * n])


def update_student_row(X, u, clicks, transform=np.log1p):
    """Copie de X dont la ligne de l'étudiant `u` est remplacée par ses interactions actuelles.
    `clicks` : dictionnaire position de la ressource -> poids (nombre de clics…).
    `transform` : la même que pour build_matrix, pour rester à la même échelle.
    Sert à tenir compte des consultations faites pendant la session sans reconstruire X."""
    cols = np.array(sorted(clicks), dtype=int)
    vals = transform(np.array([clicks[c] for c in cols], dtype=float))
    row = csr_matrix((vals, (np.zeros(len(cols), dtype=int), cols)), shape=(1, X.shape[1]))
    return vstack([X[:u], row, X[u + 1:]], format="csr")


def top_n(scores, n):
    """Positions des n meilleurs scores, du meilleur au moins bon.
    Ignore les scores -inf (ressources interdites) et les scores <= 0 (rien à recommander)."""
    if n <= 0:
        return EMPTY
    best = np.argsort(-scores, kind="stable")[:n]
    return best[np.isfinite(scores[best]) & (scores[best] > 0)]


def _apply_allowed(scores, allowed):
    """Interdit (-inf) les ressources hors du masque booléen `allowed` (ex. autres modules,
    autre type de ressource). `allowed=None` : tout est autorisé."""
    s = np.array(scores, dtype=float, copy=True)
    if allowed is not None:
        s[~np.asarray(allowed, dtype=bool)] = -np.inf
    return s


def discovery_from_scores(u, X, scores, n_reco=N_RECO, allowed=None):
    """DÉCOUVERTE : meilleures ressources selon `scores` que l'étudiant `u` n'a JAMAIS consultées."""
    s = _apply_allowed(scores, allowed)
    s[X[u].indices] = -np.inf          # ressources déjà vues : interdites
    return top_n(s, n_reco)


def revision_from_scores(u, X, scores, n_reco=N_RECO, ratio=REVISION_SEEN_RATIO,
                         allowed=None, seen_scores=None):
    """RÉVISION : retourne (part déjà vue, part nouvelle).
    - part nouvelle : meilleures ressources selon `scores` jamais consultées
    - part déjà vue : ses ressources déjà consultées, classées par `seen_scores`
      (par défaut `scores`). Le quota empêche les déjà vues d'écraser les nouvelles."""
    n_seen = int(round(n_reco * ratio))
    seen_idx = X[u].indices
    base_seen = scores if seen_scores is None else seen_scores

    s_seen = np.full(X.shape[1], -np.inf)
    s_seen[seen_idx] = np.asarray(base_seen, dtype=float)[seen_idx]
    s_seen = _apply_allowed(s_seen, allowed)

    s_new = _apply_allowed(scores, allowed)
    s_new[seen_idx] = -np.inf
    return top_n(s_seen, n_seen), top_n(s_new, n_reco - n_seen)
