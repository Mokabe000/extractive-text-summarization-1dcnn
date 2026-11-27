"""Algorithme PageRank pour TextRank (T25).

Implémentation from scratch de PageRank avec matrice de similarité normalisée
par colonnes (stochastique par colonnes).
"""

import numpy as np


def pagerank(M: np.ndarray, damping: float = 0.85, tol: float = 1e-8, max_iter: int = 100) -> np.ndarray:
    """
    Calcule le vecteur PageRank (scores de centralité) pour une matrice de similarité.

    Algorithme :
        r = (1 - d) / n + d * M @ r

    où M est la matrice de transition (normalisée par colonnes, diagonale à 0),
    d est le facteur d'amortissement (damping factor).

    Args:
        M: matrice de similarité carrée (n, n), valeurs >= 0.
           La diagonale doit être à 0 (pas d'auto-similarité).
        damping: facteur d'amortissement (défaut 0.85).
        tol: tolérance d'arrêt sur la norme L1 de la différence (défaut 1e-8).
        max_iter: nombre maximum d'itérations (défaut 100).

    Returns:
        Vecteur de scores PageRank de forme (n,), somme = 1, valeurs > 0.

    Gestion des colonnes de somme nulle :
        Si une colonne de M est nulle (phrase sans similarité avec les autres),
        on la remplace par une distribution uniforme 1/n.
    """
    n = M.shape[0]
    if n == 0:
        return np.array([], dtype=np.float64)
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    # Copie pour ne pas modifier l'original
    M = M.copy().astype(np.float64)

    # Mettre la diagonale à 0 (pas d'auto-liens)
    np.fill_diagonal(M, 0.0)

    # Normalisation par colonnes (stochastique par colonnes)
    col_sums = M.sum(axis=0)
    # Colonnes de somme nulle -> distribution uniforme
    zero_cols = col_sums == 0
    if np.any(zero_cols):
        M[:, zero_cols] = 1.0 / n
        col_sums[zero_cols] = 1.0

    M = M / col_sums  # Broadcasting : (n, n) / (n,) -> normalise chaque colonne

    # Vecteur initial uniforme
    r = np.full(n, 1.0 / n, dtype=np.float64)

    # Facteur de téléportation
    teleport = (1.0 - damping) / n

    for iteration in range(max_iter):
        r_new = teleport + damping * (M @ r)

        # Vérification de convergence (norme L1)
        diff = np.abs(r_new - r).sum()
        r = r_new

        if diff < tol:
            break

    # Normalisation finale (sécurité)
    r_sum = r.sum()
    if r_sum > 0:
        r = r / r_sum

    return r