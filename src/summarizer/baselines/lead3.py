"""Méthode de référence Lead-k (T25).

Sélectionne simplement les k premières phrases du document.
C'est une baseline très forte pour les articles de presse où l'information
importante est souvent au début.
"""

from typing import List


def lead_k(sentences: List[str], k: int = 3) -> List[int]:
    """
    Retourne les indices des k premières phrases.

    Args:
        sentences: liste des phrases du document (chaînes de caractères).
        k: nombre de phrases à sélectionner (défaut 3).

    Returns:
        Liste d'indices [0, 1, ..., min(k, n)-1] où n = len(sentences).

    Exemples:
        >>> lead_k(["A", "B", "C", "D"], 3)
        [0, 1, 2]
        >>> lead_k(["A", "B"], 3)
        [0, 1]
    """
    n = len(sentences)
    if n == 0:
        return []
    return list(range(min(k, n)))