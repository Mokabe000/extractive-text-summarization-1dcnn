"""TextRank pour le résumé extractif (T25).

Utilise TF-IDF + similarité cosinus + PageRank pour scorer les phrases,
puis sélectionne les k meilleures en les remettant dans l'ordre du document.
"""

from typing import List, Tuple

import numpy as np

from .tfidf import tfidf_vectorize, cosine_similarity_matrix
from .pagerank import pagerank


def textrank_scores(sentences: List[str], tokenizer=None) -> np.ndarray:
    """
    Calcule les scores TextRank pour chaque phrase d'un document.

    Args:
        sentences: liste des phrases (chaînes de caractères).
        tokenizer: fonction optionnelle pour tokeniser (défaut: split simple sur espaces + ponctuation).

    Returns:
        Array de scores de forme (n_phrases,), somme = 1.
    """
    if not sentences:
        return np.array([], dtype=np.float64)

    n = len(sentences)
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    # Tokenisation simple par défaut
    if tokenizer is None:
        def simple_tokenize(text: str) -> List[str]:
            import re
            return re.findall(r"\w+", text.lower())

        tokenizer = simple_tokenize

    # Tokeniser toutes les phrases
    sentences_tokens = [tokenizer(s) for s in sentences]

    # Matrice TF-IDF
    tfidf_matrix, _ = tfidf_vectorize(sentences_tokens)

    # Matrice de similarité cosinus
    sim_matrix = cosine_similarity_matrix(tfidf_matrix)

    # PageRank sur la matrice de similarité
    scores = pagerank(sim_matrix)

    return scores


def textrank_select(sentences: List[str], k: int = 3, tokenizer=None) -> List[int]:
    """
    Sélectionne les k meilleures phrases selon TextRank, remises dans l'ordre du document.

    Args:
        sentences: liste des phrases du document.
        k: nombre de phrases à sélectionner (défaut 3).
        tokenizer: fonction optionnelle pour tokeniser.

    Returns:
        Liste triée des indices des k phrases sélectionnées (ordre original du document).
    """
    if not sentences:
        return []

    n = len(sentences)
    k = min(k, n)

    scores = textrank_scores(sentences, tokenizer=tokenizer)

    # Indices des k meilleures phrases (par score décroissant)
    top_k_indices = np.argsort(scores)[::-1][:k]

    # Remettre dans l'ordre du document (tri croissant des indices)
    selected = sorted(top_k_indices.tolist())

    return selected