"""Package des méthodes de référence (baselines) pour le résumé extractif (T25).

Exporte :
    - lead_k : sélectionne les k premières phrases (Lead-k)
    - tfidf_vectorize : construit la matrice TF-IDF des phrases
    - cosine_similarity_matrix : matrice de similarité cosinus
    - pagerank : algorithme PageRank pour graphe de similarité
    - textrank_scores : scores TextRank par phrase
    - textrank_select : sélectionne les k meilleures phrases selon TextRank
"""

from .lead3 import lead_k
from .tfidf import tfidf_vectorize, cosine_similarity_matrix
from .pagerank import pagerank
from .textrank import textrank_scores, textrank_select

__all__ = [
    "lead_k",
    "tfidf_vectorize",
    "cosine_similarity_matrix",
    "pagerank",
    "textrank_scores",
    "textrank_select",
]