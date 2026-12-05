"""Tests unitaires pour les baselines Lead-3 et TextRank (T25)."""

import numpy as np
import pytest
from src.summarizer.baselines.lead3 import lead_k
from src.summarizer.baselines.tfidf import tfidf_vectorize, cosine_similarity_matrix
from src.summarizer.baselines.pagerank import pagerank
from src.summarizer.baselines.textrank import textrank_scores, textrank_select


# ============================================================
# Tests Lead-3
# ============================================================

def test_lead3_normal():
    """Lead-3 sur 10 phrases renvoie [0, 1, 2]."""
    sentences = [f"Phrase {i}" for i in range(10)]
    indices = lead_k(sentences, k=3)
    assert indices == [0, 1, 2]


def test_lead3_short_document():
    """Lead-3 sur 2 phrases renvoie [0, 1]."""
    sentences = ["Phrase 1", "Phrase 2"]
    indices = lead_k(sentences, k=3)
    assert indices == [0, 1]


def test_lead3_single_sentence():
    """Lead-3 sur 1 phrase renvoie [0]."""
    sentences = ["Seule phrase"]
    indices = lead_k(sentences, k=3)
    assert indices == [0]


def test_lead3_empty():
    """Lead-3 sur document vide renvoie liste vide."""
    indices = lead_k([], k=3)
    assert indices == []


def test_lead3_k_zero():
    """Lead-3 avec k=0 renvoie liste vide."""
    sentences = ["A", "B", "C"]
    indices = lead_k(sentences, k=0)
    assert indices == []


# ============================================================
# Tests TF-IDF / Similarité cosinus
# ============================================================

def test_tfidf_identical_sentences():
    """Deux phrases identiques -> similarité = 1."""
    sentences = ["le chat mange", "le chat mange"]
    tokens = [s.split() for s in sentences]
    X, _ = tfidf_vectorize(tokens)
    sim = cosine_similarity_matrix(X)
    assert sim.shape == (2, 2)
    assert np.allclose(sim[0, 1], 1.0, atol=1e-9)
    assert np.allclose(sim[1, 0], 1.0, atol=1e-9)


def test_tfidf_no_common_words():
    """Phrases sans mot commun -> similarité = 0."""
    # Pas de mots communs (pas d'articles "le" partagés)
    sentences = ["chat dort", "chien court"]
    tokens = [s.split() for s in sentences]
    X, _ = tfidf_vectorize(tokens)
    sim = cosine_similarity_matrix(X)
    assert np.allclose(sim[0, 1], 0.0, atol=1e-9)
    assert np.allclose(sim[1, 0], 0.0, atol=1e-9)


def test_tfidf_empty_sentence():
    """Phrase vide -> vecteur nul, similarité 0 sans division par zéro."""
    sentences = ["", "le chat mange"]
    tokens = [s.split() for s in sentences]
    X, _ = tfidf_vectorize(tokens)
    sim = cosine_similarity_matrix(X)
    assert np.allclose(sim[0, 1], 0.0, atol=1e-9)
    assert np.allclose(sim[0, 0], 0.0, atol=1e-9)  # phrase vide avec elle-même = 0 (vecteur nul)


def test_tfidf_diagonal_is_one():
    """Diagonale de la matrice de similarité = 1 (phrases non vides)."""
    sentences = ["le chat mange", "le chien court", "l oiseau vole"]
    tokens = [s.split() for s in sentences]
    X, _ = tfidf_vectorize(tokens)
    sim = cosine_similarity_matrix(X)
    assert np.allclose(np.diag(sim), 1.0, atol=1e-9)


def test_tfidf_symmetry():
    """Matrice de similarité symétrique."""
    sentences = ["le chat mange", "le chien court", "l oiseau vole"]
    tokens = [s.split() for s in sentences]
    X, _ = tfidf_vectorize(tokens)
    sim = cosine_similarity_matrix(X)
    assert np.allclose(sim, sim.T, atol=1e-9)


# ============================================================
# Tests PageRank
# ============================================================

def test_pagerank_single_node():
    """PageRank sur 1 nœud -> score 1."""
    M = np.array([[1.0]])
    scores = pagerank(M)
    assert np.allclose(scores, [1.0])


def test_pagerank_uniform_graph():
    """Graphe complet uniforme -> scores uniformes."""
    M = np.ones((3, 3)) - np.eye(3)  # 1 partout sauf diagonale
    scores = pagerank(M, damping=0.85, tol=1e-10)
    assert np.allclose(scores, 1.0 / 3, atol=1e-6)


def test_pagerank_scores_positive_and_sum_to_one():
    """Scores PageRank positifs et de somme 1."""
    M = np.array([
        [0, 0.5, 0.5],
        [0.5, 0, 0.5],
        [0.5, 0.5, 0]
    ])
    scores = pagerank(M)
    assert np.all(scores > 0)
    assert np.isclose(scores.sum(), 1.0)


def test_pagerank_zero_column_handling():
    """Colonne nulle -> distribution uniforme."""
    # Nœud 2 n'a pas de liens entrants (colonne 2 nulle)
    M = np.array([
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 0]
    ])
    scores = pagerank(M)
    assert np.all(scores > 0)
    assert np.isclose(scores.sum(), 1.0)


def test_pagerank_matches_networkx():
    """PageRank maison concorde avec networkx (si installé)."""
    networkx = pytest.importorskip("networkx")

    # 5 graphes aléatoires symétriques
    np.random.seed(42)
    for _ in range(5):
        n = np.random.randint(3, 8)
        # Matrice d'adjacence aléatoire symétrique
        A = np.random.rand(n, n)
        A = (A + A.T) / 2  # symétrique
        np.fill_diagonal(A, 0)  # pas d'auto-liens
        A = (A > 0.5).astype(float)  # binariser

        # PageRank maison
        scores_custom = pagerank(A, damping=0.85, tol=1e-10, max_iter=200)

        # PageRank networkx
        G = networkx.from_numpy_array(A)
        scores_nx = networkx.pagerank(G, alpha=0.85, tol=1e-10, max_iter=200)
        scores_nx_array = np.array([scores_nx[i] for i in range(n)])

        # Normaliser les deux pour somme = 1 (déjà le cas normalement)
        scores_custom = scores_custom / scores_custom.sum()
        scores_nx_array = scores_nx_array / scores_nx_array.sum()

        # Écart max < 1e-4
        max_diff = np.abs(scores_custom - scores_nx_array).max()
        assert max_diff < 1e-4, f"Écart PageRank trop grand: {max_diff}"


# ============================================================
# Tests TextRank
# ============================================================

def test_textrank_scores_shape():
    """Scores TextRank ont la bonne forme."""
    sentences = ["Phrase une.", "Phrase deux.", "Phrase trois.", "Phrase quatre."]
    scores = textrank_scores(sentences)
    assert scores.shape == (4,)
    assert np.isclose(scores.sum(), 1.0)
    assert np.all(scores >= 0)


def test_textrank_select_indices():
    """TextRank renvoie des indices triés, uniques, dans [0, n-1]."""
    sentences = [f"Phrase {i}." for i in range(10)]
    indices = textrank_select(sentences, k=3)
    assert len(indices) == 3
    assert indices == sorted(indices)  # ordre du document
    assert all(0 <= i < 10 for i in indices)
    assert len(set(indices)) == 3  # uniques


def test_textrank_select_k_greater_than_n():
    """Si k > n, renvoie tous les indices."""
    sentences = ["A.", "B."]
    indices = textrank_select(sentences, k=5)
    assert indices == [0, 1]


def test_textrank_select_empty():
    """Document vide -> liste vide."""
    indices = textrank_select([], k=3)
    assert indices == []


def test_textrank_single_sentence():
    """Une phrase -> [0]."""
    sentences = ["Unique phrase."]
    indices = textrank_select(sentences, k=3)
    assert indices == [0]


# ============================================================
# Test d'intégration léger
# ============================================================

def test_integration_mini_validation():
    """100% des documents d'un mini-jeu obtiennent un résumé non vide."""
    # Mini jeu de 5 documents artificiels
    documents = [
        "Le chat mange. Le chien dort. L oiseau vole.",
        "Premiere phrase. Deuxieme phrase. Troisieme phrase. Quatrieme phrase.",
        "Un seul document avec plusieurs phrases pour tester la selection.",
        "Court. Mais valide.",
        "Un document un peu plus long avec plusieurs phrases distinctes pour que TextRank puisse faire son travail correctement."
    ]

    k = 2
    success_lead3 = 0
    success_textrank = 0

    for doc in documents:
        sentences = [s.strip() for s in doc.split(". ") if s.strip()]
        if not sentences:
            continue

        # Lead-3
        lead_indices = lead_k(sentences, k)
        lead_summary = " ".join(sentences[i] for i in lead_indices)
        if lead_summary:
            success_lead3 += 1

        # TextRank
        tr_indices = textrank_select(sentences, k)
        tr_summary = " ".join(sentences[i] for i in tr_indices)
        if tr_summary:
            success_textrank += 1

    assert success_lead3 == len(documents), f"Lead-3: {success_lead3}/{len(documents)}"
    assert success_textrank == len(documents), f"TextRank: {success_textrank}/{len(documents)}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])