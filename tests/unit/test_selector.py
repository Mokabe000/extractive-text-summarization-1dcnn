"""
Tests de la tâche T24 : critères d'acceptation de extract_summary.
Lancer avec : pytest test_extract_summary.py -v
"""

import numpy as np
import pytest

from src.summarizer.selection.selector import extract_summary


@pytest.fixture
def doc():
    sents = [
        "Le chat dort sur le canapé du salon.",
        "Le chat dort sur le canapé du salon aussi.",  # quasi doublon de la 0
        "Court.",                                       # < 5 mots
        "La bourse a fortement progressé ce matin à Paris.",
        "",                                             # padding
    ]
    scores = np.array([0.9, 0.88, 0.99, 0.6, 0.0])
    mask = np.array([1, 1, 1, 1, 0])
    vecs = np.array(
        [[1, 0, 0], [0.99, 0.1, 0], [0, 0, 1], [0, 1, 0], [0, 0, 0]], dtype=float
    )
    return sents, scores, mask, vecs


# --- Critère 1 : exactement k phrases (ou toutes si moins), jamais de padding ---
def test_exactly_k_sentences_without_filter():
    sents = [f"Ceci est la phrase numéro {i} du document." for i in range(10)]
    scores = np.arange(10, dtype=float)
    mask = np.ones(10)
    out = extract_summary(sents, scores, mask, k=3)
    assert len(out) == 3


def test_fewer_sentences_than_k_returns_all_valid():
    sents = ["Première phrase assez longue ici.", "Deuxième phrase assez longue ici."]
    out = extract_summary(sents, np.array([0.5, 0.7]), np.ones(2), k=3)
    assert out == sents


def test_never_returns_padding(doc):
    sents, scores, mask, _ = doc
    out = extract_summary(sents, scores, mask, k=5)
    assert "" not in out


def test_empty_when_no_valid_sentence():
    out = extract_summary(["", ""], np.array([0.1, 0.2]), np.array([0, 0]), k=3)
    assert out == []


# --- Critère 2 : ordre d'origine ---
def test_original_order_is_kept():
    sents = [f"Ceci est la phrase numéro {i} du document." for i in range(6)]
    scores = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7])  # top-3 = indices 1, 3, 5
    out = extract_summary(sents, scores, np.ones(6), k=3)
    assert out == [sents[1], sents[3], sents[5]]


# --- Critère 3 : phrases de moins de 5 mots ignorées ---
def test_short_sentences_are_ignored(doc):
    sents, scores, mask, _ = doc
    out = extract_summary(sents, scores, mask, k=3)
    assert "Court." not in out  # pourtant le meilleur score (0.99)


def test_min_words_is_configurable():
    sents = ["Trois mots seulement.", "Cette phrase contient bien plus de mots."]
    out = extract_summary(sents, np.array([0.9, 0.1]), np.ones(2), k=2, min_words=3)
    assert len(out) == 2


# --- Critère 4 : filtre de redondance ---
def _max_pairwise_sim(selected, sents, vecs):
    idx = [sents.index(s) for s in selected]
    v = vecs / np.where(np.linalg.norm(vecs, axis=1, keepdims=True) == 0, 1,
                        np.linalg.norm(vecs, axis=1, keepdims=True))
    return max(
        (float(v[i] @ v[j]) for a, i in enumerate(idx) for j in idx[a + 1:]),
        default=0.0,
    )


def test_redundancy_filter_respects_threshold(doc):
    sents, scores, mask, vecs = doc
    out = extract_summary(sents, scores, mask, vecs, k=3, similarity_threshold=0.85)
    assert _max_pairwise_sim(out, sents, vecs) <= 0.85
    assert len(out) == 2  # le quasi-doublon est rejeté, k non atteint (strict)


def test_non_strict_completes_to_k(doc):
    sents, scores, mask, vecs = doc
    out = extract_summary(sents, scores, mask, vecs, k=3, strict=False)
    assert len(out) == 3 or len(out) == 3  # complété malgré le seuil


def test_redundancy_filter_keeps_original_order(doc):
    sents, scores, mask, vecs = doc
    out = extract_summary(sents, scores, mask, vecs, k=3)
    assert out == [s for s in sents if s in out]


# --- Validation des entrées ---
def test_size_mismatch_raises():
    with pytest.raises(ValueError):
        extract_summary(["a b c d e f"], np.array([]), np.array([1]), k=1)