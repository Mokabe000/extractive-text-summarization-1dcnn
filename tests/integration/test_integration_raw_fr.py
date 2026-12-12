"""Tests d'integration utilisant les donnees brutes francaises (tests/unit/data/raw_fr/).

Ces tests verifient que le pipeline complet (nettoyage, segmentation,
tokenisation, encodage, modele CNN, selection) fonctionne sur de vrais
articles en francais issus du jeu de donnees de test.
"""

from pathlib import Path

import numpy as np
import pytest

from summarizer.preprocessing.cleaner import clean
from summarizer.preprocessing.tokenizer import tokenize
from summarizer.segmentation.split_text import segment_sentences
from summarizer.features.encoder import encode
from summarizer.model.summarizer_cnn import SummarizerCNN
from summarizer.selection.selector import extract_summary


RAW_FR_DIR = Path(__file__).resolve().parents[1] / "unit" / "data" / "raw_fr"


def _load_articles(n: int = 5) -> list[str]:
    """Charge n articles bruts depuis raw_fr."""
    files = sorted(RAW_FR_DIR.glob("article_*.txt"))[:n]
    articles = []
    for f in files:
        text = f.read_text(encoding="utf-8").strip()
        if text:
            articles.append(text)
    return articles


def _build_vocab(articles: list[str]) -> dict:
    """Construit un vocabulaire simple a partir des articles."""
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for article in articles:
        for sent in segment_sentences(clean(article)):
            for w in tokenize(sent):
                if w not in vocab:
                    vocab[w] = len(vocab)
    return vocab


@pytest.fixture(scope="module")
def articles():
    return _load_articles(5)


@pytest.fixture(scope="module")
def vocab(articles):
    return _build_vocab(articles)


# ---------------------------------------------------------------------------
# Critere 1 : nettoyage + segmentation ne produit pas de phrases vides
# ---------------------------------------------------------------------------
def test_clean_and_segment(articles):
    for article in articles:
        cleaned = clean(article)
        assert cleaned, "nettoyage ne doit pas vider l'article"
        sentences = segment_sentences(cleaned)
        assert len(sentences) >= 1, "au moins une phrase attendue"
        for s in sentences:
            assert s.strip(), "aucune phrase vide"


# ---------------------------------------------------------------------------
# Critere 2 : tokenisation produit des tokens valides
# ---------------------------------------------------------------------------
def test_tokenize(articles):
    for article in articles:
        sentences = segment_sentences(clean(article))
        for s in sentences:
            toks = tokenize(s)
            assert all(isinstance(t, str) and t for t in toks)


# ---------------------------------------------------------------------------
# Critere 3 : encodage donne une matrice (S, L) + masque coherent
# ---------------------------------------------------------------------------
def test_encode(articles, vocab):
    for article in articles:
        sentences = segment_sentences(clean(article))
        tokenized = [tokenize(s) for s in sentences]
        indices = [[vocab.get(w, vocab["<UNK>"]) for w in sent] for sent in tokenized]

        matrix, mask = encode(
            indices,
            max_sentences=30,
            max_words_per_sentence=50,
            pad_index=vocab["<PAD>"],
            vocab_size=len(vocab),
        )

        assert matrix.shape == (30, 50)
        assert mask.shape == (30,)
        assert mask.sum() <= len(sentences)
        assert mask.sum() == matrix.shape[0] - int((mask == 0).sum())


# ---------------------------------------------------------------------------
# Critere 4 : forward du modele CNN ne produit pas de NaN/Inf
# ---------------------------------------------------------------------------
def test_model_forward(articles, vocab):
    model = SummarizerCNN(
        vocab_size=len(vocab),
        max_sentences=30,
        max_words_per_sentence=50,
        embedding_dim=32,
        sentence_filters=16,
        sentence_filter_sizes=(1, 2, 3),
        context_filters=16,
        context_filter_sizes=(2, 3),
        context_output_dim=48,
        dense_hidden=16,
        dropout_rate=0.0,
        pad_id=vocab["<PAD>"],
        seed=42,
    )

    for article in articles:
        sentences = segment_sentences(clean(article))
        tokenized = [tokenize(s) for s in sentences]
        indices = [[vocab.get(w, vocab["<UNK>"]) for w in sent] for sent in tokenized]

        matrix, mask = encode(
            indices,
            max_sentences=30,
            max_words_per_sentence=50,
            pad_index=vocab["<PAD>"],
            vocab_size=len(vocab),
        )

        scores = model.forward(matrix, mask=mask.astype(bool), training=False)
        assert scores.shape == (30,)
        assert not np.any(np.isnan(scores))
        assert not np.any(np.isinf(scores))
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


# ---------------------------------------------------------------------------
# Critere 5 : backward + mise à jour sans NaN
# ---------------------------------------------------------------------------
def test_model_backward(articles, vocab):
    model = SummarizerCNN(
        vocab_size=len(vocab),
        max_sentences=30,
        max_words_per_sentence=50,
        embedding_dim=32,
        sentence_filters=16,
        sentence_filter_sizes=(1, 2, 3),
        context_filters=16,
        context_filter_sizes=(2, 3),
        context_output_dim=48,
        dense_hidden=16,
        dropout_rate=0.0,
        pad_id=vocab["<PAD>"],
        seed=42,
    )

    article = articles[0]
    sentences = segment_sentences(clean(article))
    tokenized = [tokenize(s) for s in sentences]
    indices = [[vocab.get(w, vocab["<UNK>"]) for w in sent] for sent in tokenized]

    matrix, mask = encode(
        indices,
        max_sentences=30,
        max_words_per_sentence=50,
        pad_index=vocab["<PAD>"],
        vocab_size=len(vocab),
    )

    # Etiquettes binaires factices : premieres sentences positives
    y = np.zeros((1, 30), dtype=np.float64)
    n_real = int(mask.sum())
    k = min(3, n_real)
    y[0, :k] = 1.0

    scores = model.forward(matrix, mask=mask.astype(bool), training=True)
    loss = model.backward(y, mask=mask.astype(bool))

    assert not np.isnan(loss)

    # Mise a jour des parametres
    lr = 0.01
    for param, grad in model.params():
        param -= lr * grad

    model.reset_pad()

    # Nouveau forward apres mise a jour
    scores2 = model.forward(matrix, mask=mask.astype(bool), training=False)
    assert not np.any(np.isnan(scores2))


# ---------------------------------------------------------------------------
# Critere 6 : selection extrait des phrases du document, dans l'ordre
# ---------------------------------------------------------------------------
def test_selection_returns_original_sentences(articles, vocab):
    model = SummarizerCNN(
        vocab_size=len(vocab),
        max_sentences=30,
        max_words_per_sentence=50,
        embedding_dim=32,
        sentence_filters=16,
        sentence_filter_sizes=(1, 2, 3),
        context_filters=16,
        context_filter_sizes=(2, 3),
        context_output_dim=48,
        dense_hidden=16,
        dropout_rate=0.0,
        pad_id=vocab["<PAD>"],
        seed=42,
    )

    for article in articles:
        sentences = segment_sentences(clean(article))
        tokenized = [tokenize(s) for s in sentences]
        indices = [[vocab.get(w, vocab["<UNK>"]) for w in sent] for sent in tokenized]

        matrix, mask = encode(
            indices,
            max_sentences=30,
            max_words_per_sentence=50,
            pad_index=vocab["<PAD>"],
            vocab_size=len(vocab),
        )

        scores = model.forward(matrix, mask=mask.astype(bool), training=False)
        n_real = int(mask.sum())

        if n_real == 0:
            continue

        # Vecteurs de contexte pour MMR (optionnel)
        ctx = model._cache["ctx_vectors"]
        if ctx.ndim == 3:
            ctx = ctx[0]
        vectors = ctx[:n_real]

        selected = extract_summary(
            sentences=sentences[:n_real],
            scores=scores[:n_real],
            sentence_mask=mask[:n_real].astype(int),
            sentence_vectors=vectors,
            k=3,
            min_words=1,
        )

        # Toutes les phrases selectionnees doivent appartenir au document
        sentence_set = set(sentences[:n_real])
        for s in selected:
            assert s in sentence_set, f"Phrase selectionnee pas dans le document: {s!r}"

        # L'ordre doit etre preserve (indices croissants)
        positions = [sentences[:n_real].index(s) for s in selected]
        assert positions == sorted(positions), "Les phrases doivent garder l'ordre original"
