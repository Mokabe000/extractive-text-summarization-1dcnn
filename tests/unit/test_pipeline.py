"""
Tests T28 : pipeline summarize(). Lancer : pytest tests/test_summarize.py -v

Le modèle est ici un STUB déterministe (embedding moyen + sigmoïde) : on teste
le pipeline, pas la qualité du modèle. Le temps mesuré est donc celui du
prétraitement + sélection ; refaire la mesure avec le vrai modèle (voir bas de fichier).
"""

import time

import numpy as np
import pytest

from summarizer.preprocessing.cleaner import clean
from summarizer.segmentation.split_text import segment_sentences
from summarizer.preprocessing.tokenizer import tokenize
from summarizer.selection.selector import extract_summary
from summarizer.inference.pipeline import ExtractiveSummarizer

# ---- 5 textes anglais extérieurs au jeu de données ------------------------
TEXTS = [
    "The city council approved a new budget on Tuesday evening. The plan increases "
    "funding for public transport by ten percent. Critics argued that the proposal "
    "ignores the rising cost of housing. Supporters said better buses will reduce "
    "traffic across the downtown area. The mayor promised to publish a detailed "
    "report within three months. Residents will vote on the final version in the spring.",

    "Scientists have discovered a new species of frog in the mountains of Peru. The "
    "animal is smaller than a coin and lives under moss near streams. Researchers "
    "spent two years studying its calls and habitat. The discovery highlights how much "
    "biodiversity remains unknown in remote regions. Conservation groups are now asking "
    "for the area to be protected from mining.",

    "The company announced record profits for the third quarter in a row. Sales of its "
    "latest smartphone exceeded all analyst expectations this year. The chief executive "
    "credited a strong marketing campaign and loyal customers. Shares rose four percent "
    "in early trading after the announcement. Analysts warned that supply shortages could "
    "slow growth in the coming months.",

    "A heavy storm hit the coast of Portugal late on Friday night. Strong winds knocked "
    "down trees and cut power to thousands of homes. Emergency services rescued several "
    "people from flooded streets in the capital. Authorities closed two major bridges "
    "until the water level goes down. Weather forecasters expect calmer conditions by "
    "the end of the weekend.",

    "The national football team won its opening match of the tournament on Sunday. A late "
    "goal from the young striker sealed a two to one victory. The coach praised the "
    "discipline of his defenders after the final whistle. Fans celebrated in the streets "
    "of the capital until the early morning. The team will face a tougher opponent in "
    "its next game on Thursday.",
]


# ---- Stub du modèle -------------------------------------------------------
@pytest.fixture(scope="module")
def vocab():
    v = {"<PAD>": 0, "<UNK>": 1}
    for text in TEXTS:
        for s in segment_sentences(clean(text)):
            for w in tokenize(s):
                v.setdefault(w, len(v))
    return v


class StubModel:
    """Vecteur de phrase = moyenne des embeddings aléatoires fixes de ses mots."""

    def __init__(self, vocab_size, dim=16, seed=0):
        self.emb = np.random.default_rng(seed).normal(size=(vocab_size + 50, dim))

    def forward(self, matrix, mask=None):
        m = (matrix != 0)[..., None]
        summed = (self.emb[matrix] * m).sum(axis=-2)
        counts = np.maximum(m.sum(axis=-2), 1)
        return summed / counts


def stub_scorer(vectors):
    return 1.0 / (1.0 + np.exp(-vectors.sum(axis=1)))


@pytest.fixture(scope="module")
def summarizer(vocab):
    return ExtractiveSummarizer(StubModel(len(vocab)), vocab, scorer=stub_scorer)


# ---- Critère 1 : k phrases pour 5 textes extérieurs -----------------------
@pytest.mark.parametrize("text", TEXTS)
def test_returns_k_sentences(summarizer, text):
    out = summarizer.summarize(text, k=3)
    assert len(out) == 3
    assert all(isinstance(s, str) and s.strip() for s in out)


# ---- Critère 2 : cas limites sans plantage --------------------------------
@pytest.mark.parametrize("text", ["", "   \n\t ", None])
def test_empty_text(summarizer, text):
    assert summarizer.summarize(text, k=3) == []


def test_fewer_than_k_sentences_returns_whole_text(summarizer):
    text = "This is the first sentence of the text. This is the second one."
    out = summarizer.summarize(text, k=3)
    assert out == segment_sentences(clean(text))


def test_fewer_than_k_with_short_sentences_still_returns_all(summarizer):
    out = summarizer.summarize("Hello there. Bye now.", k=3)
    assert len(out) == len(segment_sentences(clean("Hello there. Bye now.")))


def test_text_without_punctuation(summarizer):
    text = "the quick brown fox jumps over the lazy dog and keeps running far away"
    out = summarizer.summarize(text, k=3)
    assert isinstance(out, list) and len(out) >= 1


def _unique_word(i: int) -> str:
    """Mot alphabétique unique (0 -> 'wa', 12 -> 'wbc') : évite que le tokenizer retire les chiffres."""
    return "w" + "".join(chr(97 + int(d)) for d in str(i))


def test_document_longer_than_max_sentences(vocab):
    # 60 phrases distinctes (> max_sentences=30), chacune commençant par une majuscule
    text = " ".join(
        f"{_unique_word(i).capitalize()} {_unique_word(i + 100)} {_unique_word(i + 200)} "
        f"{_unique_word(i + 300)} {_unique_word(i + 400)} appeared today."
        for i in range(60)
    )

    all_sentences = segment_sentences(clean(text))
    assert len(all_sentences) == 60, "le segmenteur doit produire 60 phrases"

    v = dict(vocab)
    for s in all_sentences:
        for w in tokenize(s):
            v.setdefault(w, len(v))

    summ = ExtractiveSummarizer(StubModel(len(v)), v, scorer=stub_scorer)
    out = summ.summarize(text, k=3)

    assert len(out) == 3
    # Les phrases retenues viennent bien des max_sentences premières phrases
    first = all_sentences[: summ.max_sentences]
    assert all(s in first for s in out)
# ---- Critère 3 : mêmes phrases que le chemin d'évaluation -----------------
@pytest.mark.parametrize("text", TEXTS)
def test_same_sentences_as_evaluation_path(summarizer, text):
    sentences, scores, mask, vectors = summarizer.analyze(text)
    expected = extract_summary(sentences, scores, mask, vectors, k=3, min_words=5)
    assert summarizer.summarize(text, k=3) == expected


def test_summary_keeps_original_order(summarizer):
    text = TEXTS[0]
    sentences = segment_sentences(clean(text))
    out = summarizer.summarize(text, k=3)
    positions = [sentences.index(s) for s in out]
    assert positions == sorted(positions)


# ---- Critère 4 : temps de réponse sur ~800 mots ---------------------------
def test_response_time_800_words(summarizer):
    base = " ".join(TEXTS)                          # ~ 270 mots
    text = " ".join([base] * 3)                     # ~ 800 mots
    start = time.perf_counter()
    summarizer.summarize(text, k=3)
    elapsed = time.perf_counter() - start
    print(f"\nTemps summarize (~{len(text.split())} mots) : {elapsed:.3f} s")
    assert elapsed < 2.0