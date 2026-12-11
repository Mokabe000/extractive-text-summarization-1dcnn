"""Tests pytest du ticket T08 (vocabulaire)."""
import random

import pytest

from summarizer.vocabulary import (
    PAD, UNK, PAD_IDX, UNK_IDX, MAX_WORDS,
    build_vocab, encode, unk_rate,
)

TRAIN = [
    ["le", "chat", "dort", "le", "chat"],
    ["le", "chien", "court"],
    ["un", "chat", "noir"],
]
VALID = [["le", "oiseau", "chante"], ["zebre", "dort"]]


def test_vocab_built_on_train_only():
    """Un mot présent seulement en validation devient <UNK>."""
    w2i, _ = build_vocab(TRAIN)
    assert "oiseau" not in w2i and "zebre" not in w2i
    assert encode(["le", "oiseau"], w2i) == [w2i["le"], UNK_IDX]


def test_pad_unk_indices_and_size_limit():
    random.seed(0)
    big = [[f"w{i}" for i in range(40_000)]]
    w2i, i2w = build_vocab(big)
    assert w2i[PAD] == PAD_IDX == 0
    assert w2i[UNK] == UNK_IDX == 1
    assert len(w2i) <= MAX_WORDS + 2
    assert len(w2i) == len(i2w) == MAX_WORDS + 2


def test_keeps_most_frequent_words():
    docs = [["a"] * 5 + ["b"] * 3 + ["c"] * 1]
    w2i, _ = build_vocab(docs, max_words=2)
    assert set(w2i) == {PAD, UNK, "a", "b"}


def test_mappings_are_inverse():
    w2i, i2w = build_vocab(TRAIN)
    for w, i in w2i.items():
        assert i2w[i] == w
    for i, w in i2w.items():
        assert w2i[w] == i
    assert sorted(i2w) == list(range(len(w2i)))  # indices contigus


def test_deterministic():
    assert build_vocab(TRAIN) == build_vocab(TRAIN)


def test_unk_rate():
    w2i, _ = build_vocab(TRAIN)
    # VALID : 5 tokens, "oiseau", "chante", "zebre" inconnus -> 3/5
    assert unk_rate(VALID, w2i) == pytest.approx(3 / 5)
    assert unk_rate([], w2i) == 0.0
