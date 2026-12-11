"""T08 - Construction du vocabulaire (entraînement UNIQUEMENT).

Comptage de fréquences + troncature aux N mots les plus fréquents,
avec <PAD> (indice 0) et <UNK> (indice 1).
"""
from collections import Counter

PAD = "<PAD>"
UNK = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1
MAX_WORDS = 30_000


def build_vocab(train_tokenized, max_words=MAX_WORDS):
    """Construit (word2idx, idx2word) à partir du jeu d'ENTRAÎNEMENT seul.

    train_tokenized : itérable de listes de tokens (une liste par document).
    Ne jamais passer ici des données de validation ou de test (fuite).
    """
    counter = Counter()
    for tokens in train_tokenized:
        counter.update(tokens)

    # Tri déterministe : fréquence décroissante, puis ordre alphabétique
    most_common = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    kept = [w for w, _ in most_common if w not in (PAD, UNK)][:max_words]

    word2idx = {PAD: PAD_IDX, UNK: UNK_IDX}
    for w in kept:
        word2idx[w] = len(word2idx)
    idx2word = {i: w for w, i in word2idx.items()}
    return word2idx, idx2word


def encode(tokens, word2idx):
    """Mots -> indices ; les mots hors vocabulaire deviennent <UNK>."""
    return [word2idx.get(t, UNK_IDX) for t in tokens]


def unk_rate(tokenized_docs, word2idx):
    """Taux de mots inconnus (tokens hors vocabulaire / total des tokens)."""
    total = unknown = 0
    for tokens in tokenized_docs:
        for t in tokens:
            total += 1
            if t not in word2idx:
                unknown += 1
    return unknown / total if total else 0.0
