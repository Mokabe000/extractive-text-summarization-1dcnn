"""
T09 - Encodage des documents en tableaux d'entiers (S, L) + masque de phrase.
NumPy uniquement pour le calcul. Aucun test ici : voir test_encode.py.
"""
import re
import numpy as np

PAD_INDEX = 0   # <PAD>
UNK_INDEX = 1   # <UNK>


def tokenize(sentence: str) -> list:
    """Texte -> liste de mots en minuscules (même tokenisation que T04)."""
    return re.findall(r"\w+", sentence.lower())


def build_vocab(tokenized_docs) -> dict:
    """Construit le dictionnaire mot -> indice (0 = <PAD>, 1 = <UNK>)."""
    vocab = {"<PAD>": PAD_INDEX, "<UNK>": UNK_INDEX}
    for doc in tokenized_docs:
        for sent in doc:
            for w in sent:
                if w not in vocab:
                    vocab[w] = len(vocab)
    return vocab


#===== Fonction a appele =============
def encode(document_sentences, max_sentences=30, max_words_per_sentence=50,
           pad_index=PAD_INDEX, vocab_size=None):
    """
    document_sentences : liste de listes d'indices de mots.
    Retourne :
      - matrix (S, L) int32, remplie avec pad_index
      - sentence_mask (S,) int32 : 1 = vraie phrase, 0 = remplissage
    """
    # Les phrases vides sont ignorées pour que mask.sum() = nb de vraies phrases
    sentences = [s for s in document_sentences if len(s) > 0][:max_sentences]

    matrix = np.full((max_sentences, max_words_per_sentence), pad_index, dtype=np.int32)
    sentence_mask = np.zeros(max_sentences, dtype=np.int32)

    for i, sent in enumerate(sentences):
        n = min(len(sent), max_words_per_sentence)
        matrix[i, :n] = sent[:n]
        sentence_mask[i] = 1

    if vocab_size is not None:
        assert matrix.max() < vocab_size and matrix.min() >= 0, "indice hors vocabulaire"
    return matrix, sentence_mask


def decode(matrix, sentence_mask, inv_vocab, pad_index=PAD_INDEX):
    """Retrouve les mots d'origine (hors troncature)."""
    return [[inv_vocab[w] for w in row if w != pad_index]
            for row, m in zip(matrix, sentence_mask) if m]