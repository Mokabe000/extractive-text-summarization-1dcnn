"""TF-IDF et similarité cosinus pour TextRank (T25).

Construction de la matrice TF-IDF à partir des phrases tokenisées,
et calcul de la matrice de similarité cosinus entre phrases.
"""

import math
from collections import Counter
from typing import List, Tuple

import numpy as np


def _compute_tf(sentence_tokens: List[str]) -> Counter:
    """
    Calcule la fréquence des termes (TF) pour une phrase.

    Args:
        sentence_tokens: liste des tokens (mots) de la phrase.

    Returns:
        Counter {mot: fréquence dans la phrase}.
    """
    return Counter(sentence_tokens)


def _compute_idf(all_sentence_tokens: List[List[str]], smooth_idf: bool = True) -> dict:
    """
    Calcule l'IDF (Inverse Document Frequency) pour chaque mot du vocabulaire.

    idf = log(n / (1 + df)) + 1  si smooth_idf=True
    idf = log(n / df)            si smooth_idf=False

    où n = nombre total de phrases, df = nombre de phrases contenant le mot.

    Args:
        all_sentence_tokens: liste de listes de tokens (une liste par phrase).
        smooth_idf: si True, ajoute 1 au dénominateur et +1 au résultat.

    Returns:
        Dictionnaire {mot: score IDF}.
    """
    n = len(all_sentence_tokens)
    df = Counter()

    for tokens in all_sentence_tokens:
        unique_tokens = set(tokens)
        for token in unique_tokens:
            df[token] += 1

    idf = {}
    for token, doc_freq in df.items():
        if smooth_idf:
            idf[token] = math.log(n / (1 + doc_freq)) + 1.0
        else:
            idf[token] = math.log(n / doc_freq)
    return idf


def tfidf_vectorize(sentences_tokens: List[List[str]], smooth_idf: bool = True) -> Tuple[np.ndarray, List[str]]:
    """
    Construit la matrice TF-IDF (phrases x vocabulaire).

    Args:
        sentences_tokens: liste de listes de tokens, une liste par phrase.
        smooth_idf: si True, utilise la formule lissée pour l'IDF.

    Returns:
        Tuple (matrice TF-IDF, vocabulaire) où :
        - matrice : array 2D de forme (n_phrases, n_vocab), dtype float64
        - vocabulaire : liste des mots dans l'ordre des colonnes
    """
    if not sentences_tokens:
        return np.zeros((0, 0), dtype=np.float64), []

    # Vocabulaire : tous les mots uniques, triés pour reproductibilité
    vocab = sorted(set(token for sent in sentences_tokens for token in sent))
    if not vocab:
        return np.zeros((len(sentences_tokens), 0), dtype=np.float64), []

    word_to_idx = {word: i for i, word in enumerate(vocab)}

    # IDF
    idf = _compute_idf(sentences_tokens, smooth_idf=smooth_idf)

    # Matrice TF-IDF
    n_sent = len(sentences_tokens)
    n_vocab = len(vocab)
    tfidf_matrix = np.zeros((n_sent, n_vocab), dtype=np.float64)

    for i, tokens in enumerate(sentences_tokens):
        if not tokens:
            continue
        tf = _compute_tf(tokens)
        sent_len = len(tokens)
        for token, freq in tf.items():
            j = word_to_idx[token]
            # TF normalisé par la longueur de la phrase
            tf_norm = freq / sent_len
            tfidf_matrix[i, j] = tf_norm * idf.get(token, 0.0)

    # Normalisation L2 de chaque ligne (phrase)
    norms = np.linalg.norm(tfidf_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # Évite division par zéro pour phrases vides
    tfidf_matrix = tfidf_matrix / norms

    return tfidf_matrix, vocab


def cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:
    """
    Calcule la matrice de similarité cosinus entre les lignes de X.

    Comme X est déjà normalisé en L2 (lignes = vecteurs unitaires),
    la similarité cosinus est simplement X @ X.T.

    Args:
        X: matrice de forme (n, d) avec lignes normalisées L2.

    Returns:
        Matrice de similarité (n, n), symétrique.
        Pour les lignes non nulles : diagonale = 1, valeurs dans [0, 1].
        Pour les lignes nulles (phrases vides) : diagonale = 0, similarités = 0.
    """
    if X.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float64)

    # Similarité cosinus = produit scalaire des vecteurs unitaires
    sim = X @ X.T

    # Clipping numérique pour stabilité
    np.clip(sim, 0.0, 1.0, out=sim)

    # Forcer la diagonale à 1 seulement pour les vecteurs non nuls
    # (pour vecteurs nuls, cosinus avec soi-même = 0 par convention)
    row_norms = np.linalg.norm(X, axis=1)
    non_zero = row_norms > 0
    for i in np.where(non_zero)[0]:
        sim[i, i] = 1.0

    return sim