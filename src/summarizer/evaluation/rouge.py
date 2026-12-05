import re
from collections import Counter

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def tokenize(text):
    """Texte -> liste de mots en minuscules."""
    return _NON_ALNUM.sub(" ", text.lower()).split()


def _as_tokens(x):
    """Accepte une chaîne ou une liste de jetons déjà prête."""
    return tokenize(x) if isinstance(x, str) else list(x)


def _prf(overlap, n_cand, n_ref):
    precision = overlap / n_cand if n_cand else 0.0
    recall = overlap / n_ref if n_ref else 0.0
    denom = precision + recall
    f1 = 2 * precision * recall / denom if denom > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def ngram_counts(tokens, n):
    """Effectif de chaque n-gramme (tuple de n mots)."""
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def rouge_n(candidate, reference, n=1):
    """ROUGE-N : recouvrement des n-grammes (effectifs tronqués par min)."""
    cand = ngram_counts(_as_tokens(candidate), n)
    ref = ngram_counts(_as_tokens(reference), n)
    overlap = sum(min(c, ref[g]) for g, c in cand.items())
    return _prf(overlap, sum(cand.values()), sum(ref.values()))


def lcs_length(a, b):
    """Longueur de la plus longue sous-séquence commune (prog. dynamique).

    L[i][j] = L[i-1][j-1] + 1            si a[i-1] == b[j-1]
            = max(L[i-1][j], L[i][j-1])  sinon
    On ne garde que deux lignes : mémoire O(len(b)).
    """
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0]
        for j, y in enumerate(b, start=1):
            if x == y:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[j - 1]))
        prev = curr
    return prev[-1]


def rouge_l(candidate, reference):
    """ROUGE-L : P = LCS/|candidat|, R = LCS/|référence|, F1 = 2PR/(P+R)."""
    cand = _as_tokens(candidate)
    ref = _as_tokens(reference)
    return _prf(lcs_length(cand, ref), len(cand), len(ref))


def rouge_scores(candidate, reference):
    """Les trois scores usuels d'un coup (utile pour T12 et T26)."""
    return {
        "rouge1": rouge_n(candidate, reference, 1),
        "rouge2": rouge_n(candidate, reference, 2),
        "rougeL": rouge_l(candidate, reference),
    }