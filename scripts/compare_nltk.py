"""Compare tokenizer.tokenize avec NLTK sur sentences.txt (100 phrases).

NLTK word_tokenize = sent_tokenize (punkt) + NLTKWordTokenizer. Chaque ligne du
fichier est déjà UNE phrase, donc on appelle directement NLTKWordTokenizer
(identique au résultat de word_tokenize sur une phrase unique, sans télécharger punkt).
"""
import sys
from nltk.tokenize.destructive import NLTKWordTokenizer

from summarizer.preprocessing.tokenizer import tokenize

_nltk = NLTKWordTokenizer()


def nltk_tokens(s: str) -> list[str]:
    toks = _nltk.tokenize(s)
    # NLTK convertit " en `` et '' ; on remet en " pour comparer le découpage, pas le codage
    toks = ['"' if t in ("``", "''") else t for t in toks]
    return [t.lower() for t in toks]


def main(path="data/raw/t07_sentences_100.txt"):
    sents = [l.rstrip("\n") for l in open(path, encoding="utf-8") if l.strip()]
    assert len(sents) == 100, len(sents)
    diffs = 0
    for i, s in enumerate(sents, 1):
        a, b = tokenize(s), nltk_tokens(s)
        if a != b:
            diffs += 1
            only_a = [t for t in a if t not in b]
            only_b = [t for t in b if t not in a]
            print(f"#{i:03d} {s}\n   mine : {a}\n   nltk : {b}\n   -> mine seul: {only_a} | nltk seul: {only_b}\n")
    print(f"{diffs} phrases avec écart / {len(sents)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
