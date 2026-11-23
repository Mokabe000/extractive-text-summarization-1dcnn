"""T07 - Tokenisation from scratch (re uniquement).

tokenize(phrase) -> list[str]
  1. mise en minuscules
  2. découpage par expression régulière : abréviations pointées (u.s.),
     nombres (3.5, 1,000), mots avec apostrophe (don't), mots, ponctuation isolée.
"""
import re

# Ordre des alternatives = priorité (la plus spécifique d'abord).
_TOKEN_RE = re.compile(
    r"""
    (?:[^\W\d_]\.){2,}            # abréviations pointées : u.s., e.g., a.m.
  | \d+(?:[.,]\d+)*               # nombres : 42, 3.5, 1,000.50
  | \w+(?:'\w+)*                  # mots, apostrophes conservées : don't, o'clock
  | [^\w\s]                       # tout autre symbole = un token (ponctuation)
    """,
    re.VERBOSE,
)

# Apostrophes typographiques -> apostrophe ASCII (sinon "don’t" serait coupé).
_APOS = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})


def tokenize(phrase: str) -> list[str]:
    """Découpe une phrase en tokens minuscules, sans chaîne vide."""
    text = phrase.translate(_APOS).lower()
    return [t for t in _TOKEN_RE.findall(text) if t]


if __name__ == "__main__":
    print(tokenize("Don't stop, U.S. 3.5!"))
