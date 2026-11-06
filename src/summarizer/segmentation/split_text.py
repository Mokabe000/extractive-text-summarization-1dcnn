"""
T06 - Segmentation des phrases par règles (from scratch, module re uniquement).

- Fin de phrase sur « . ! ? » suivie d'une majuscule (ou d'un chiffre)
- Protection des abréviations (Mr., U.S., etc.), des initiales et des décimaux
- Découpage SANS PERTE : "".join(phrases) == texte (espaces rattachés à la
  phrase précédente), l'ordre est conservé (utile pour T24)
- NLTK Punkt n'est utilisé que pour la comparaison (compare_with_punkt)
"""
import re
from typing import Dict, List, Set, Tuple


# Jamais une fin de phrase : titres, latin
ABBR_NEVER_END = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt",
    "vs", "cf", "e.g", "i.e",
    # titres (très fréquents dans la presse)
    "sen", "rep", "gov", "gen", "col", "lt", "capt", "sgt", "cmdr",
    "adm", "maj", "pres", "hon", "rev", "supt", "det", "cpl", "msgr",
    # français
    "mme", "mlle", "mmes", "mlles", "pr", "mgr", "cdt", "gal", "cne",
    "cie", "sté", "bd", "av", "apr",
}

# Protégées seulement si un chiffre suit : « No. 5 », « Aug. 5 », « p. 12 »
ABBR_BEFORE_NUMBER = {
    "no", "nos", "fig", "figs", "eq", "eqs", "vol", "chap",
    "pp", "p", "sec", "art",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec",
    # français
    "janv", "févr", "fevr", "avr", "juill", "déc", "env", "tél",
}

# Peut terminer une phrase : on coupe dès qu'une majuscule suit
ABBR_MAYBE_END = {"etc"}

# Ambiguës : on ne coupe que si le mot suivant est un début de phrase typique
# (« the U.S. He left » coupe ; « the U.S. Congress » ne coupe pas)
ABBR_IF_STARTER = {
    "u.s", "u.s.a", "u.n", "u.k", "e.u", "d.c",
    "a.m", "p.m", "inc", "ltd", "co",
}

SENTENCE_STARTERS = {
    # anglais
    "the", "a", "an", "he", "she", "it", "they", "we", "i", "you",
    "this", "that", "these", "those", "there", "his", "her", "their",
    "our", "my", "its", "in", "on", "at", "but", "and", "or", "so",
    "yet", "however", "if", "when", "while", "as", "after", "before",
    "meanwhile", "according", "still", "since", "despite", "although",
    "because", "several", "both", "all", "each", "every", "such", "here",
    "today", "yesterday", "other", "another",
    "for", "now", "then", "also", "some", "many", "most", "no", "not",
    "one", "what", "who", "why", "how", "with", "by", "from", "during",
    # français
    "il", "elle", "ils", "elles", "le", "la", "les", "un", "une", "ce",
    "cette", "ces", "mais", "on", "nous", "je", "dans", "ensuite",
    "puis", "alors", "pour", "selon", "depuis", "lors", "après", "avant",
    "pendant", "hier", "cependant", "toutefois", "enfin", "ainsi", "donc",
    "car", "si", "quand", "lorsque", "comme", "chez", "sur", "sous",
    "avec", "sans", "par", "vers", "entre", "tout", "tous", "toute",
    "plus", "moins", "aucun", "chaque", "certains", "plusieurs", "des",
    "du", "au", "aux", "ces", "son", "sa", "ses", "leur", "leurs", "vous",
    "tu", "ceux", "celui", "celle", "voici", "voilà", "désormais",
}

# Élisions françaises en début de phrase : L'État, J'ai, C'est, D'après...
ELISION_STARTERS = {"l", "j", "c", "qu", "s", "n", "d", "m", "t"}

END_CHARS = ".!?"
CLOSERS = "\"'”’»)]}"
OPENERS = "\"'“‘«([{"
SPACES = " \u00a0\u202f"  # espace, insécable, fine insécable

WORD_PATTERN = re.compile(r"((?:[^\W\d_]\.)*[^\W\d_]+)$")  # lettres Unicode


def _abbr_before(text: str, dot_idx: int) -> str:
    """Mot/abréviation (minuscules) juste avant le point : 'U.S' -> 'u.s'."""
    start = max(0, dot_idx - 20)
    match = WORD_PATTERN.search(text[start:dot_idx])
    if not match:
        return ""
    # Le mot doit commencer à une vraie frontière : « 1700s », « Christie's »,
    # « hasn't » ne doivent pas être vus comme l'initiale « s » ou « t ».
    s = start + match.start(1)
    if s > 0 and (text[s - 1].isalnum() or text[s - 1] in "'’"):
        return ""
    return match.group(1).lower()


_DOTTED = re.compile(r"(?:[^\W\d_]\.)+[^\W\d_]")  # sigles : l.a, j.k, s.a
_NEXT_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def _skip_to_content(text: str, i: int) -> int:
    """Saute espaces, ouvrants et points de suspension (« ... Overall »)."""
    n = len(text)
    while i < n:
        c = text[i]
        if c in OPENERS or c.isspace() or c in "•©":
            i += 1
        elif text.startswith("...", i):
            i += 3
        elif c == "…":
            i += 1
        else:
            break
    return i


def _after_degree(text: str, idx: int) -> bool:
    """Vrai si la lettre en idx suit un signe de degré : « 20°C », « 80 ° C »."""
    q = idx - 1
    while q >= 0 and text[q] in SPACES:
        q -= 1
    return q >= 0 and text[q] in "°º"


def _is_starter(word: str) -> bool:
    """Vrai si le mot est un début de phrase typique (He's, L'État, D'après...)."""
    if word in SENTENCE_STARTERS:
        return True
    head, sep, _ = word.replace("’", "'").partition("'")
    return bool(sep) and (head in SENTENCE_STARTERS or head in ELISION_STARTERS)


def _first_char(text: str, i: int) -> str:
    """Premier caractère significatif à partir de i."""
    i = _skip_to_content(text, i)
    return text[i] if i < len(text) else ""


def _next_word(text: str, i: int) -> str:
    """Mot suivant (minuscules), ou '' si le suivant n'est pas un mot."""
    m = _NEXT_WORD.match(text, _skip_to_content(text, i))
    return m.group(0).lower() if m else ""


def _next_starts_sentence(text: str, i: int) -> bool:
    c = _first_char(text, i)
    return bool(c) and (c.isupper() or c.isdigit())


def _is_decimal(text: str, i: int) -> bool:
    """Vrai si le point en i est dans un nombre décimal (3.5)."""
    return (
        0 < i < len(text) - 1
        and text[i - 1].isdigit()
        and text[i + 1].isdigit()
    )


def segment_spans(text: str) -> List[Tuple[int, int]]:
    """(début, fin) de chaque phrase ; les espaces de fin sont inclus."""
    n = len(text)
    spans: List[Tuple[int, int]] = []
    start = 0
    i = 0

    while i < n:
        if text[i] not in END_CHARS:
            i += 1
            continue

        if text[i] == "." and _is_decimal(text, i):
            i += 1
            continue

        # Regrouper « ... », « ?! »
        j = i
        while j + 1 < n and text[j + 1] in END_CHARS:
            j += 1

        # Fermants collés, y compris « Tu viens ? » (espace avant »)
        k = j + 1
        p = k
        while p < n and text[p] in SPACES:
            p += 1
        if p < n and (
            text[p] == "»"
            or (p > k and text[p] in '"”' and (p + 1 >= n or text[p + 1].isspace()))
        ):
            k = p  # guillemet fermant précédé d'un espace : deal. " Netanyahu
        while k < n and text[k] in CLOSERS:
            k += 1

        # Espaces de séparation
        m = k
        while m < n and text[m].isspace():
            m += 1

        punctuation = text[i:j + 1]

        # Un double point ".." ne doit pas déclencher une frontière.
        is_double_dot = punctuation == ".."

        is_boundary = (
                not is_double_dot
                and k < m < n
                and _next_starts_sentence(text, m)
        )

        # Pas de phrase composée uniquement de points (« ... » après une coupure)
        if is_boundary and not any(ch.isalnum() for ch in text[start:i]):
            is_boundary = False

        # Ellipse précédée d'un espace (« include ... Santa Claus ») : omission
        # ou pause au milieu de la phrase, pas une fin
        if is_boundary and j > i and text[i] == "." and i > 0 and text[i - 1].isspace():
            is_boundary = False

        if is_boundary and text[j] == ".":
            abbr = _abbr_before(text, j)
            nxt = _first_char(text, m)

            if abbr in ABBR_NEVER_END:
                is_boundary = False
            elif abbr in ABBR_BEFORE_NUMBER and nxt.isdigit():
                is_boundary = False
            elif abbr in ABBR_IF_STARTER or _DOTTED.fullmatch(abbr):
                if abbr not in ABBR_IF_STARTER and text[m] in "\"“‘'":
                    is_boundary = False  # J.P. "The Big Bopper" Richardson
                else:
                    is_boundary = _is_starter(_next_word(text, m))
            elif len(abbr) == 1 and abbr.isalpha() and abbr != "i":
                # initiales : « J. Smith » ; mais « 80 ° C. » est une unité
                if not _after_degree(text, j - 1):
                    is_boundary = False
            # ABBR_MAYBE_END (etc) : frontière conservée

        if is_boundary:
            spans.append((start, m))
            start = m
            i = m
        else:
            i = k

    if start < n:
        spans.append((start, n))
    return spans

#====== methode a appeler =========
def segment_sentences(text: str) -> List[str]:
    """Phrases dans l'ordre ; "".join(...) redonne exactement le texte."""
    return [text[a:b] for a, b in segment_spans(text)]


def _end_offsets(spans: List[Tuple[int, int]], text: str) -> Set[int]:
    """Offsets de fin de phrase, espaces de fin retirés (pour comparer)."""
    return {a + len(text[a:b].rstrip()) for a, b in spans if text[a:b].strip()}


def compare_with_punkt(articles: List[str], language: str = "english",
                       extra_abbrevs=None) -> Dict:
    """
    Accord par frontière (Jaccard sur les offsets de fin de phrase).
    language : "english" ou "french" (modèle Punkt correspondant).
    extra_abbrevs : abréviations à ajouter à Punkt (attribut interne de NLTK).
    Retourne le taux global et la liste des désaccords à examiner.
    """
    import nltk
    try:
        from nltk.tokenize import PunktTokenizer
        punkt = PunktTokenizer(language)
    except ImportError:  # NLTK < 3.9
        nltk.download("punkt", quiet=True)
        punkt = nltk.data.load(f"tokenizers/punkt/{language}.pickle")
    if extra_abbrevs:
        punkt._params.abbrev_types.update(extra_abbrevs)

    inter = union = 0
    disagreements = []
    for idx, art in enumerate(articles):
        mine = _end_offsets(segment_spans(art), art)
        ref = _end_offsets(list(punkt.span_tokenize(art)), art)
        inter += len(mine & ref)
        union += len(mine | ref)
        for off in sorted(mine ^ ref):
            disagreements.append({
                "article": idx,
                "offset": off,
                "by": "mine" if off in mine else "punkt",
                "context": art[max(0, off - 40): off + 40],
            })
    return {"agreement": inter / union if union else 1.0,
            "disagreements": disagreements}


"""
def _run_tests() -> None:
    s = segment_sentences

    assert s("Mr. Smith left. He was tired.") == ["Mr. Smith left. ", "He was tired."]
    assert s("Pi is about 3.5 in this model. Next one.") == \
        ["Pi is about 3.5 in this model. ", "Next one."]
    assert s("He lives in the U.S. He left.") == ["He lives in the U.S. ", "He left."]
    assert s("Apples, pears, etc. Then we left.") == ["Apples, pears, etc. ", "Then we left."]
    assert s('He said "Stop." Then he ran.') == ['He said "Stop." ', "Then he ran."]
    assert s("Really?! Yes.") == ["Really?! ", "Yes."]

    assert len(s("He said no. She left.")) == 2
    assert len(s("See Fig. 3 for details. Then stop.")) == 2
    assert len(s("Meet at 5 p.m. Then we left.")) == 2
    assert len(s("So did I. He left.")) == 2
    assert len(s("Il demande : « Tu viens ? » Ensuite, il part.")) == 2
    assert len(s("Voir No. 5 et Fig. 3. Fin.")) == 2
    assert len(s("J. R. R. Tolkien wrote it. Fine.")) == 2
    assert len(s("Élodie part. Ça va.")) == 2

    # Cas réels issus des désaccords avec Punkt (CNN/DailyMail)
    assert len(s("Sen. Ted Cruz of Texas spoke.")) == 1
    assert len(s("Former Rep. Barney Frank spoke. Fine.")) == 2
    assert len(s("Lt. Col. Jean-Marc Menichini spoke. Fine.")) == 2
    assert len(s("He has been U.S. Secretary of State. Fine.")) == 2
    assert len(s("The U.S. Justice Department said so. Fine.")) == 2
    assert len(s("Alert the U.N. Security Council. Fine.")) == 2
    assert len(s("At 7:30 p.m. Coast Guard officials left. Fine.")) == 2
    assert len(s("As of 5 p.m. (5 a.m. ET) Saturday. Still, it rained.")) == 2
    assert len(s("It happened on Aug. 5 in Texas. Fine.")) == 2
    assert s("We did not know before. ... Overall we can say. Fine.") == \
        ["We did not know before. ", "... Overall we can say. ", "Fine."]

    assert len(s("It began in the 1700s. German historians disagree.")) == 2
    assert len(s("He hasn't. He said so.")) == 2
    assert len(s("It was sold by Christie's. It includes lines.")) == 2
    assert s('He said "That is bad. " Netanyahu said no.') == \
        ['He said "That is bad. " ', "Netanyahu said no."]
    assert len(s("Grapes cost $1.89. • Grapes by 64 cents.")) == 2
    assert len(s("See Billboard.com. ©2015 Billboard.")) == 2
    assert len(s("No. 1 on the chart. Fine.")) == 2
    assert len(s('Buddy Holly and J.P. "The Big Bopper" Richardson died. Fine.')) == 2
    assert len(s("It will also include ... Santa Claus. That sound is odd.")) == 2
    assert len(s('Do you see deer ... We have never seen it. Fine.')) == 2
    assert len(s("He was a gentleman... For me it was an honour. Fine.")) == 3
    # Français
    assert len(s("Moins 80 ° C. Des questions se posent.")) == 2
    assert len(s("Il fait 20°C. Ensuite, il pleut.")) == 2
    assert len(s("M. Dupont est arrivé. Il est reparti.")) == 2
    assert len(s("Selon Mme Martin, le prix est de 3,5 euros. Il a augmenté.")) == 2
    assert len(s("Le 5 janv. 2020, il est parti. Fin.")) == 2
    assert len(s("Il est parti le 12 févr. 2021. Puis il est revenu.")) == 2
    assert len(s("Total S.A. Il a dit non. Fin.")) == 3
    assert len(s("L'État a réagi. D'après lui, c'est faux.")) == 2
    assert len(s("Il a dit : « Non. » Puis il est parti.")) == 2
    assert len(s("La ville compte 12,5 millions d'habitants. C'est énorme.")) == 2
    assert len(s("Voir le Pr Durand, la Cie Martin, etc. Ensuite, partir.")) == 2

    assert len(s("J.K. Rowling wrote it. Fine.")) == 2
    assert len(s("The L.A. Times reported it. Fine.")) == 2
    assert len(s("She lives in L.A. Then she left.")) == 2
    assert len(s("He lives in the U.S. Meanwhile, she left.")) == 2

    demo = ("Dr. Smith travaille aux U.S. Il mesure 3.5 mètres. "
            "Il demande : « Tu viens ? » Ensuite, il part.")
    assert len(s(demo)) == 4

    for t in [demo, "", "   ", "Pas de ponctuation", "A.\nB.\n\nC.  D."]:
        assert "".join(s(t)) == t  # reconstruction exacte
    print("Tous les tests passent.")


if __name__ == "__main__":
    _run_tests()
    for n, sent in enumerate(segment_sentences(
            "Dr. Smith travaille aux U.S. Il mesure 3.5 mètres. "
            "Il demande : « Tu viens ? » Ensuite, il part."), 1):
        print(f"{n}. {sent!r}")
"""