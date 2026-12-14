import re

_RE_DATELINE = re.compile(
    r"^\s*(?:[A-Z][A-Za-z .,'’-]{0,40}\s)?\(CNN\)\s*[-–—]*\s*(?=\S|$)",
    re.IGNORECASE,
)
_RE_BYLINE = re.compile(r"^\s*By\s+[^\n,.]{1,60},\s*CNN\s*[-–—.:]*\s*", re.IGNORECASE)
_RE_DASH = re.compile(r"[–—]")
_RE_OPEN_Q = re.compile(r"«\s*")
_RE_CLOSE_Q = re.compile(r"\s*»")
_RE_DQUOTE = re.compile(r"[“”„]")
_RE_SQUOTE = re.compile(r"[‘’‚]")
_RE_SPACES = re.compile(r"\s+")


def clean(text: str) -> str:
    # 1. En-têtes/signatures, éventuellement répétés, jusqu'à stabilité
    prev = None
    while prev != text:
        prev = text
        text = _RE_BYLINE.sub("", text)
        text = _RE_DATELINE.sub("", text)

    # 2. Tirets typographiques -> tiret simple
    text = _RE_DASH.sub("-", text)

    # 3. Guillemets et apostrophes
    text = _RE_OPEN_Q.sub('"', text)
    text = _RE_CLOSE_Q.sub('"', text)
    text = _RE_DQUOTE.sub('"', text)
    text = _RE_SQUOTE.sub("'", text)

    # 4. Espaces multiples -> un seul
    text = _RE_SPACES.sub(" ", text)

    return text.strip()