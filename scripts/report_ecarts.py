"""Génère report_ecarts_nltk.md : écarts tokenize() vs NLTK sur sentences.txt, classés par cause."""
import re
from collections import OrderedDict

from compare_nltk import nltk_tokens
from summarizer.preprocessing.tokenizer import tokenize

CATS = OrderedDict([
    ("contractions",
     "NLTK (convention Penn Treebank) sépare les contractions : do|n't, it|'s, we|'re, ca|n't, wo|n't, gon|na. "
     "Ici on les GARDE entières (don't, it's), comme l'exige le ticket."),
    ("apostrophe_typographique",
     "NLTK ne reconnaît pas l'apostrophe courbe ’ (don|’|t). Ici elle est normalisée en ' avant découpage, "
     "donc don’t -> don't."),
    ("mots_composes_tirets",
     "NLTK garde d'un bloc les mots liés par - ou / (dog-eat-dog, co-operation, 3-page, a/b). Ici - et / sont de la "
     "ponctuation, donc isolés : dog - eat - dog. Choix du ticket (ponctuation séparée)."),
    ("nombres_composes",
     "NLTK garde d'un bloc les nombres avec séparateur : 12/05/2024, 2:30, 3:1, 555-1234, 20-30, 88/100. "
     "Ici seuls . et , entre chiffres sont gardés (3.5, 1,000) ; / : - sont de la ponctuation."),
    ("nombre_colle_suffixe",
     "NLTK garde un nombre collé à son suffixe (200m, 21st, 1990s, 4b). Ici le nombre est un token et le suffixe un "
     "autre (200 | m), car \\d+ et \\w+ sont deux alternatives distinctes."),
    ("signes_colles_nombre",
     "NLTK garde un signe collé au nombre (-5, £20, €30). Ici le signe est un token séparé (- | 5, £ | 20), "
     "cohérent avec « ponctuation séparée » (NLTK sépare aussi $ : $ | 200)."),
    ("abreviations_point_final",
     "NLTK garde le point des abréviations connues (mr., prof., st., pp., mon.-fri.) et d'un mot suivi d'un point en "
     "milieu de chaîne (said.). Ici le point est toujours un token séparé, sauf abréviation multi-lettres "
     "pointée (u.s., p.m.)."),
    ("ellipse_et_tirets_doubles",
     "NLTK regroupe ... et -- en un token. Ici chaque caractère de ponctuation est un token (. . . ; - -)."),
    ("url_email",
     "NLTK garde john.doe, example.com, //example.com/page, id=5 d'un bloc. Ici les points, /, =, ? sont séparés."),
    ("autre",
     "Écart non classé (à examiner)."),
])


def classify(s, mine, ref):
    only_m = [t for t in mine if t not in ref]
    only_r = [t for t in ref if t not in mine]
    cats = []
    if "’" in s:
        cats.append("apostrophe_typographique")
    elif any(re.fullmatch(r"'(s|re|ve|ll|d|m|n)|n't|ca|wo|gon|na|ta|wan|got|can|not", t) for t in only_r) \
            or any(re.search(r"\w'\w", t) for t in only_m):
        cats.append("contractions")
    if re.search(r"https?:|@", s) or any(re.search(r"[a-z]\.[a-z]{2,}", x) for x in only_r):
        cats.append("url_email")
    if any(re.fullmatch(r"\d+(?:[/:\-]\d+)+", t) for t in only_r):
        cats.append("nombres_composes")
    if any(re.search(r"[a-z][-/][a-z]|\d-[a-z]", t) for t in only_r):
        cats.append("mots_composes_tirets")
    if any(re.fullmatch(r"\d+(?:\.\d+)?[a-z]+|\d+'\d+", t) for t in only_r):
        cats.append("nombre_colle_suffixe")
    if any(re.fullmatch(r"[-£€]\d+(?:\.\d+)?", t) for t in only_r):
        cats.append("signes_colles_nombre")
    if any(re.fullmatch(r"[a-z]+\.(?:-[a-z]+\.)?", t) for t in only_r):
        cats.append("abreviations_point_final")
    if any(t in ("...", "--") for t in only_r):
        cats.append("ellipse_et_tirets_doubles")
    return cats or ["autre"]


def main():
    sents = [l.rstrip("\n") for l in open("data/raw/t07_sentences_100.txt", encoding="utf-8") if l.strip()]
    rows, counts = [], {c: 0 for c in CATS}
    for i, s in enumerate(sents, 1):
        a, b = tokenize(s), nltk_tokens(s)
        if a != b:
            cats = classify(s, a, b)
            for c in cats:
                counts[c] += 1
            rows.append((i, s, a, b, cats))
    out = ["# T07 - Écarts tokenize() vs NLTK (100 phrases)\n",
           f"Phrases identiques : {len(sents) - len(rows)}/100 ; phrases avec écart : {len(rows)}/100.\n",
           "NLTK = `NLTKWordTokenizer` (le tokenizer interne de `word_tokenize`), appliqué en minuscules, "
           "avec `` et '' ramenés à \" . Les données `punkt` n'étant pas téléchargeables ici, on n'utilise pas "
           "`sent_tokenize` : chaque ligne est déjà une phrase unique, donc le résultat est identique à `word_tokenize`.\n",
           "## Causes des écarts\n",
           "| Cause | Phrases | Explication |", "|---|---|---|"]
    for c, expl in CATS.items():
        if counts[c]:
            out.append(f"| {c} | {counts[c]} | {expl} |")
    out.append("\nUne phrase peut cumuler plusieurs causes.\n")
    out.append("## Détail phrase par phrase\n")
    for i, s, a, b, cats in rows:
        out.append(f"**#{i:03d}** `{s}`  \n- mine : `{a}`  \n- nltk : `{b}`  \n- cause : {', '.join(cats)}\n")
    open("docs/report/T07_ecarts_nltk.md", "w", encoding="utf-8").write("\n".join(out))
    print({c: n for c, n in counts.items() if n}, len(rows))


if __name__ == "__main__":
    main()
