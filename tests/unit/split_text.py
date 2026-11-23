"""
T06 - Validation de la segmentation : comparaison avec Punkt, contrôles, rapport.

Lancer depuis la racine du projet :
    python -m tests.unit.compare_with_punkt

Produit dans reports/ :
    - disagreements.json   : tous les désaccords (avec contexte)
    - disagreements.csv    : même chose, ouvrable dans un tableur
    - top_causes.txt       : mots les plus fréquents autour des désaccords
    - manual_sample.txt    : 50 articles segmentés, à vérifier à la main
    - summary.md           : résumé à coller dans le ticket

N.B: tsy ni-pusheko reo fa raha mila de hanfidra @ media
"""
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import nltk

# --- À ADAPTER à ton arborescence ---------------------------------------
from src.summarizer.preprocessing.cleaner import clean
from src.summarizer.segmentation.split_text import (
    compare_with_punkt,
    segment_sentences,
    segment_spans,
)

LANG = "french"                     # "english" ou "french"
RAW_DIR = Path("data/raw_en") if LANG == "english" else Path("data/raw_fr")
REPORT_DIR = Path("reports") if LANG == "english" else Path("reports_fr")
N_ARTICLES = 200
N_MANUAL = 50
SEED = 0
THRESHOLD = 0.90
# -------------------------------------------------------------------------


def load_articles() -> list[str]:
    paths = sorted(RAW_DIR.glob("article_*.txt"))[:N_ARTICLES]
    if not paths:
        raise FileNotFoundError(f"Aucun article_*.txt dans {RAW_DIR.resolve()}")
    return [clean(p.read_text(encoding="utf-8")) for p in paths]


def check_reconstruction(articles: list[str]) -> None:
    """Critère 3 : aucun caractère perdu, ordre conservé, spans contigus."""
    for idx, art in enumerate(articles):
        sents = segment_sentences(art)
        assert "".join(sents) == art, f"Reconstruction inexacte (article {idx})"
        spans = segment_spans(art)
        if art:
            assert spans[0][0] == 0 and spans[-1][1] == len(art), f"Bornes (article {idx})"
            assert all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1)), \
                f"Spans non contigus (article {idx})"
    print(f"Reconstruction exacte et ordre conservé : OK ({len(articles)} articles)")


def enrich(disagreements: list[dict]) -> list[dict]:
    """Ajoute le mot avant et le mot après la frontière contestée."""
    for x in disagreements:
        ctx = x["context"]
        cut = min(x["offset"], 40)           # position de l'offset dans le contexte
        before, after = ctx[:cut], ctx[cut:]
        toks_b = re.findall(r"\S+", before)
        toks_a = re.findall(r"\S+", after)
        x["word_before"] = toks_b[-1] if toks_b else ""
        x["word_after"] = toks_a[0] if toks_a else ""
    return disagreements


def save_disagreements(d: list[dict]) -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "disagreements.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(REPORT_DIR / "disagreements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["article", "offset", "by", "word_before", "word_after",
                    "context", "cause (à remplir)", "decision (à remplir)"])
        for x in d:
            w.writerow([x["article"], x["offset"], x["by"], x["word_before"],
                        x["word_after"], x["context"].replace("\n", " "), "", ""])

    # Mots les plus fréquents : repère les abréviations à ajouter
    mine = Counter(x["word_before"].lower() for x in d if x["by"] == "mine")
    punkt = Counter(x["word_before"].lower() for x in d if x["by"] == "punkt")
    lines = ["== Je coupe, Punkt non (mot avant la coupure) =="]
    lines += [f"{c:4}  {w}" for w, c in mine.most_common(30)]
    lines += ["", "== Punkt coupe, pas moi (mot avant la coupure) =="]
    lines += [f"{c:4}  {w}" for w, c in punkt.most_common(30)]
    (REPORT_DIR / "top_causes.txt").write_text("\n".join(lines), encoding="utf-8")


def save_manual_sample(articles: list[str]) -> list[int]:
    random.seed(SEED)
    picked = random.sample(range(len(articles)), min(N_MANUAL, len(articles)))
    out = []
    for idx in picked:
        out.append(f"\n=== Article {idx} ===")
        for n, s in enumerate(segment_sentences(articles[idx]), 1):
            out.append(f"{n:2}. {s.strip()}")
    (REPORT_DIR / "manual_sample.txt").write_text("\n".join(out), encoding="utf-8")
    return picked


def save_summary(n_articles: int, agreement: float, d: list[dict]) -> None:
    by = Counter(x["by"] for x in d)
    status = "ATTEINT" if agreement >= THRESHOLD else "NON ATTEINT"
    md = f"""# T06 - Segmentation des phrases : résultats

- Articles comparés : {n_articles}
- Version NLTK : {nltk.__version__}
- Métrique : accord par frontière (Jaccard sur les offsets de fin de phrase,
  espaces de fin ignorés)
- **Accord avec Punkt : {agreement:.1%}** (seuil {THRESHOLD:.0%} : {status})
- Désaccords : {len(d)} (je coupe seulement : {by.get('mine', 0)} ;
  Punkt coupe seulement : {by.get('punkt', 0)})
- Reconstruction exacte et ordre conservé : vérifiés sur tous les articles

## Désaccords par cause (à compléter à la main)

| Cause | Nombre | Exemple | Décision |
|-------|--------|---------|----------|
|       |        |         |          |

## Vérification manuelle ({N_MANUAL} articles)

Voir reports/manual_sample.txt. Phrases correctes / total : _à compléter_.

## Limites connues

- clean() supprime les retours à la ligne : titres et légendes sans
  ponctuation restent collés à la phrase suivante.
- « U.S. » en fin de phrase suivi d'une majuscule : ambiguïté irréductible.
- Règles et comparaison prévues pour l'anglais.
"""
    (REPORT_DIR / "summary.md").write_text(md, encoding="utf-8")


def main() -> None:
    nltk.download("punkt_tab", quiet=True)

    articles = load_articles()
    check_reconstruction(articles)

    result = compare_with_punkt(articles, language=LANG)
    agreement = result["agreement"]
    d = enrich(result["disagreements"])

    REPORT_DIR.mkdir(exist_ok=True)
    save_disagreements(d)
    save_manual_sample(articles)
    save_summary(len(articles), agreement, d)

    by = Counter(x["by"] for x in d)
    print(f"Accord avec Punkt : {agreement:.1%} sur {len(articles)} articles "
          f"(seuil {THRESHOLD:.0%})")
    print(f"Désaccords : {len(d)} -> {dict(by)}")
    print(f"Rapports écrits dans {REPORT_DIR.resolve()}")
    print("\nExemples de désaccords :")
    for x in d[:20]:
        ctx = x["context"].replace("\n", "\\n")
        print(f"[art {x['article']:3}] {x['by']:5} | ...{ctx}...")

    assert agreement >= THRESHOLD, "Accord sous le seuil du ticket"


if __name__ == "__main__":
    main()