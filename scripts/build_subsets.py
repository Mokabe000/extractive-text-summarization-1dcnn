"""T13 - Génère les sous-ensembles aléatoires des découpages officiels.

Lancer depuis la racine du projet :
    python scripts/build_subsets.py [--config configs/subsets.json]

Produit ``data/processed/subsets.json`` contenant les indices sélectionnés.
Les indices sont à réutiliser tels quels pour éviter de re-tirer (et donc de
risquer d'utiliser le test avant T26).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from summarizer.preprocessing.subsample import (  # noqa: E402
    DEFAULT_SEED,
    DEFAULT_SIZES,
    SPLITS,
    build_subsets,
    save_subsets,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="T13 - sous-ensembles aléatoires")
    parser.add_argument("--config", default="configs/subsets.json")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default="data/processed/subsets.json")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else config["seed"]

    official_sizes = config["official_sizes"]
    sizes = config["sizes"]

    subsets = build_subsets(official_sizes, sizes=sizes, seed=seed)
    save_subsets(subsets, args.output, seed=seed)

    print("T13 - sous-ensembles générés")
    for name in SPLITS:
        print(f"  {name:12s}: {len(subsets[name]):>7} / {official_sizes[name]}")
    print(f"  graine : {seed}")
    print(f"  sortie : {Path(args.output).resolve()}")
    print("  chevauchement entre ensembles : aucun")
    print("  (jeu de test : ne pas utiliser avant T26)")


if __name__ == "__main__":
    main()
