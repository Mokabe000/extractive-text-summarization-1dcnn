"""Tests pytest du ticket T13 (sous-ensembles aléatoires)."""
import json
from pathlib import Path

import numpy as np
import pytest

from summarizer.preprocessing.subsample import (
    DEFAULT_SEED,
    DEFAULT_SIZES,
    SPLITS,
    build_subsets,
    check_disjoint,
    document_keys,
    load_subsets,
    sample_indices,
    save_subsets,
)


SPLIT_SIZES = {"train": 50_000, "validation": 5_000, "test": 5_000}


def test_default_sizes_exact():
    subsets = build_subsets(SPLIT_SIZES, seed=DEFAULT_SEED)
    assert list(subsets.keys()) == list(SPLITS)
    assert len(subsets["train"]) == DEFAULT_SIZES["train"] == 20_000
    assert len(subsets["validation"]) == DEFAULT_SIZES["validation"] == 2_000
    assert len(subsets["test"]) == DEFAULT_SIZES["test"] == 2_000


def test_custom_sizes():
    sizes = {"train": 100, "validation": 20, "test": 30}
    subsets = build_subsets(SPLIT_SIZES, sizes=sizes, seed=7)
    assert len(subsets["train"]) == 100
    assert len(subsets["validation"]) == 20
    assert len(subsets["test"]) == 30


def test_no_overlap_between_subsets():
    subsets = build_subsets(SPLIT_SIZES, seed=DEFAULT_SEED)
    keys = document_keys(subsets)
    union = set()
    for name in SPLITS:
        assert keys[name].isdisjoint(union)
        union |= keys[name]
    assert len(union) == sum(len(v) for v in subsets.values())


def test_no_duplicate_within_subset():
    subsets = build_subsets(SPLIT_SIZES, seed=DEFAULT_SEED)
    for name in SPLITS:
        assert len(set(subsets[name].tolist())) == len(subsets[name])


def test_indices_sorted_and_in_range():
    subsets = build_subsets(SPLIT_SIZES, seed=DEFAULT_SEED)
    for name in SPLITS:
        idx = subsets[name]
        assert np.array_equal(idx, np.sort(idx))
        assert idx.size == 0 or (idx.min() >= 0 and idx.max() < SPLIT_SIZES[name])


def test_determinism_same_seed():
    a = build_subsets(SPLIT_SIZES, seed=42)
    b = build_subsets(SPLIT_SIZES, seed=42)
    for name in SPLITS:
        np.testing.assert_array_equal(a[name], b[name])


def test_different_seed_changes_subset():
    a = build_subsets(SPLIT_SIZES, seed=1)
    b = build_subsets(SPLIT_SIZES, seed=2)
    assert any(
        not np.array_equal(a[name], b[name]) for name in SPLITS
    )


def test_sample_indices_no_replacement():
    rng = np.random.default_rng(0)
    idx = sample_indices(100, 20, rng)
    assert len(idx) == 20
    assert len(set(idx.tolist())) == 20
    assert np.array_equal(idx, np.sort(idx))


def test_request_too_many_raises():
    with pytest.raises(ValueError):
        build_subsets(SPLIT_SIZES, sizes={"train": 100_000})


def test_negative_size_raises():
    with pytest.raises(ValueError):
        build_subsets(SPLIT_SIZES, sizes={"train": -1})


def test_missing_split_raises():
    with pytest.raises(ValueError):
        build_subsets({"train": 10, "validation": 10})


def test_unknown_split_raises():
    with pytest.raises(ValueError):
        build_subsets({"train": 10, "validation": 10, "test": 10, "extra": 10})


def test_check_disjoint_detects_overlap():
    subsets = {"train": np.array([1, 2, 3]), "validation": np.array([2, 4])}
    with pytest.raises(ValueError):
        check_disjoint(subsets)


def test_save_load_roundtrip(tmp_path: Path):
    subsets = build_subsets(SPLIT_SIZES, seed=DEFAULT_SEED)
    out = tmp_path / "subsets.json"
    save_subsets(subsets, out, seed=DEFAULT_SEED)
    loaded = load_subsets(out)
    for name in SPLITS:
        np.testing.assert_array_equal(loaded[name], subsets[name])

    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["seed"] == DEFAULT_SEED
    assert raw["sizes"]["train"] == DEFAULT_SIZES["train"]


def test_save_creates_parent_dir(tmp_path: Path):
    subsets = build_subsets(SPLIT_SIZES, seed=1)
    out = tmp_path / "nested" / "dir" / "subsets.json"
    save_subsets(subsets, out)
    assert out.is_file()


