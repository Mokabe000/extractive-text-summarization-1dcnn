"""Tests unitaires pour le module batching (T21)."""

import numpy as np
import pytest
from src.summarizer.features.batching import iterate_minibatches, MinibatchIterator


class TestIterateMinibatches:
    """Tests pour la fonction iterate_minibatches."""

    def test_each_index_appears_once_per_epoch(self):
        """Chaque indice 0..n-1 apparaît exactement une fois par époque."""
        n_docs = 100
        batch_size = 16
        rng = np.random.default_rng(42)

        batches = list(iterate_minibatches(n_docs, batch_size, rng, shuffle=True))
        all_indices = np.concatenate(batches)

        # Vérifier que tous les indices sont présents exactement une fois
        assert len(all_indices) == n_docs
        assert np.array_equal(np.sort(all_indices), np.arange(n_docs))

    def test_each_index_appears_once_no_shuffle(self):
        """Sans mélange, les indices sont dans l'ordre."""
        n_docs = 50
        batch_size = 10
        rng = np.random.default_rng(42)

        batches = list(iterate_minibatches(n_docs, batch_size, rng, shuffle=False))
        all_indices = np.concatenate(batches)

        assert np.array_equal(all_indices, np.arange(n_docs))

    def test_order_differs_between_epochs(self):
        """L'ordre diffère entre deux époques consécutives (avec graine fixée)."""
        n_docs = 100
        batch_size = 16

        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)

        batches1 = list(iterate_minibatches(n_docs, batch_size, rng1, shuffle=True))
        batches2 = list(iterate_minibatches(n_docs, batch_size, rng2, shuffle=True))

        indices1 = np.concatenate(batches1)
        indices2 = np.concatenate(batches2)

        # Avec la même graine, les deux époques sont identiques
        # Mais avec des générateurs différents (même graine), ils le sont aussi
        # Le test demande que l'ordre change d'une époque à l'autre
        # => il faut utiliser le MÊME générateur pour deux époques successives
        rng = np.random.default_rng(42)
        batches_epoch1 = list(iterate_minibatches(n_docs, batch_size, rng, shuffle=True))
        batches_epoch2 = list(iterate_minibatches(n_docs, batch_size, rng, shuffle=True))

        indices1 = np.concatenate(batches_epoch1)
        indices2 = np.concatenate(batches_epoch2)

        # Les deux époques doivent être différentes (le rng a avancé)
        assert not np.array_equal(indices1, indices2), "L'ordre devrait changer entre époques"

    def test_same_seed_same_order(self):
        """Même graine => mêmes ordres (reproductibilité)."""
        n_docs = 50
        batch_size = 10

        rng1 = np.random.default_rng(123)
        batches1 = list(iterate_minibatches(n_docs, batch_size, rng1, shuffle=True))

        rng2 = np.random.default_rng(123)
        batches2 = list(iterate_minibatches(n_docs, batch_size, rng2, shuffle=True))

        for b1, b2 in zip(batches1, batches2):
            assert np.array_equal(b1, b2)

    def test_batch_size_bounds_valid(self):
        """batch_size dans [8, 32] est accepté."""
        rng = np.random.default_rng(0)
        for bs in [8, 16, 24, 32]:
            batches = list(iterate_minibatches(100, bs, rng))
            assert all(len(b) <= bs for b in batches)

    def test_batch_size_bounds_invalid_low(self):
        """batch_size < 8 lève ValueError (si n_docs >= 8)."""
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="batch_size doit être entre 8 et 32"):
            list(iterate_minibatches(100, 4, rng))

    def test_batch_size_bounds_invalid_high(self):
        """batch_size > 32 lève ValueError (si n_docs >= 8)."""
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="batch_size doit être entre 8 et 32"):
            list(iterate_minibatches(100, 64, rng))

    def test_n_docs_less_than_8_single_batch(self):
        """Si n_docs < 8, un seul lot est créé quelle que soit batch_size."""
        rng = np.random.default_rng(0)
        batches = list(iterate_minibatches(5, 100, rng))  # batch_size > 32 mais n_docs < 8
        assert len(batches) == 1
        assert len(batches[0]) == 5

    def test_last_batch_can_be_smaller(self):
        """Le dernier lot peut être plus petit que batch_size."""
        n_docs = 100
        batch_size = 30
        rng = np.random.default_rng(0)

        batches = list(iterate_minibatches(n_docs, batch_size, rng, shuffle=False))
        assert len(batches) == 4  # 30 + 30 + 30 + 10
        assert len(batches[-1]) == 10

    def test_minibatch_iterator_reusable(self):
        """MinibatchIterator peut être réutilisé pour plusieurs époques."""
        n_docs = 20
        batch_size = 8
        rng = np.random.default_rng(42)

        iterator = MinibatchIterator(n_docs, batch_size, rng, shuffle=True)

        # Première époque
        epoch1 = list(iterator)
        # Deuxième époque
        epoch2 = list(iterator)

        # Les deux époques doivent contenir tous les indices
        assert np.array_equal(np.sort(np.concatenate(epoch1)), np.arange(n_docs))
        assert np.array_equal(np.sort(np.concatenate(epoch2)), np.arange(n_docs))

        # Et être différentes (le rng a avancé)
        assert not np.array_equal(np.concatenate(epoch1), np.concatenate(epoch2))

    def test_minibatch_iterator_same_seed_reproducible(self):
        """MinibatchIterator avec même graine donne mêmes résultats."""
        n_docs = 20
        batch_size = 8

        rng1 = np.random.default_rng(999)
        it1 = MinibatchIterator(n_docs, batch_size, rng1, shuffle=True)
        epoch1 = list(it1)

        rng2 = np.random.default_rng(999)
        it2 = MinibatchIterator(n_docs, batch_size, rng2, shuffle=True)
        epoch2 = list(it2)

        for b1, b2 in zip(epoch1, epoch2):
            assert np.array_equal(b1, b2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])