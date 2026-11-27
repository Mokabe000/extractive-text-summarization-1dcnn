import numpy as np
from src.summarizer.model.sentence_encoder import KimSentenceEncoder


def test_shape_document():
    enc = KimSentenceEncoder(500)
    doc = np.random.default_rng(0).integers(1, 500, (30, 40))
    assert enc.forward(doc).shape == (30, 300)  # 30 phrases, un seul appel


def test_shape_single_sentence():
    enc = KimSentenceEncoder(500, num_filters=50, filter_sizes=(2, 3))
    sent = np.random.default_rng(0).integers(1, 500, (1, 20))
    out = enc.forward(sent)
    assert out.shape == (1, 100)  # 2 * 50


def test_padding_invariance():
    enc = KimSentenceEncoder(500)
    s = np.random.default_rng(0).integers(1, 500, (1, 12))
    padded = np.concatenate([s, np.zeros((1, 9), dtype=int)], axis=1)
    out1 = enc.forward(s)
    out2 = enc.forward(padded)
    assert np.allclose(out1, out2)


def test_padding_invariance_with_mask():
    enc = KimSentenceEncoder(500)
    s = np.random.default_rng(0).integers(1, 500, (1, 12))
    padded = np.concatenate([s, np.zeros((1, 9), dtype=int)], axis=1)
    mask = np.ones_like(padded, dtype=bool)
    mask[0, 12:] = False
    out1 = enc.forward(s)
    out2 = enc.forward(padded, mask=mask)
    assert np.allclose(out1, out2)


def test_gradient_check():
    enc = KimSentenceEncoder(20, embedding_dim=4, num_filters=3, seed=1)
    X = np.array([[3, 5, 7, 2, 0, 0],
                  [1, 4, 6, 8, 9, 2]])
    R = np.random.default_rng(2).normal(size=(2, 9)).astype(np.float64)

    def loss():
        return np.sum(enc.forward(X) * R)

    enc.forward(X)
    g = enc.backward(R)

    params = [("emb", enc.emb, g["emb"])]
    for fs in enc.filter_sizes:
        params += [("W", enc.W[fs], g["W"][fs]),
                   ("b", enc.b[fs], g["b"][fs])]

    eps = 1e-6
    for name, P, G in params:
        for i in np.ndindex(P.shape):
            old = P[i]
            P[i] = old + eps
            lp = loss()
            P[i] = old - eps
            lm = loss()
            P[i] = old
            num = (lp - lm) / (2 * eps)
            assert abs(num - G[i]) < 1e-4, (name, i, num, G[i])


def test_short_sentence_smaller_than_filter():
    """Phrase plus courte que la plus grande taille de filtre."""
    enc = KimSentenceEncoder(100, filter_sizes=(2, 3, 4), num_filters=10, seed=0)
    X = np.array([[5, 7]])  # longueur 2 < filtre 4
    out = enc.forward(X)
    # Filtres 2 et 3 produisent quelque chose, filtre 4 produit des zéros
    assert out.shape == (1, 30)
    assert not np.allclose(out, 0)  # au moins un filtre fonctionne


def test_gradient_check_small():
    """Test de gradient sur très petites dimensions pour rapidité."""
    enc = KimSentenceEncoder(10, embedding_dim=3, num_filters=2, filter_sizes=(1, 2), seed=42)
    X = np.array([[1, 2, 3, 0, 0],
                  [4, 5, 0, 0, 0]])
    R = np.random.default_rng(1).normal(size=(2, 4)).astype(np.float64)

    def loss():
        return float(np.sum(enc.forward(X) * R))

    enc.forward(X)
    g = enc.backward(R)

    params = [("emb", enc.emb, g["emb"])]
    for fs in enc.filter_sizes:
        params += [("W", enc.W[fs], g["W"][fs]),
                   ("b", enc.b[fs], g["b"][fs])]

    eps = 1e-6
    max_rel_err = 0.0
    for name, P, G in params:
        for i in np.ndindex(P.shape):
            old = P[i]
            P[i] = old + eps
            lp = loss()
            P[i] = old - eps
            lm = loss()
            P[i] = old
            num = (lp - lm) / (2 * eps)
            if abs(G[i]) > 1e-10:
                rel_err = abs(num - G[i]) / abs(G[i])
                max_rel_err = max(max_rel_err, rel_err)
            else:
                assert abs(num) < 1e-4, (name, i, num, G[i])
    print(f"Max relative error: {max_rel_err}")
    assert max_rel_err < 1e-4


if __name__ == "__main__":
    test_shape_document()
    print("OK test_shape_document")
    test_shape_single_sentence()
    print("OK test_shape_single_sentence")
    test_padding_invariance()
    print("OK test_padding_invariance")
    test_padding_invariance_with_mask()
    print("OK test_padding_invariance_with_mask")
    test_short_sentence_smaller_than_filter()
    print("OK test_short_sentence_smaller_than_filter")
    test_gradient_check()
    print("OK test_gradient_check")
    test_gradient_check_small()
    print("OK test_gradient_check_small")
    print("\nAll tests passed!")