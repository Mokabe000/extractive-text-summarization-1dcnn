import numpy as np
from src.summarizer.model.sentence_encoder import KimSentenceEncoder


def test_shape_document():
    enc = KimSentenceEncoder(500)
    doc = np.random.default_rng(0).integers(1, 500, (30, 40))
    assert enc.forward(doc).shape == (30, 300)  # 30 phrases, un seul appel


def test_padding_invariance():
    enc = KimSentenceEncoder(500)
    s = np.random.default_rng(0).integers(1, 500, (1, 12))
    padded = np.concatenate([s, np.zeros((1, 9), dtype=int)], axis=1)
    assert np.allclose(enc.forward(s), enc.forward(padded))


def test_gradient_check():
    enc = KimSentenceEncoder(20, embedding_dim=4, num_filters=3, seed=1)
    X = np.array([[3, 5, 7, 2, 0, 0],
                  [1, 4, 6, 8, 9, 2]])
    R = np.random.default_rng(2).normal(size=(2, 9))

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
            P[i] = old + eps; lp = loss()
            P[i] = old - eps; lm = loss()
            P[i] = old
            num = (lp - lm) / (2 * eps)
            assert abs(num - G[i]) < 1e-5, (name, i, num, G[i])
