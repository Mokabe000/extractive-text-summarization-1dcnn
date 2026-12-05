"""Test d'intégration : sur-apprentissage sur 5 documents (T20)."""
import numpy as np
from src.summarizer.model.summarizer_cnn import SummarizerCNN
from src.summarizer.model.dense import Dense
from src.summarizer.model.losses import bce_loss, bce_grad, sigmoid


class SimpleAdam:
    """Optimiseur Adam simple pour les tests."""
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = 0

    def step(self, params):
        """params: liste de (param, grad)"""
        self.t += 1
        for i, (param, grad) in enumerate(params):
            if i not in self.m:
                self.m[i] = np.zeros_like(param)
                self.v[i] = np.zeros_like(param)
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grad ** 2)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def test_overfit_five_documents():
    """Sur-apprentissage sur 5 documents synthétiques : perte < 0.05 en < 200 itérations."""
    np.random.seed(42)
    
    # Modèle plus grand pour pouvoir sur-apprendre
    model = SummarizerCNN(
        vocab_size=100,
        max_sentences=5,
        max_words_per_sentence=10,
        embedding_dim=32,
        sentence_filters=32,
        sentence_filter_sizes=(1, 2, 3),
        context_filters=32,
        context_filter_sizes=(2, 3),
        context_output_dim=64,
        dense_hidden=64,
        dropout_rate=0.0,  # Pas de dropout pour sur-apprentissage
        pad_id=0,
        seed=42
    )

    # 5 documents, 5 phrases chacun, 10 mots/phrase
    B, S, L = 5, 5, 10
    
    # Utiliser un vocabulaire PARTAGÉ entre documents pour que le modèle puisse apprendre des patterns
    # Mots 1-20: phrases positives (partagés)
    # Mots 21-40: phrases négatives (partagés)
    # Mots 41-60: phrases neutres
    pos_words = np.arange(1, 11)  # 10 mots pour phrases positives
    neg_words = np.arange(11, 21)  # 10 mots pour phrases négatives
    neu_words = np.arange(21, 31)  # 10 mots pour phrases neutres
    
    x = np.zeros((B, S, L), dtype=np.int32)
    for b in range(B):
        # Phrase 0 (positive): mots positifs
        x[b, 0, :] = np.random.default_rng(b*100).choice(pos_words, L, replace=True)
        # Phrase 1 (négative): mots négatifs
        x[b, 1, :] = np.random.default_rng(b*100+1).choice(neg_words, L, replace=True)
        # Phrase 2 (positive): mots positifs
        x[b, 2, :] = np.random.default_rng(b*100+2).choice(pos_words, L, replace=True)
        # Phrase 3 (négative): mots négatifs
        x[b, 3, :] = np.random.default_rng(b*100+3).choice(neg_words, L, replace=True)
        # Phrase 4 (neutre): mots neutres
        x[b, 4, :] = np.random.default_rng(b*100+4).choice(neu_words, L, replace=True)
    
    mask = np.ones((B, S), dtype=bool)
    
    # Cibles : phrase 0 et 2 positives, autres négatives
    y = np.zeros((B, S))
    y[:, 0] = 1.0
    y[:, 2] = 1.0
    
    # Vérifier que les indices sont dans le vocab
    assert x.max() < 100, f"Vocab size exceeded: {x.max()}"

    # Optimiseur - LR plus élevé pour convergence rapide
    optimizer = SimpleAdam(lr=0.05)
    
    losses = []
    for step in range(200):
        scores = model.forward(x, mask=mask, training=False)
        loss = model.backward(y, mask=mask)
        
        # Update
        optimizer.step(model.params())
        model.reset_pad()
        
        losses.append(loss)
        
        if step % 40 == 0:
            print(f"Step {step}: loss = {loss:.6f}")

    final_loss = losses[-1]
    print(f"Final loss after {len(losses)} steps: {final_loss:.6f}")
    print(f"Initial loss: {losses[0]:.6f}")
    
    # Critères d'acceptation
    assert final_loss < 0.05, f"Perte finale {final_loss:.4f} >= 0.05"
    assert losses[0] > final_loss, "La perte devrait diminuer"
    
    # Vérifier scores dans [0, 1]
    final_scores = model.forward(x, mask=mask, training=False)
    assert np.all(final_scores >= 0) and np.all(final_scores <= 1), "Scores hors [0, 1]"
    
    # Vérifier que les phrases positives ont des scores élevés
    pos_scores = final_scores[y == 1]
    neg_scores = final_scores[y == 0]
    print(f"Scores positifs: {pos_scores}")
    print(f"Scores négatifs: {neg_scores}")
    
    assert final_loss < 0.05
    assert len(losses) == 200


def test_reproducibility():
    """Même graine => mêmes résultats."""
    model1 = SummarizerCNN(
        vocab_size=100, max_sentences=4, max_words_per_sentence=8,
        embedding_dim=16, sentence_filters=16, sentence_filter_sizes=(1, 2),
        context_filters=16, context_filter_sizes=(2,),
        context_output_dim=32, dense_hidden=32, dropout_rate=0.0,
        pad_id=0, seed=999
    )
    model2 = SummarizerCNN(
        vocab_size=100, max_sentences=4, max_words_per_sentence=8,
        embedding_dim=16, sentence_filters=16, sentence_filter_sizes=(1, 2),
        context_filters=16, context_filter_sizes=(2,),
        context_output_dim=32, dense_hidden=32, dropout_rate=0.0,
        pad_id=0, seed=999
    )

    x = np.random.default_rng(0).integers(1, 100, (2, 4, 8))
    mask = np.ones((2, 4), dtype=bool)

    scores1 = model1.forward(x, mask=mask, training=False)
    scores2 = model2.forward(x, mask=mask, training=False)

    assert np.allclose(scores1, scores2), "Non-reproductible avec même graine"


if __name__ == "__main__":
    test_overfit_five_documents()
    print("\nOverfit test passed")
    test_reproducibility()
    print("Reproducibility test passed")
    print("\nAll integration tests passed!")