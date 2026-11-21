"""
Tests du ticket T09 (encode / decode).
Lancer :  pytest test_encode.py -s      ou      python test_encode.py
"""
import time
import numpy as np

from src.summarizer.features.encoder import build_vocab, encode, decode, PAD_INDEX
from src.summarizer.preprocessing.tokenizer import tokenize
from src.summarizer.segmentation.split_text import segment_sentences  # adapter si besoin

PARAGRAPHE = (
    "La Guerre fratricide entre Salva Kiir et Riek Machar a sérieusement plombé l'économie du Soudan du Sud incapable d'honorer certains engagements internationaux Juba a accumulé trois ans d'arriérés de paiement qui s'élèvent à 9 millions de dollars. Ainsi donc, le Souda du Sud, ne pourra plus participer aux activités de l'Union Africaine. Juba a été suspendu par l'UA en raison d'arriérés de paiement. Des arriérés estimés à un peu moins de 5 milliards de FCFA. Toutefois, le pays de Salva Kiir reste toujours membre de l'Union Africaine mais ne peut plus participer aux réunions tant qu'il n'aura pas régularisé sa situation financière. Un porte-parole du ministère sud soudanais des affaires étrangères a indiqué que « des efforts étaient en cours pour régulariser la situation. Le ministère dit-il, coordonne avec celui des Finances pour résoudre ce problème avec l'Union africaine ainsi qu'avec d'autres organisations. » Un nouveau groupe rebelle au Soudan du Sud Rapport accablant de l'ONU sur le Soudan du Sud En octobre dernier, le Soudan du sud a failli être suspendu par la Communauté Economique de l'Afrique de l'Est à cause d'une dette frôlant les 30 millions de dollars. Le pays a dû verser une avance de 3 millions, expliquant ne pas avoir reçu des aides promises par plusieurs de ses partenaires. Selon des experts, la corruption, la mauvaise gestion, le financement de la guerre et la baisse des revenus pétroliers expliquent les raison qui font que le Soudan du Sud n'arrive à honorer ses engagements internationaux."
)


def _prepare(texte):
    """texte -> (phrases tokenisées, vocab, inv_vocab, document encodé en indices)."""
    tokens = [tokenize(s) for s in segment_sentences(texte)]
    vocab = build_vocab([tokens])
    inv_vocab = {i: w for w, i in vocab.items()}
    document = [[vocab[w] for w in sent] for sent in tokens]
    return tokens, vocab, inv_vocab, document


# ---------- Critère 1 : forme (30, 50) et masque cohérent ----------
def test_forme_et_masque():
    tokens, vocab, _, document = _prepare(PARAGRAPHE)
    matrix, mask = encode(document, 30, 50, vocab_size=len(vocab))
    assert matrix.shape == (30, 50)
    assert mask.shape == (30,)
    assert mask.sum() == min(len(tokens), 30)
    # les vraies phrases sont en tête, le remplissage à la fin
    n = int(mask.sum())
    assert mask[:n].all() and not mask[n:].any()
    # les lignes de remplissage sont entièrement à 0
    assert (matrix[n:] == PAD_INDEX).all()


def test_masque_toutes_formes_de_document():
    for doc in ([], [[]], [[], []], [[5]], [[5, 6], [], [7]]):
        matrix, mask = encode(doc, 30, 50)
        assert matrix.shape == (30, 50)
        assert mask.sum() == len([s for s in doc if s])


# ---------- Critère 2 : indices < taille du vocabulaire ----------
def test_indices_dans_le_vocabulaire():
    _, vocab, _, document = _prepare(PARAGRAPHE)
    matrix, _ = encode(document, 30, 50, vocab_size=len(vocab))
    assert matrix.max() < len(vocab)
    assert matrix.min() >= 0


def test_indice_hors_vocabulaire_detecte():
    try:
        encode([[1, 2, 999]], 5, 5, vocab_size=10)
    except AssertionError:
        return
    raise AssertionError("l'indice 999 aurait dû être refusé")


# ---------- Troncature et remplissage ----------
def test_troncature_des_mots():
    matrix, _ = encode([list(range(1, 101))], 3, 10)
    assert matrix[0].tolist() == list(range(1, 11))


def test_troncature_des_phrases():
    doc = [[i + 1] for i in range(10)]
    matrix, mask = encode(doc, 4, 3)
    assert mask.sum() == 4
    assert matrix[:, 0].tolist() == [1, 2, 3, 4]


def test_remplissage_des_mots():
    matrix, _ = encode([[5, 6, 7]], 2, 6)
    assert matrix[0].tolist() == [5, 6, 7, 0, 0, 0]


# ---------- Critère 3 : décodage ----------
def test_aller_retour_document_court():
    inv_vocab = {0: "<PAD>", 1: "<UNK>", 3: "a", 4: "b", 5: "c", 7: "d", 9: "e"}
    short = [[5, 7, 9], [3, 4]]
    matrix, mask = encode(short, 30, 50)
    assert decode(matrix, mask, inv_vocab) == [[inv_vocab[w] for w in s] for s in short]


def test_aller_retour_vrai_paragraphe():
    for S, L in [(15, 30), (30, 50), (5, 12)]:
        tokens, vocab, inv_vocab, document = _prepare(PARAGRAPHE)
        matrix, mask = encode(document, S, L, vocab_size=len(vocab))
        attendu = [s[:L] for s in tokens][:S]
        assert decode(matrix, mask, inv_vocab) == attendu


# ---------- Critère 4 : temps pour 1 000 documents ----------
def test_temps_1000_documents():
    rng = np.random.default_rng(0)
    vocab_size = 5000
    docs = [
        [rng.integers(2, vocab_size, size=rng.integers(3, 70)).tolist()
         for _ in range(rng.integers(5, 40))]
        for _ in range(1000)
    ]
    durees = []
    for _ in range(5):  # moyenne de 5 essais
        t = time.perf_counter()
        for d in docs:
            encode(d, 30, 50, vocab_size=vocab_size)
        durees.append(time.perf_counter() - t)
    moyenne = sum(durees) / len(durees)
    print(f"\n[T09] Encodage de 1 000 documents : {moyenne:.4f} s (moyenne de 5 essais)")
    assert moyenne < 5.0


# ---------- Lancement sans pytest ----------
if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    for nom, fonction in tests:
        fonction()
        print(f"OK  {nom}")
    print(f"\n{len(tests)} tests passés.")