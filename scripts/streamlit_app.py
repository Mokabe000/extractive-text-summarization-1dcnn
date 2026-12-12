"""T30 - Interface utilisateur Streamlit pour le résumé extractif.

Lancement :
    streamlit run scripts/streamlit_app.py

Fonctionnalités :
- Zone de saisie de texte brut
- Bouton « Résumer »
- Curseur pour k (1 à 5 phrases)
- Phrases retenues surlignées dans le texte d'origine
- Exemple prêt à l'emploi pour la soutenance
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

# Ajouter src au path pour importer les modules du projet
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from summarizer.preprocessing.cleaner import clean
from summarizer.segmentation.split_text import segment_sentences
from summarizer.preprocessing.tokenizer import tokenize
from summarizer.features.encoder import encode
from summarizer.selection.selector import extract_summary
from summarizer.model.summarizer_cnn import SummarizerCNN, create_model_from_config
from summarizer.utils.checkpoint import load_model, save_model

# ---------------------------------------------------------------------------
# Configuration de la page
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Résumé Extractif 1D-CNN",
    layout="wide",
)

st.title("Résumé Extractif de Texte (1D-CNN)")
st.markdown(
    "Saisissez un article, choisissez le nombre de phrases à extraire, "
    "et cliquez sur **Résumer**. Les phrases sélectionnées sont surlignées dans le texte original."
)

# ---------------------------------------------------------------------------
# État de session : modèle, vocabulaire, config
# ---------------------------------------------------------------------------
if "summarizer" not in st.session_state:
    st.session_state.summarizer = None
    st.session_state.vocab = None
    st.session_state.config = None
    st.session_state.model_loaded = False


def _build_default_vocab() -> dict[str, int]:
    """Construit un vocabulaire minimal à partir d'exemples de texte."""
    vocab = {"<PAD>": 0, "<UNK>": 1}
    example_texts = [
        "The city council approved a new budget on Tuesday evening.",
        "Scientists have discovered a new species of frog in the mountains of Peru.",
        "The company announced record profits for the third quarter in a row.",
        "A heavy storm hit the coast of Portugal late on Friday night.",
        "The national football team won its opening match of the tournament.",
    ]
    for text in example_texts:
        for sent in segment_sentences(clean(text)):
            for w in tokenize(sent):
                if w not in vocab:
                    vocab[w] = len(vocab)
    return vocab


def _load_or_create_model():
    """Charge un modèle sauvegardé (T27) s'il existe, sinon en crée un par défaut."""
    weights_dir = ROOT / "experiments" / "runs" / "best_model"
    if weights_dir.exists() and (weights_dir / "weights.npz").exists():
        try:
            model, vocab, config = load_model(weights_dir)
            return model, vocab, config, True
        except Exception:
            pass

    # Modèle par défaut (poids aléatoires, seed fixé pour reproductibilité)
    vocab = _build_default_vocab()
    config = {
        "vocab_size": len(vocab),
        "max_sentences": 30,
        "max_words_per_sentence": 50,
        "embedding_dim": 64,
        "sentence_filters": 32,
        "sentence_filter_sizes": [1, 2, 3],
        "context_filters": 32,
        "context_filter_sizes": [2, 3, 4],
        "context_output_dim": 96,
        "dense_hidden": 64,
        "dropout_rate": 0.0,
        "pad_id": 0,
        "seed": 42,
    }
    model = create_model_from_config(config)
    return model, vocab, config, False


@st.cache_resource(show_spinner="Chargement du modèle...")
def _get_model():
    return _load_or_create_model()


# ---------------------------------------------------------------------------
# Sidebar : options et exemple
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Options")
    k = st.slider("Nombre de phrases (k)", min_value=1, max_value=5, value=3, step=1)

    st.divider()
    st.header("Exemple prêt à l'emploi")
    example_btn = st.button("Charger un exemple", use_container_width=True)

    st.divider()
    st.header("Modèle")
    model_loaded = st.session_state.get("model_loaded", False)
    if model_loaded:
        st.success("Modèle chargé depuis le disque (T27)")
    else:
        st.info("Modèle par défaut (poids aléatoires, seed=42)")

    save_btn = st.button("Sauvegarder le modèle (T27)", use_container_width=True)
    if save_btn:
        model, vocab, config, _ = _get_model()
        save_dir = ROOT / "experiments" / "runs" / "best_model"
        save_model(model, vocab, config, save_dir)
        st.session_state.model_loaded = True
        st.success(f"Modèle sauvegardé dans {save_dir}")

    st.divider()
    st.caption("Pipeline : nettoyage (T05) → segmentation (T06) → tokenisation (T07) → encodage (T09) → modèle CNN (T20) → sélection top-k/MMR (T24)")


# ---------------------------------------------------------------------------
# Texte d'exemple
# ---------------------------------------------------------------------------
EXAMPLE_TEXT = (
    "Considérée comme l'une des compagnies aériennes des plus dynamiques en Afrique, la SAA est empêtrée dans d'énormes problèmes financiers. "
    "L'annonce a été faite dimanche par le ministère des entreprises publiques à un moment où la quasi-totalité de la flotte est clouée au sol du fait de la fermeture de l'espace aérien dans plusieurs pays. "
    "Selon les analystes, South African Airways (SAA), devenue un gouffre financier, est vue comme un symbole de la mauvaise gestion des entreprises publiques sud-africaines ces dernières années. "
    "Le mois dernier, le gouvernement a refusé de verser à la compagnie une énième aide d'urgence de 10 milliards de rands, soit environ 325 milliards de francs CFA. "
    "Ce refus notent les analystes a condamné la compagnie aérienne nationale sud-africaine à une mort programmée. "
    "La pandémie du Covid-19 aura été fatale à la compagnie qui emploie 5 200 salariés, avec l'arrêt de la quasi-totalité du trafic aérien mondial. "
    "L'Afrique du Sud déploie 70 000 soldats pour faire respecter le confinement. "
    "Le confinement prolongé en Afrique du Sud. "
    "La disparition de South African Airways va marquer la fin d'une histoire presque centenaire de ce fleuron de l'économie sud-africaine créée en 1934 et qui était considérée comme une fierté nationale. "
    "Selon le ministère des entreprises publiques, les bases de la nouvelle compagnie sont déjà posées. "
    "Il révèle d'ores et déjà que les parties prenantes se sont mises d'accord sur une vision et une stratégie à long terme en vue de la création d'une nouvelle compagnie aérienne plus dynamique et performante que la SAA."
)

if example_btn:
    st.session_state["input_text"] = EXAMPLE_TEXT

input_text = st.text_area(
    "Collez votre article ici :",
    value=st.session_state.get("input_text", ""),
    height=250,
    placeholder="Ex: An international team of astronomers has discovered...",
)

# ---------------------------------------------------------------------------
# Bouton Resumer
# ---------------------------------------------------------------------------
col1, col2 = st.columns([1, 5])
with col1:
    summarize_btn = st.button("Résumer", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Traitement
# ---------------------------------------------------------------------------
if summarize_btn:
    if not input_text or not input_text.strip():
        st.warning("Veuillez saisir un texte avant de cliquer sur Résumer.")
    else:
        model, vocab, config, _ = _get_model()
        pad_id = vocab.get("<PAD>", 0)
        unk_id = vocab.get("<UNK>", 1)

        # Nettoyage + segmentation (T05 + T06)
        sentences = segment_sentences(clean(input_text))
        if not sentences:
            st.error("Aucune phrase détectée dans le texte.")
            st.stop()

        sentences = sentences[: config["max_sentences"]]
        n = len(sentences)

        # Tokenisation + encodage (T07 + T09)
        tokenized = [tokenize(s) for s in sentences]
        doc_indices = [
            [vocab.get(w, unk_id) for w in sent] for sent in tokenized
        ]
        matrix, sentence_mask = encode(
            doc_indices,
            max_sentences=config["max_sentences"],
            max_words_per_sentence=config["max_words_per_sentence"],
            pad_index=pad_id,
            vocab_size=config["vocab_size"],
        )

        # Forward du modèle (T20) -> scores par phrase
        scores = model.forward(matrix, mask=sentence_mask.astype(bool), training=False)
        scores = np.asarray(scores, dtype=float).reshape(-1)[:n]

        # Vecteurs de contexte pour MMR (optionnel)
        ctx = model._cache.get("ctx_vectors", None)
        vectors = None
        if ctx is not None:
            if ctx.ndim == 3:
                ctx = ctx[0]
            vectors = ctx[:n]

        # Sélection top-k / MMR (T24)
        selected = extract_summary(
            sentences=sentences,
            scores=scores,
            sentence_mask=sentence_mask.astype(int).reshape(-1)[:n],
            sentence_vectors=vectors,
            k=k,
            min_words=5,
        )

        # -------------------------------------------------------------------
        # Affichage du résumé
        # -------------------------------------------------------------------
        st.subheader("Résumé extractif")
        if selected:
            summary_text = " ".join(selected)
            st.success(summary_text)
        else:
            st.info("Aucune phrase sélectionnée.")

        # -------------------------------------------------------------------
        # Texte original avec surbrillance des phrases retenues
        # -------------------------------------------------------------------
        st.subheader("Texte original (phrases retenues surlignées)")

        selected_set = set(selected)
        highlighted_parts = []
        for s in sentences:
            if s in selected_set:
                highlighted_parts.append(
                    f"<mark style='background-color: #fff3b0; padding: 2px 4px; border-radius: 3px;'>{s}</mark>"
                )
            else:
                highlighted_parts.append(s)

        highlighted_html = " ".join(highlighted_parts)
        st.markdown(highlighted_html, unsafe_allow_html=True)

        # -------------------------------------------------------------------
        # Détails : scores par phrase
        # -------------------------------------------------------------------
        with st.expander("📊 Scores par phrase (détail technique)"):
            for i, (s, sc) in enumerate(zip(sentences, scores)):
                marque = "✅" if s in selected_set else "⬜"
                st.write(f"{marque} **Phrase {i+1}** (score: {sc:.4f}): {s[:120]}...")

else:
    st.info("Saisissez un texte et cliquez sur **Résumer** pour générer un résumé extractif.")

# ---------------------------------------------------------------------------
# Pied de page
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Projet de résumé extractif 1D-CNN — T30 : interface utilisateur Streamlit. "
    "Le même prétraitement qu'à l'entraînement est appliqué (nettoyage, segmentation, tokenisation, encodage)."
)
