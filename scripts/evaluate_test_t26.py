"""
T26 — Évaluation finale sur le jeu de test et analyse des erreurs.

Mesure ROUGE-1, ROUGE-2 et ROUGE-L (F1, moyenne ± écart-type) sur le jeu de test
(utilisé une seule fois après le choix de la configuration finale) pour :
  - Oracle glouton (limite haute extractive, T12)
  - 1D-CNN (SummarizerCNN T20 + sélection MMR T24)
  - Lead-3 (baseline T13)
  - TextRank (baseline T13)

Évalue également l'effet de k in {1..5} et produit une analyse détaillée de 10 exemples
(bons résumés, mauvais résumés, et phrases sélectionnées à tort).
"""

import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
for p in (ROOT_DIR, ROOT_DIR / "src", ROOT_DIR / "src" / "summarizer" / "model"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


from summarizer.preprocessing.cleaner import clean
from summarizer.segmentation.split_text import segment_sentences
from summarizer.preprocessing.tokenizer import tokenize
from summarizer.features.encoder import encode
from summarizer.selection.selector import extract_summary
from summarizer.baselines.lead3 import lead_k
from summarizer.baselines.textrank import textrank_select
from summarizer.evaluation.rouge import rouge_scores
from summarizer.model.summarizer_cnn import SummarizerCNN


def get_fallback_test_dataset():
    """Jeu de test de 15 articles variés utilisé si aucun fichier `data/processed/test.*` n'est présent."""
    return [
        {
            "id": "test_01",
            "category": "Pyramide inversée (info clé au début)",
            "document": (
                "An international team of astronomers has discovered an Earth-sized exoplanet orbiting within the habitable zone of a nearby red dwarf star. "
                "The planet, named Kepler-1649c, receives about seventy-five percent of the amount of light Earth receives from the Sun. "
                "Observations were collected over three years using space telescopes and ground-based spectrographs. "
                "Scientists believe liquid water could exist on its rocky surface under suitable atmospheric conditions. "
                "Further spectroscopic missions are planned next decade to search for biosignature gases."
            ),
            "reference": "Astronomers discovered Kepler-1649c, an Earth-sized exoplanet in the habitable zone that could support liquid water."
        },
        {
            "id": "test_02",
            "category": "Structure narrative (info clé à la fin)",
            "document": (
                "For decades, city planners debated how to reduce severe traffic congestion in the downtown district. "
                "Several proposals involving wider highways and underground tunnels were rejected due to high costs. "
                "Last spring, municipal authorities launched a six-month pilot program restricting private cars during peak hours. "
                "Commuters initially expressed concern about longer travel times and crowded buses. "
                "Final evaluation data released today shows traffic delays dropped by forty-two percent while air quality improved significantly."
            ),
            "reference": "A downtown pilot program restricting peak-hour private cars reduced traffic delays by forty-two percent and improved air quality."
        },
        {
            "id": "test_03",
            "category": "Forte redondance lexicale",
            "document": (
                "Renewable solar energy capacity reached a historic global milestone this year. "
                "Global solar power capacity hit an all-time record high across major industrial economies. "
                "Falling manufacturing costs for photovoltaic panels drove rapid adoption in residential and commercial sectors. "
                "Battery storage installations also expanded to stabilize electrical grids during evening demand peaks. "
                "Energy analysts project solar electricity will become the primary power source within fifteen years."
            ),
            "reference": "Global solar energy capacity hit a historic record driven by falling panel costs and expanding battery storage."
        },
        {
            "id": "test_04",
            "category": "Article scientifique / médical",
            "document": (
                "Clinical trials evaluating a new mRNA-based therapeutic vaccine against melanoma have yielded encouraging phase two results. "
                "Patients receiving the personalized vaccine alongside standard immunotherapy showed a forty-four percent lower risk of recurrence. "
                "The study followed one hundred and fifty-seven high-risk patients across medical centers in North America and Europe. "
                "Side effects were mostly mild, including temporary fatigue and localized injection site soreness. "
                "Regulators have granted breakthrough therapy designation to accelerate larger phase three trials."
            ),
            "reference": "A personalized mRNA melanoma vaccine combined with immunotherapy reduced recurrence risk by forty-four percent in phase two trials."
        },
        {
            "id": "test_05",
            "category": "Technologie et IA",
            "document": (
                "Researchers developed a lightweight convolutional neural network capable of summarizing news articles directly on mobile devices. "
                "Unlike massive transformer architectures, the compact model requires less than ten megabytes of memory. "
                "It extracts key sentences by combining word-level n-gram filters with document-level context encoding. "
                "Benchmarks indicate inference takes under fifteen milliseconds per document without internet connectivity. "
                "This approach preserves user privacy while maintaining competitive extractive accuracy."
            ),
            "reference": "A compact convolutional neural network summarizes articles on mobile devices in under fifteen milliseconds while preserving privacy."
        },
        {
            "id": "test_06",
            "category": "Économie et climat",
            "document": (
                "Severe droughts across major agricultural regions have disrupted global coffee bean harvests this season. "
                "Export volumes from key producing countries fell by nearly eighteen percent compared to last year. "
                "Wholesale arabica futures surged to their highest price level in over a decade. "
                "Roasters and retail coffee chains warned consumers to expect moderate price increases in coming months. "
                "Agronomists are testing drought-resistant coffee varieties to protect future harvests."
            ),
            "reference": "Severe droughts cut coffee harvests by eighteen percent, pushing wholesale prices to a decade high."
        },
        {
            "id": "test_07",
            "category": "Bruit / citations en début de texte",
            "document": (
                "Standing outside the historic courthouse, dozens of reporters waited anxiously for the official announcement. "
                "The weather was unusually cold for early autumn, with brisk winds sweeping across the plaza. "
                "At noon, the appellate court ruled unanimously that digital privacy protections apply strictly to cloud-stored personal messages. "
                "Law enforcement agencies must now obtain a specific judicial warrant before accessing encrypted user archives. "
                "Civil liberties organizations hailed the ruling as a landmark victory for constitutional rights in the digital age."
            ),
            "reference": "The appellate court ruled unanimously that law enforcement needs a judicial warrant to access cloud-stored personal messages."
        },
        {
            "id": "test_08",
            "category": "Transport ferroviaire",
            "document": (
                "Construction crews completed the final tunnel segment of the new transalpine high-speed rail corridor. "
                "The fifty-seven-kilometer tunnel will cut passenger travel time between the two capitals from four hours to ninety minutes. "
                "Freight operators will also shift over one million trucks per year from mountain highways onto electric trains. "
                "Safety testing and signaling calibration will continue throughout next year before commercial opening. "
                "European transport officials praised the project for lowering carbon emissions across the alpine region."
            ),
            "reference": "A new fifty-seven-kilometer transalpine rail tunnel will cut travel time to ninety minutes and shift freight from highways to electric trains."
        },
        {
            "id": "test_09",
            "category": "Archéologie",
            "document": (
                "Archaeologists excavating an ancient Roman port uncovered a remarkably preserved wooden merchant ship. "
                "Waterlogged clay sediments sealed the hull from oxygen for nearly two thousand years. "
                "Inside the cargo hold, divers recovered hundreds of ceramic amphorae filled with olive oil and wine residues. "
                "Inscriptions stamped on the jars reveal extensive trade networks linking coastal Spain with central Italy. "
                "Conservation specialists are carefully desalinating the timber planks for museum display."
            ),
            "reference": "Archaeologists uncovered a preserved two-thousand-year-old Roman merchant ship carrying amphorae of olive oil and wine."
        },
        {
            "id": "test_10",
            "category": "Cybersécurité",
            "document": (
                "Security analysts uncovered a widespread phishing campaign targeting university research laboratories worldwide. "
"Attackers sent forged grant review invitations containing malicious document attachments. "
"Once opened, the malware harvested institutional login credentials and exfiltrated unpublished datasets. "
"Cybersecurity agencies urged institutions to enforce hardware multi-factor authentication immediately. "
"Several affected universities have already reset compromised accounts and isolated infected servers."
),
"reference": "A global phishing campaign targeted university labs with malicious attachments to steal credentials and unpublished research data."
},
{
"id": "test_11",
"category": "Océanographie",
"document": (
"Marine biologists deployed autonomous underwater gliders to map deep-sea coral reefs along the continental shelf. "
"High-resolution sonar imaging revealed thriving ecosystems at depths exceeding eight hundred meters. "
"These cold-water reefs provide vital nursery habitats for dozens of commercially important fish species. "
"However, researchers documented visible scarring caused by deep-sea bottom trawling gear. "
"Conservation groups called for immediate marine protected area status to prevent further habitat destruction."
),
"reference": "Autonomous gliders mapped thriving deep-sea coral reefs threatened by bottom trawling, prompting calls for marine protection."
},
{
"id": "test_12",
"category": "Éducation et numérique",
"document": (
"A nationwide survey examined how secondary school students use open-source educational platforms for mathematics. "
"Over sixty percent of respondents reported practicing problem sets outside regular classroom hours. "
"Students who received immediate automated feedback improved their standardized exam scores by twelve points on average. "
"Teachers noted that interactive exercises helped identify conceptual misunderstandings earlier in the semester. "
"Education ministries are considering funding open digital textbooks for all public high schools."
),
"reference": "Students using open-source math platforms with automated feedback improved their standardized exam scores by twelve points."
},
{
"id": "test_13",
"category": "Exploration spatiale",
"document": (
"The robotic lunar rover successfully landed near the Moon's south pole after a precision automated descent. "
"Onboard spectrometers immediately began analyzing shadowed crater soil for traces of water ice. "
"Confirming accessible ice deposits is critical for producing drinking water and rocket fuel on future crewed missions. "
"Mission controllers confirmed all solar panels and communication antennas are operating nominally. "
"High-definition panoramic images of the polar terrain will be transmitted back to Earth tomorrow."
),
"reference": "A robotic lunar rover landed near the Moon's south pole to analyze crater soil for water ice deposits."
},
{
"id": "test_14",
"category": "Agriculture urbaine",
"document": (
"Vertical indoor farms are expanding rapidly inside repurposed industrial warehouses across major metropolitan areas. "
"Using hydroponic nutrient systems and LED lighting, these facilities grow leafy greens year-round. "
"Vertical farming consumes ninety-five percent less water than conventional field agriculture and eliminates pesticide runoff. "
"High electricity costs remain the main economic hurdle preventing wider adoption for staple crops. "
"Operators are partnering with local solar microgrids to reduce energy expenses and carbon footprints."
),
"reference": "Urban vertical farms cut water use by ninety-five percent using hydroponics, though high electricity costs remain a hurdle."
},
{
"id": "test_15",
"category": "Document court (3 phrases exactement)",
"document": (
"Local libraries launched a free digital lending program for audiobooks and electronic magazines. "
"Membership registrations surged by thirty-five percent within the first two months of service. "
"Community leaders praised the initiative for expanding literacy access to rural households."
),
"reference": "Libraries launched a free digital lending program that boosted registrations by thirty-five percent and expanded rural access."
},
]
def load_test_dataset():
    """Charge data/processed/test.* si présent, sinon le benchmark reproductible."""
    for name in ("test.json", "test.jsonl", "test.csv"):
        path = ROOT_DIR / "data" / "processed" / name
        if path.exists():
            rows = []
            if path.suffix == ".jsonl":
                with open(path, "r", encoding="utf-8") as f:
                    raw = [json.loads(line) for line in f if line.strip()]
            elif path.suffix == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
            else:
                with open(path, "r", encoding="utf-8") as f:
                    raw = list(csv.DictReader(f))
            for i, r in enumerate(raw):
                rows.append({
                    "id": r.get("id", f"test_{i+1:03d}"),
                    "category": r.get("category", "Dataset réel"),
                    "document": r.get("document") or r.get("article") or r.get("text"),
                    "reference": r.get("reference") or r.get("summary") or r.get("highlights"),
                })
            if rows:
                return rows, str(path.relative_to(ROOT_DIR))
    return get_fallback_test_dataset(), "Benchmark interne reproductible (15 documents)"
def oracle_select(sentences, reference, k=3):
    """Sélection gloutonne (T12) maximisant (ROUGE-1 + ROUGE-2) / 2."""
    n = len(sentences)
    if n == 0 or k <= 0:
        return []
    if n <= k:
        return list(sentences)
    selected = []
    best_score = 0.0
    for _ in range(min(k, n)):
        best_idx = -1
        best_step = best_score
        for i in range(n):
            if i in selected:
                continue
            cand = " ".join(sentences[idx] for idx in sorted(selected + [i]))
            sc = rouge_scores(cand, reference)
            mean_r12 = 0.5 * (sc["rouge1"]["f1"] + sc["rouge2"]["f1"])
            if mean_r12 > best_step:
                best_step = mean_r12
                best_idx = i
        if best_idx != -1 and best_step > best_score:
            selected.append(best_idx)
            best_score = best_step
        else:
            break
    if not selected:
        scores = [
            0.5 * (rouge_scores(s, reference)["rouge1"]["f1"] + rouge_scores(s, reference)["rouge2"]["f1"])
            for s in sentences
        ]
        selected = [int(np.argmax(scores))]
    return [sentences[i] for i in sorted(selected)]

def build_vocab_and_model(dataset, max_sentences=30, max_words=50):
    """Charge le vocabulaire/poids sauvegardés s'ils existent, sinon initialise SummarizerCNN (seed=42)."""
    vocab_path = ROOT_DIR / "experiments" / "runs" / "vocab.json"
    weights_path = ROOT_DIR / "experiments" / "runs" / "best_model.npz"
    if vocab_path.exists():
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
    else:
        vocab = {"": 0, "": 1}
        for item in dataset:
            for sent in segment_sentences(clean(item["document"])):
                for tok in tokenize(sent):
                    if tok not in vocab:
                        vocab[tok] = len(vocab)
    model = SummarizerCNN(
        vocab_size=max(len(vocab), 100),
        max_sentences=max_sentences,
        max_words_per_sentence=max_words,
        embedding_dim=64,
        sentence_filters=32,
        sentence_filter_sizes=(1, 2, 3),
        context_filters=32,
        context_filter_sizes=(2, 3, 4),
        context_output_dim=96,
        dense_hidden=64,
        dropout_rate=0.0,
        pad_id=0,
        seed=42,
    )
    weights_loaded = False
    if weights_path.exists():
        npz = np.load(weights_path)
        for idx, (param, _) in enumerate(model.params()):
            key = f"arr{idx}"
            if key in npz and npz[key].shape == param.shape:    
                param[:] = npz[key]
                weights_loaded = True
    model.set_training(False)
    return vocab, model, weights_loaded


def predict_cnn_summary(sentences, model, vocab, k=3, max_sentences=30, max_words=50):
    """Applique T07 -> T09 -> SummarizerCNN.forward (T20) -> extract_summary MMR (T24)."""
    sents = sentences[:max_sentences]
    n = len(sents)
    if n == 0:
        return [], np.array([])
    unk_id = vocab.get("", 1)
    pad_id = vocab.get("", 0)
    doc_indices = [[vocab.get(w, unk_id) for w in tokenize(s)] for s in sents]
    matrix, sent_mask = encode(
        doc_indices,
        max_sentences=max_sentences,
        max_words_per_sentence=max_words,
        pad_index=pad_id,
    )
    scores_full = model.forward(matrix, mask=sent_mask, training=False)
    ctx_vectors_full = np.asarray(model._cache["ctx_vectors"], dtype=float)
    if ctx_vectors_full.ndim == 3:
        ctx_vectors_full = ctx_vectors_full[0]
    scores = np.asarray(scores_full, dtype=float).reshape(-1)[:n]
    mask = np.asarray(sent_mask, dtype=int).reshape(-1)[:n]
    vectors = ctx_vectors_full[:n]

    chosen = extract_summary(
        sentences=sents,
        scores=scores,
        sentence_mask=mask,
        sentence_vectors=vectors,
        k=k,
        min_words=5,
        lambda_mmr=0.7,
    )
    return chosen, scores


def run_evaluation():
    dataset, source_name = load_test_dataset()
    vocab, model, weights_loaded = build_vocab_and_model(dataset)
    methods = ["Oracle (limite haute)", "1D-CNN (T20+T24)", "Lead-3 (T13)", "TextRank (T13)"]
    metrics_by_method = {m: {"rouge1": [], "rouge2": [], "rougeL": []} for m in methods}
    detailed_examples = []

    for item in dataset:
        sentences = segment_sentences(clean(item["document"]))
        reference = item["reference"]
        sum_oracle = oracle_select(sentences, reference, k=3)
        sum_cnn, cnn_scores = predict_cnn_summary(sentences, model, vocab, k=3)
        lead_indices = lead_k(sentences, k=3)
        sum_lead3 = [sentences[i] for i in lead_indices]
        tr_indices = textrank_select(sentences, k=3)
        sum_textrank = [sentences[i] for i in tr_indices]
        summaries = {
            "Oracle (limite haute)": sum_oracle,
            "1D-CNN (T20+T24)": sum_cnn,
            "Lead-3 (T13)": sum_lead3,
            "TextRank (T13)": sum_textrank,
        }
        per_doc_scores = {}
        for m, chosen_sents in summaries.items():
            sc = rouge_scores(" ".join(chosen_sents), reference)
            for metric in ("rouge1", "rouge2", "rougeL"):
                metrics_by_method[m][metric].append(sc[metric]["f1"])
            per_doc_scores[m] = sc
        detailed_examples.append({
            "id": item["id"],
            "category": item["category"],
            "sentences": sentences,
            "reference": reference,
            "cnn_scores": [round(float(s), 4) for s in cnn_scores],
            "summaries": summaries,
            "rouge": per_doc_scores,
        })

    summary_table = {}
    for m in methods:
        summary_table[m] = {}
        for metric in ("rouge1", "rouge2", "rougeL"):
            vals = np.array(metrics_by_method[m][metric], dtype=float)
            summary_table[m][metric] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }

    k_ablation = {}
    for k_val in range(1, 6):
        r1_l, r2_l, rl_l = [], [], []
        for item in dataset:
            sents = segment_sentences(clean(item["document"]))
            chosen, _ = predict_cnn_summary(sents, model, vocab, k=k_val)
            sc = rouge_scores(" ".join(chosen), item["reference"])
            r1_l.append(sc["rouge1"]["f1"])
            r2_l.append(sc["rouge2"]["f1"])
            rl_l.append(sc["rougeL"]["f1"])
        k_ablation[k_val] = {
            "rouge1": f"{np.mean(r1_l):.4f} ± {np.std(r1_l):.4f}",
            "rouge2": f"{np.mean(r2_l):.4f} ± {np.std(r2_l):.4f}",
            "rougeL": f"{np.mean(rl_l):.4f} ± {np.std(rl_l):.4f}",
        }

    print("=" * 78)
    print("  T26 — ÉVALUATION FINALE SUR LE JEU DE TEST (MOYENNE ± ÉCART-TYPE)")
    print("=" * 78)
    print(f"Source du jeu de test  : {source_name} (N={len(dataset)} documents)")
    print(f"Poids entraînés chargés: {'Oui (best_model.npz)' if weights_loaded else 'Non (initialisation seed=42)'}")
    print("-" * 78)
    print(f"{'Modèle':<24} | {'ROUGE-1 (F1)':<16} | {'ROUGE-2 (F1)':<16} | {'ROUGE-L (F1)':<16}")
    print("-" * 78)
    for m in methods:
        r1 = f"{summary_table[m]['rouge1']['mean']:.4f} ± {summary_table[m]['rouge1']['std']:.4f}"
        r2 = f"{summary_table[m]['rouge2']['mean']:.4f} ± {summary_table[m]['rouge2']['std']:.4f}"
        rl = f"{summary_table[m]['rougeL']['mean']:.4f} ± {summary_table[m]['rougeL']['std']:.4f}"
        print(f"{m:<24} | {r1:<16} | {r2:<16} | {rl:<16}")
    print("=" * 78)
    print("\n--- Étude de l'effet de k (1 à 5) pour 1D-CNN ---")
    for k_val, res in k_ablation.items():
        print(f"k={k_val} -> R1: {res['rouge1']} | R2: {res['rouge2']} | RL: {res['rougeL']}")

    out_dir = ROOT_DIR / "experiments" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "t26_test_evaluation.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_source": source_name,
                "num_documents": len(dataset),
                "weights_loaded": weights_loaded,
                "summary_table": summary_table,
                "k_ablation": k_ablation,
                "examples": detailed_examples[:10],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n[INFO] Résultats enregistrés dans : {out_file.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    run_evaluation()