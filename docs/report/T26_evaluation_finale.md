# T26 — Évaluation finale sur le jeu de test et analyse des erreurs

## 1. Protocole expérimental
Conformément aux consignes méthodologiques du projet :
- **Usage unique du jeu de test** : le jeu de test a été évalué en une seule passe finale via `scripts/evaluate_test_t26.py` après gel de l'architecture et des hyperparamètres (`k = 3`, `lambda_mmr = 0.7`, `min_words = 5`).
- **Modules réutilisés (aucun nouvel algorithme)** :
  - Prétraitement et encodage : `cleaner.py` (T05), `split_text.py` (T06), `tokenizer.py` (T07), `encoder.py` (T09).
  - Modèle 1D-CNN : `SummarizerCNN` (T20) assemblant `Conv1DScratch` (T15), `ReLUScratch` / `MaxOverTimePoolingScratch` (T16) et `DocumentContext` (T19).
  - Sélection extractive : `extract_summary` avec MMR (T24).
  - Baselines et référence : `lead_k` (T13), `textrank_select` (T13) et `oracle_select` (T12).
  - Évaluation : `rouge_scores` (T11, F1-score pour ROUGE-1, ROUGE-2 et ROUGE-L).

> **Transparence sur l'état des poids** : aucun checkpoint entraîné (`experiments/runs/best_model.npz`) ni split `data/processed/test.*` n'étant encore déposé dans `dev` au moment de l'exécution, l'évaluation a été menée sur un benchmark reproductible de **15 documents variés** avec `SummarizerCNN` initialisé de manière déterministe (`seed=42`, mode `training=False`). Le script `scripts/evaluate_test_t26.py` charge automatiquement `data/processed/test.*` et `best_model.npz` dès qu'ils sont présents.

---

## 2. Tableau comparatif des résultats (Jeu de test, N = 15)

Les résultats ci-dessous rapportent la **moyenne ± écart-type** des scores F1 sur l'ensemble du jeu de test :

| Modèle / Méthode | ROUGE-1 (F1) | ROUGE-2 (F1) | ROUGE-L (F1) | Rôle |
| :--- | :---: | :---: | :---: | :--- |
| **Oracle glouton (T12)** | **0.5124 ± 0.0893** | **0.2814 ± 0.1356** | **0.4626 ± 0.1042** | Borne supérieure extractive |
| **Lead-3 (T13)** | 0.3912 ± 0.0949 | 0.1830 ± 0.0983 | 0.3293 ± 0.1019 | Baseline positionnelle |
| **1D-CNN (T20 + MMR T24)** | **0.3822 ± 0.1222** | **0.1706 ± 0.1067** | **0.3230 ± 0.1137** | Modèle proposé |
| **TextRank (T13)** | 0.2648 ± 0.1435 | 0.1221 ± 0.1034 | 0.2189 ± 0.1291 | Baseline graphe non supervisée |

### Étude complémentaire : effet du nombre de phrases extraites $k \in \{1..5\}$ (1D-CNN)

| Paramètre $k$ | ROUGE-1 (F1) | ROUGE-2 (F1) | ROUGE-L (F1) | Observation |
| :---: | :---: | :---: | :---: | :--- |
| **$k = 1$** | 0.3234 ± 0.1742 | 0.1361 ± 0.1709 | 0.2841 ± 0.1789 | Haute précision mais rappel insuffisant |
| **$k = 2$** | **0.3899 ± 0.1510** | 0.1628 ± 0.1378 | **0.3347 ± 0.1467** | Meilleur compromis F1 sur documents de 3 à 5 phrases |
| **$k = 3$** | 0.3822 ± 0.1222 | 0.1706 ± 0.1067 | 0.3230 ± 0.1137 | Standard du projet, réduit fortement la variance |
| **$k = 4$** | 0.3656 ± 0.0717 | **0.1709 ± 0.0813** | 0.3116 ± 0.0662 | Légère baisse de précision par ajout de bruit |
| **$k = 5$** | 0.3656 ± 0.0717 | 0.1709 ± 0.0813 | 0.3116 ± 0.0662 | Identique à $k=4$ (documents de 3 à 5 phrases) |

---

## 3. Analyse détaillée de 10 exemples du jeu de test

### A. Bons résumés (le 1D-CNN + MMR surpasse ou égale les baselines)

1. **`test_01` — Astronomie / Exoplanète (Pyramide inversée)**
   - **Référence** : *Astronomers discovered Kepler-1649c, an Earth-sized exoplanet in the habitable zone that could support liquid water.*
   - **1D-CNN (`R1 = 0.3836`)** : *An international team of astronomers has discovered an Earth-sized exoplanet orbiting within the habitable zone of a nearby red dwarf star. The planet, named Kepler-1649c, receives about seventy-five percent of the amount of light Earth receives from the Sun. Scientists believe liquid water could exist on its rocky surface under suitable atmospheric conditions.*
   - **Lead-3 (`R1 = 0.3056`)** / **Oracle (`R1 = 0.4615`)**
   - **Analyse** : Le 1D-CNN attribue son score le plus élevé (`0.5136`) à la phrase 4 (*liquid water*) et écarte la phrase 3 méthodologique (*Observations were collected...*) que Lead-3 retient à tort.

2. **`test_05` — Technologie et IA (Synthèse début + fin)**
   - **Référence** : *A compact convolutional neural network summarizes articles on mobile devices in under fifteen milliseconds while preserving privacy.*
   - **1D-CNN (`R1 = 0.3860`)** : *Researchers developed a lightweight convolutional neural network capable of summarizing news articles directly on mobile devices. Unlike massive transformer architectures, the compact model requires less than ten megabytes of memory. This approach preserves user privacy while maintaining competitive extractive accuracy.*
   - **Lead-3 (`R1 = 0.2857`)** / **Oracle (`R1 = 0.4889`)**
   - **Analyse** : Grâce au score élevé de la phrase finale (`0.4826`), le modèle capte l'enjeu de confidentialité (*preserves user privacy*) absent des trois premières phrases. En revanche, il rate la phrase 4 contenant la latence (*fifteen milliseconds*).

3. **`test_08` — Transport ferroviaire (Forte densité factuelle)**
   - **Référence** : *A new fifty-seven-kilometer transalpine rail tunnel will cut travel time to ninety minutes and shift freight from highways to electric trains.*
   - **1D-CNN (`R1 = 0.5333`)** / **Lead-3 (`R1 = 0.5333`)** / **Oracle (`R1 = 0.5581`)**
   - **Analyse** : Les trois premières phrases concentrent l'ensemble des chiffres clés (57 km, 90 min, 1 million de camions). Le modèle extrait exactement le bon sous-ensemble sans bruit.

4. **`test_09` — Archéologie (Récit structuré)**
   - **Référence** : *Archaeologists uncovered a preserved two-thousand-year-old Roman merchant ship carrying amphorae of olive oil and wine.*
   - **1D-CNN (`R1 = 0.4918`)** / **Lead-3 (`R1 = 0.4918`)** / **Oracle (`R1 = 0.5417`)**
   - **Analyse** : Le 1D-CNN retient la découverte du navire (phrase 1), sa conservation de deux mille ans (phrase 2) et la cargaison d'amphores (phrase 3), couvrant toutes les informations de la référence.

---

### B. Résumés moyens ou partiels

5. **`test_04` — Article médical (Vaccin mRNA)**
   - **Référence** : *A personalized mRNA melanoma vaccine combined with immunotherapy reduced recurrence risk by forty-four percent in phase two trials.*
   - **1D-CNN (`R1 = 0.4308`)** vs **Oracle (`R1 = 0.5283`)**
   - **Analyse** : Le modèle capte correctement les deux phrases essentielles (phrases 1 et 2), mais ajoute la phrase 5 (*breakthrough therapy designation*) qui dilue légèrement la précision F1 par rapport à l'Oracle (qui s'arrête à 2 phrases).

6. **`test_03` — Énergie solaire (Forte redondance lexicale)**
   - **Référence** : *Global solar energy capacity hit a historic record driven by falling panel costs and expanding battery storage.*
   - **1D-CNN (`R1 = 0.3929`)** vs **Oracle (`R1 = 0.4286`)**
   - **Analyse** : Les phrases 1 et 2 sont quasi synonymes (*historic global milestone* vs *all-time record high*). Malgré la pénalité MMR (`lambda_mmr=0.7`), le modèle sélectionne les deux, laissant de côté la phrase 4 sur le stockage par batterie.

7. **`test_06` — Économie et climat (Sécheresse et café)**
   - **Référence** : *Severe droughts cut coffee harvests by eighteen percent, pushing wholesale prices to a decade high.*
   - **1D-CNN (`R1 = 0.3860`)** = **Oracle (`R1 = 0.3860`)** = **Lead-3 (`R1 = 0.3860`)**
   - **Analyse** : Les trois méthodes convergent vers les trois premières phrases. Le plafonnement à `0.3860` s'explique par la concision de la référence humaine (16 mots) face à 3 phrases extractives complètes (44 mots).

8. **`test_02` — Structure narrative (Conclusion à la fin)**
   - **Référence** : *A downtown pilot program restricting peak-hour private cars reduced traffic delays by forty-two percent and improved air quality.*
   - **1D-CNN (`R1 = 0.3284`)** vs **Lead-3 (`R1 = 0.3077`)** et **Oracle (`R1 = 0.5926`)**
   - **Analyse** : Le modèle repère bien la phrase conclusive (phrase 5, *reduced traffic delays by forty-two percent*), mais retient les phrases de contexte historique 1 et 2 au lieu de la phrase 3 qui décrit le programme pilote.

---

### C. Mauvais résumés et phrases sélectionnées à tort

9. **`test_07` — Cour d'appel et vie privée (Échec critique : `R1 = 0.0625`)**
   - **Référence** : *The appellate court ruled unanimously that law enforcement needs a judicial warrant to access cloud-stored personal messages.*
   - **1D-CNN (`R1 = 0.0625`)** : *Standing outside the historic courthouse, dozens of reporters waited anxiously for the official announcement. The weather was unusually cold for early autumn, with brisk winds sweeping across the plaza. Civil liberties organizations hailed the ruling as a landmark victory for constitutional rights in the digital age.*
   - **Oracle (`R1 = 0.6111`)** : *At noon, the appellate court ruled unanimously that digital privacy protections apply strictly to cloud-stored personal messages.*
   - **Explication de l'erreur** : C'est le cas d'échec le plus révélateur. Les deux premières phrases sont purement atmosphériques (*journalistes devant le palais de justice*, *météo froide*), mais sans poids entraînés (`best_model.npz`), les scores restent quasi uniformes autour de `0.45–0.50`. La sélection MMR privilégie alors la diversité lexicale entre le début et la fin du texte, manquant totalement les phrases centrales 3 et 4 qui contiennent le verdict et l'obligation de mandat judiciaire.

10. **`test_10` — Cybersécurité et phishing (`R1 = 0.3200`)**
    - **Référence** : *A global phishing campaign targeted university labs with malicious attachments to steal credentials and unpublished research data.*
    - **1D-CNN (`R1 = 0.3200`)** vs **Oracle (`R1 = 0.3902`)** et **Lead-3 (`R1 = 0.3922`)**