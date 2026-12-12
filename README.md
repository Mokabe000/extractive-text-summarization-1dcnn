# extractive-text-summarization-1dcnn
Extractive text summarization using a lightweight 1D-CNN that selects the most representative sentences from a document.

---

# Structure du projet


Projet : **résumé automatique extractif de texte** avec un modèle **1D-CNN** (Python).

Règle générale : `src/` contient le **code** (le *comment*), `data/` contient les **textes** (le *quoi*), `docs/` contient la **théorie et le rapport**, `experiments/` contient les **résultats**, et `tests/` contient les **vérifications**.

## Vue d'ensemble

```
.
├── configs/
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── embeddings/
├── docs/
│   ├── math/
│   └── report/
├── experiments/
│   ├── runs/
│   ├── figures/
│   └── summaries/
├── notebooks/
├── scripts/
├── src/
│   └── summarizer/
│       ├── preprocessing/
│       ├── segmentation/
│       ├── vocabulary/
│       ├── features/
│       ├── labeling/
│       ├── model/
│       ├── optim/
│       ├── training/
│       ├── selection/
│       ├── baselines/
│       ├── evaluation/
│       ├── inference/
│       └── utils/
└── tests/
    ├── unit/
    └── integration/
```

---

## `configs/`

Les fichiers de configuration des expériences : taux d'apprentissage, taille de batch, nombre d'epochs, optimiseur, graine aléatoire, longueur maximale d'une phrase et d'un document, dimension des embeddings, tailles des filtres de convolution (ex. 2, 3, 4, 5), nombre de filtres, dropout, nombre de phrases à extraire.

**Pourquoi :** aucun paramètre n'est écrit en dur dans le code. Comparer deux architectures ou deux tailles de filtres revient à changer un réglage, et chaque résultat peut être reproduit avec la configuration qui l'a produit.

---

## `data/`

Toutes les données du projet. Le code n'y est jamais stocké. Ce dossier est normalement exclu de Git (`.gitignore`) car les corpus sont volumineux.

### `data/raw/`

Les corpus **d'origine, jamais modifiés** : documents et résumés de référence (par exemple CNN/DailyMail, ou un corpus d'articles scientifiques ou d'actualités). Si une étape du pipeline est buggée, tu peux toujours repartir de ces fichiers.

### `data/interim/`

Les résultats **intermédiaires** entre deux étapes : textes nettoyés, documents découpés en phrases, phrases tokenisées. Ils servent à inspecter ce que fait chaque étape et à ne pas tout recalculer à chaque exécution.

### `data/processed/`

Les données **finales, prêtes pour le modèle** : documents convertis en matrices d'indices de mots (avec padding et troncature à taille fixe), accompagnés des étiquettes binaires par phrase (« à extraire » ou non). C'est ce que le modèle lit à l'entraînement.

### `data/embeddings/`

Les **vecteurs de mots pré-entraînés** (GloVe, fastText, Word2Vec) si tu en utilises, ou les embeddings appris puis sauvegardés. Séparés des corpus car ils sont réutilisables d'une expérience à l'autre.

---

## `docs/`

La documentation du projet. Le contenu est écrit par toi, pas généré par le code.

### `docs/math/`

Tes **démonstrations mathématiques**, une note par module : représentation vectorielle des mots, convolution 1D et lien avec les *n*-grammes, max-pooling temporel, passes avant et arrière de la couche convolutive, dérivation des gradients, entropie croisée binaire, règles de mise à jour des optimiseurs, définition de ROUGE. On y écrit la théorie avant le code correspondant.

### `docs/report/`

Le **rapport final** : contexte (surcharge d'information, intérêt de l'extractif), état de l'art, méthodes, résultats, comparaison avec les baselines, analyse, conclusion, bibliographie.

---

## `experiments/`

Tout ce qui est **produit par l'exécution** du code. Ce dossier peut être régénéré, donc il est généralement exclu de Git.

### `experiments/runs/`

Un enregistrement par entraînement : perte à chaque itération, configuration utilisée, métriques finales (ROUGE-1, ROUGE-2, ROUGE-L), poids appris du modèle.

### `experiments/figures/`

Les graphiques générés à partir des runs : courbes de perte et de validation, comparaison des tailles de filtres, comparaison avec les baselines, scores par longueur de document. Ils sont prêts à être insérés dans `docs/report/`.

### `experiments/summaries/`

Les **résumés générés** par le modèle sur des documents de test, à côté des résumés de référence. Utiles pour l'analyse qualitative : voir quelles phrases sont choisies et pourquoi le modèle se trompe.

---

## `notebooks/`

Les carnets Jupyter d'**exploration et de visualisation** : statistiques du corpus (longueur des documents, position des phrases importantes), effet du nettoyage, visualisation des filtres appris et des phrases sélectionnées, analyse des résultats. Un notebook sert à expérimenter et à illustrer. Le code définitif doit être déplacé dans `src/`.

---

## `scripts/`

Les **points d'entrée en ligne de commande** : préparer le corpus, construire le vocabulaire, entraîner un modèle, évaluer, résumer un document. Un script ne contient presque pas de logique : il appelle les fonctions de `src/summarizer/`.

---

## `src/`

Le dossier qui contient le code source. Il ne contient qu'un seul paquet, `summarizer`.

### `src/summarizer/`

Le **paquet Python principal**. Chaque sous-dossier est un module avec un `__init__.py`, ce qui permet d'écrire `from summarizer.model import ...`. Les sous-dossiers suivent l'ordre du pipeline.

#### `src/summarizer/preprocessing/`

Le **nettoyage du texte brut** :
- normalisation (casse, ponctuation, espaces, caractères spéciaux)
- suppression du bruit (balises, URL, en-têtes)
- tokenisation en mots
- gestion optionnelle des mots vides

#### `src/summarizer/segmentation/`

Le **découpage d'un document en phrases** : détection des frontières de phrases, gestion des abréviations et des cas ambigus. Chaque phrase devient l'unité à scorer.

#### `src/summarizer/vocabulary/`

La **construction du vocabulaire** : association mot ↔ indice, fréquence minimale, jeton inconnu (`<UNK>`) et jeton de remplissage (`<PAD>`), chargement de la matrice d'embeddings alignée sur le vocabulaire.

#### `src/summarizer/features/`

La **préparation des entrées du modèle** : conversion des phrases en séquences d'indices, padding et troncature à longueur fixe, regroupement en documents, création des batches. En option : caractéristiques additionnelles de position de la phrase dans le document.

#### `src/summarizer/labeling/`

La **génération des étiquettes d'entraînement**. Les corpus fournissent des résumés de référence, pas des phrases étiquetées. Ce module en déduit quelles phrases du document extraire (par exemple sélection gloutonne maximisant le score ROUGE avec le résumé de référence).

#### `src/summarizer/model/`

Le **modèle 1D-CNN** :
- couche d'embedding
- convolutions 1D à plusieurs tailles de filtres (capture des *n*-grammes)
- max-pooling temporel pour obtenir un vecteur par phrase
- niveau document pour la sémantique globale (convolution sur la séquence de phrases, ou agrégation)
- couche de classification (score par phrase) avec sigmoïde
- fonctions d'activation (ReLU, sigmoïde), perte (entropie croisée binaire) et leurs dérivées

#### `src/summarizer/optim/`

Les **algorithmes d'optimisation** : SGD, momentum, Adam, plannings de taux d'apprentissage, éventuellement écrêtage des gradients. Séparés du modèle pour changer d'optimiseur sur la même architecture et comparer les convergences.

#### `src/summarizer/training/`

La **boucle d'entraînement** : parcours des epochs et des batches, calcul de la perte, mise à jour par l'optimiseur, validation, arrêt anticipé, sauvegarde des points de contrôle, journalisation. Elle est indépendante du modèle et de l'optimiseur choisis.

#### `src/summarizer/selection/`

La **construction du résumé à partir des scores** : choix des *k* phrases les mieux notées, remise dans l'ordre d'origine du document, limite de longueur, réduction de la redondance entre phrases choisies.

#### `src/summarizer/baselines/`

Les **méthodes de comparaison** : Lead-3 (les trois premières phrases), TF-IDF, TextRank. Elles donnent un point de référence pour juger l'apport du CNN.

#### `src/summarizer/evaluation/`

Les **mesures de performance** : ROUGE-1, ROUGE-2, ROUGE-L, précision, rappel et F1 au niveau des phrases, moyennes par jeu de test.

#### `src/summarizer/inference/`

Le **pipeline complet de génération** : texte brut, nettoyage, segmentation, indexation, modèle, sélection, résumé en sortie.

#### `src/summarizer/utils/`

Les **fonctions utilitaires partagées** : lecture et écriture de fichiers, fixation de la graine aléatoire, journalisation, chargement des configurations, tracés. Tout ce qui est réutilisé par plusieurs modules et n'a pas de contenu propre.

---

## `tests/`

Les **vérifications automatiques** du code.

### `tests/unit/`

Les tests d'**une fonction à la fois** : découpage en phrases sur des cas pièges, construction du vocabulaire, forme des tenseurs en sortie de convolution, vérification des gradients (analytique contre différences finies), score ROUGE sur un exemple calculé à la main, convergence d'un optimiseur sur une fonction simple.

### `tests/integration/`

Les tests du **pipeline de bout en bout** sur quelques documents d'exemple : on vérifie que toutes les étapes fonctionnent ensemble et produisent un résumé de la longueur demandée composé de phrases du document d'origine.

---

## Fichiers générés automatiquement

- **`__init__.py`** : présent dans chaque dossier de `src/summarizer/`. Il rend le dossier importable comme un module Python.
- **`.gitkeep`** : présent dans les dossiers hors `src/`. Git ignore les dossiers vides, et ce fichier vide force Git à les suivre.

## Ordre de travail conseillé

1. Écrire la note mathématique dans `docs/math/`
2. Implémenter le code dans `src/summarizer/`
3. Le vérifier dans `tests/`
4. L'illustrer dans `notebooks/`
5. Enregistrer les résultats dans `experiments/`
6. Rédiger l'analyse dans `docs/report/`

## Lancement de l'interface utilisateur (T30)

L'interface Streamlit permet de résumer un texte interactivement :

```bash
streamlit run scripts/streamlit_app.py
```

Fonctionnalités :
- Zone de saisie de texte brut
- Bouton « Résumer »
- Curseur pour choisir le nombre de phrases (k = 1 à 5)
- Phrases retenues surlignées dans le texte d'origine
- Exemple prêt à l'emploi pour la soutenance
- Sauvegarde/chargement du modèle (T27) depuis la barre latérale
