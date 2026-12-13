"""
Module T12 : Étiquettes extractives - Oracle Glouton
Projet : Résumé Automatique de Texte par CNN 1D (L3)
Responsable : Mathieu

Ce module implémente 'from scratch' un algorithme de sélection gloutonne pour fabriquer
des étiquettes binaires de phrases (1 = à garder, 0 = sinon) en maximisant le score ROUGE moyen.
Il inclut la mesure de proportion des phrases positives et la comparaison avec la baseline Lead-3.
"""

import os
import json
import numpy as np
from summarizer.evaluation.rouge import rouge_scores


class OurRougeScorer:
    """Adaptateur pour utiliser notre ROUGE from scratch avec l'oracle glouton (T12).

    Expose la même interface que rouge_scorer.RougeScorer :
        scorer.score(reference, candidate) -> objet avec .rouge1.fmeasure et .rouge2.fmeasure
    """

    def score(self, reference: str, candidate: str):
        """Calcule ROUGE-1 et ROUGE-2 entre référence et candidate.

        Retourne un objet dynamique avec les attributs :
            rouge1.fmeasure, rouge2.fmeasure
        """
        scores = rouge_scores(candidate, reference)

        class _FMeasure:
            def __init__(self, value: float):
                self.fmeasure = value

        return type(
            "RougeResult",
            (),
            {
                "rouge1": _FMeasure(scores["rouge1"]["f1"]),
                "rouge2": _FMeasure(scores["rouge2"]["f1"]),
            },
        )()

def calculer_score_rouge_moyen(scorer, texte_candidat, texte_reference):
    """
    Calcule la moyenne arithmétique entre la F-mesure de ROUGE-1 et ROUGE-2.
    
    Args:
        scorer (RougeScorer): L'objet scorer de la bibliothèque rouge-score.
        texte_candidat (str): Le résumé extrait généré.
        texte_reference (str): Le résumé de référence (manuel).
        
    Returns:
        float: Score ROUGE moyen.
    """
    if not texte_candidat.strip():
        return 0.0
    scores = scorer.score(texte_reference, texte_candidat)
    r1 = scores.rouge1.fmeasure
    r2 = scores.rouge2.fmeasure
    return (r1 + r2) / 2.0

def calculer_lead3(phrases_doc, texte_reference, scorer):
    """
    Baseline de référence : Sélectionne systématiquement les 3 premières phrases.
    """
    top3_phrases = phrases_doc[:3]
    texte_candidat = " ".join(top3_phrases)
    return calculer_score_rouge_moyen(scorer, texte_candidat, texte_reference)

def oracle_glouton_document(phrases_doc, texte_reference, scorer):
    """
    Algorithme de sélection gloutonne (From Scratch).
    Maximise itérativement le score ROUGE moyen jusqu'à 3 phrases max ou stagnation.
    
    Args:
        phrases_doc (list): Liste des phrases du document.
        texte_reference (str): Le résumé manuel de référence.
        scorer (RougeScorer): Le calculateur de score ROUGE.
        
    Returns:
        tuple: (Vecteur d'étiquettes binaires, Meilleur score ROUGE atteint)
    """
    indices_selectionnes = []
    meilleur_score_global = 0.0
    
    # Itérations pour 3 phrases maximum d'après les critères d'acceptation
    for etape in range(3):
        meilleur_indice_etape = -1
        meilleur_score_etape = meilleur_score_global
        
        for i, phrase in enumerate(phrases_doc):
            if i in indices_selectionnes:
                continue
                
            # Combinaison des phrases déjà retenues avec la candidate 'phrase'
            candidats_potentiels = [phrases_doc[idx] for idx in indices_selectionnes] + [phrase]
            texte_candidat = " ".join(candidats_potentiels)
            score = calculer_score_rouge_moyen(scorer, texte_candidat, texte_reference)
            
            if score > meilleur_score_etape:
                meilleur_score_etape = score
                meilleur_indice_etape = i
        
        # Condition d'arrêt si aucune amélioration stricte constatée
        if meilleur_indice_etape != -1 and meilleur_score_etape > meilleur_score_global:
            indices_selectionnes.append(meilleur_indice_etape)
            meilleur_score_global = meilleur_score_etape
        else:
            break
            
    # Garantie de secours : Respecter le critère '1 à 3 phrases positives' par document
    if not indices_selectionnes and phrases_doc:
        scores_uniques = [calculer_score_rouge_moyen(scorer, p, texte_reference) for p in phrases_doc]
        indices_selectionnes.append(int(np.argmax(scores_uniques)))
        meilleur_score_global = max(scores_uniques)
            
    etiquettes = [1 if i in indices_selectionnes else 0 for i in range(len(phrases_doc))]
    return etiquettes, meilleur_score_global

def generer_rapport_metriques(dataset_simulation, scorer):
    """
    Exécute l'algorithme sur le dataset simulé et calcule les statistiques globales requises.
    """
    total_phrases = 0
    total_positives = 0
    scores_oracle = []
    scores_lead3 = []
    resultats_sauvegardes = []
    
    for idx, item in enumerate(dataset_simulation):
        # Découpage basique des phrases par point
        phrases = [p.strip() + "." for p in item['document'].split('.') if p.strip()]
        
        labels, score_oracle = oracle_glouton_document(phrases, item['reference'], scorer)
        score_lead3 = calculer_lead3(phrases, item['reference'], scorer)
        
        scores_oracle.append(score_oracle)
        scores_lead3.append(score_lead3)
        
        total_phrases += len(phrases)
        total_positives += sum(labels)
        
        resultats_sauvegardes.append({
            "id": idx,
            "etiquettes": labels,
            "score_oracle": score_oracle
        })
        
    proportion_positives = total_positives / total_phrases if total_phrases > 0 else 0.0
    # Calcul de pos_weight recommandé pour la tâche T10
    pos_weight = (total_phrases - total_positives) / total_positives if total_positives > 0 else 1.0
    
    print("\n=======================================================")
    print("  RAPPORT TECHNIQUE - T12 : ORACLE GLOUTON (SIMULATION)")
    print("=======================================================")
    print(f"Nombre de documents traités : {len(dataset_simulation)}")
    print(f"Nombre total de phrases     : {total_phrases}")
    print(f"Phrases positives (Oracle)  : {total_positives}")
    print(f"Proportion de positives     : {round(proportion_positives * 100, 2)}%")
    print(f"-> pos_weight suggéré (T10) : {round(pos_weight, 4)}")
    print("-------------------------------------------------------")
    print(f"ROUGE Moyen (Oracle Glouton): {round(np.mean(scores_oracle), 4)}")
    print(f"ROUGE Moyen (Baseline Lead-3): {round(np.mean(scores_lead3), 4)}")
    print(f"Vérification (Oracle >= Lead-3) : {np.mean(scores_oracle) >= np.mean(scores_lead3)}")
    print("=======================================================")
    
    # Sauvegarde des résultats sous format JSON standardisé
    with open("t12_output_labels.json", "w", encoding="utf-8") as f:
        json.dump(resultats_sauvegardes, f, indent=4)
    print("\n[INFO] Étiquettes sauvegardées avec succès dans 'T12/t12_output_labels.json'.")

if __name__ == "__main__":
    # Simulation d'un corpus d'entraînement de 3 documents distincts pour valider les métriques
    corpus_simule = [
        {
            "document": "Le traitement automatique du langage progresse vite. Le CNN 1D capture les relations locales. Cette architecture convient bien aux phrases courtes. L'extraction gloutonne fournit les meilleures cibles.",
            "reference": "Le CNN 1D capture les relations locales grâce à l'extraction gloutonne."
        },
        {
            "document": "Les résumés faits à la main servent de référence absolue. L'oracle glouton cherche la meilleure combinaison possible. Il s'arrête après un maximum de trois phrases. Les phrases non sélectionnées ont un label égal à zéro.",
            "reference": "L'oracle glouton combine au maximum trois phrases de référence."
        },
        {
            "document": "La métrique ROUGE évalue la qualité des résumés automatiques. Elle compare les n-grammes communs. Le score moyen combine ROUGE-1 et ROUGE-2. Notre pipeline calcule cette valeur sur la validation.",
            "reference": "La métrique ROUGE calcule le score moyen sur la validation."
        }
    ]
    
    scorer_global = OurRougeScorer()
    generer_rapport_metriques(corpus_simule, scorer_global)
