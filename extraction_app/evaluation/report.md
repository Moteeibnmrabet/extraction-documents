# Rapport d'évaluation (test, 46 documents ; entraînement sur 106)

## 1. Classification
- Exactitude TF-IDF + régression logistique : **100.0%**
- Exactitude des règles seules (secours) : 95.7%

| Classe | Précision | Rappel | F1 |
|---|---:|---:|---:|
| facture | 1.00 | 1.00 | 1.00 |
| recu | 1.00 | 1.00 | 1.00 |
| contrat | 1.00 | 1.00 | 1.00 |
| autre | 1.00 | 1.00 | 1.00 |

Matrice de confusion (lignes = réel, colonnes = prédit : facture, recu, contrat, autre)

```
facture  [11, 0, 0, 0]
recu     [0, 18, 0, 0]
contrat  [0, 0, 11, 0]
autre    [0, 0, 0, 6]
```

## 2. Extraction avec type réel connu (mesure isolée des extracteurs)
- Exactitude globale : **95.9%** sur 245 champs.

| Champ | Exactitude |
|---|---:|
| autre.date | 100.0% |
| autre.email | 100.0% |
| autre.objet | 100.0% |
| contrat.date_signature | 100.0% |
| contrat.duree | 100.0% |
| contrat.montant | 100.0% |
| contrat.partie_1 | 100.0% |
| contrat.partie_2 | 100.0% |
| contrat.type_contrat | 100.0% |
| facture.client | 100.0% |
| facture.date_echeance | 100.0% |
| facture.date_emission | 100.0% |
| facture.devise | 100.0% |
| facture.fournisseur | 100.0% |
| facture.numero_facture | 100.0% |
| facture.taux_tva | 100.0% |
| facture.total_ht | 100.0% |
| facture.total_ttc | 100.0% |
| facture.tva | 100.0% |
| recu.company | 77.8% |
| recu.date | 94.4% |
| recu.total | 66.7% |

Par format : native_pdf 100.0%, photo_reelle 66.7%, scan_image 100.0%, scan_pdf 100.0%

## 3. Pipeline bout-en-bout (type prédit par le modèle)
- Exactitude des champs : **95.9%** sur 245 champs.
- Documents avec classification correcte ET tous les champs corrects : **40/46 (87.0%)**.

| Champ | Exactitude bout-en-bout |
|---|---:|
| autre.date | 100.0% |
| autre.email | 100.0% |
| autre.objet | 100.0% |
| contrat.date_signature | 100.0% |
| contrat.duree | 100.0% |
| contrat.montant | 100.0% |
| contrat.partie_1 | 100.0% |
| contrat.partie_2 | 100.0% |
| contrat.type_contrat | 100.0% |
| facture.client | 100.0% |
| facture.date_echeance | 100.0% |
| facture.date_emission | 100.0% |
| facture.devise | 100.0% |
| facture.fournisseur | 100.0% |
| facture.numero_facture | 100.0% |
| facture.taux_tva | 100.0% |
| facture.total_ht | 100.0% |
| facture.total_ttc | 100.0% |
| facture.tva | 100.0% |
| recu.company | 77.8% |
| recu.date | 94.4% |
| recu.total | 66.7% |

Par format : native_pdf 100.0%, photo_reelle 66.7%, scan_image 100.0%, scan_pdf 100.0%

## 4. OCR
- Confiance OCR moyenne : **89.1 %**.

## 5. Interprétation
- L'extraction avec type réel connu mesure les extracteurs sans pénaliser une erreur de classification.
- Le pipeline bout-en-bout utilise le type prédit : il représente mieux le comportement de l'application.
- Le taux de documents entièrement corrects est strict : classification correcte et tous les champs de référence corrects.
- Ces résultats concernent uniquement le jeu évalué ; ils ne garantissent pas les performances sur tous les documents réels.
- Détails des erreurs par document et par champ : `evaluation/errors.json`.