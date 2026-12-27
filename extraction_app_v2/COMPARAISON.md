# Avant / après, sur le même test 100 % réel (185 documents)

| Mesure | v1 | v2 |
|---|---:|---:|
| Classification | 104/185 (56,2 %) | 179/185 (96,8 %) * |
| - reçus | 68/68 | 68/68 |
| - contrats | 5/48 | 47/48 |
| - autres | 29/60 | 59/60 |
| - factures | 2/9 | 5/9 |
| Champs, bout en bout | 143/258 (55,4 %) | 164/258 (63,6 %) |
| Reçus : entreprise | 60,3 % | 72,1 % |
| Reçus : date | 77,6 % | 82,1 % |
| Reçus : total | 52,9 % | 61,8 % |
| Reçus entièrement corrects | 22/68 | 31/68 |
| Factures : champs bout en bout | 14/55 | 18/55 |
| Factures : champs, type connu | 18/55 | 26/55 |
| Contrats CUAD (texte seul, hors dataset) | 0/510 | 490/510 |

\* Première mesure sur le test : **175/185 (94,6 %)**. Deux factures et deux contrats français étaient passés en « autre ».
Une règle de garde (`strong_evidence`) a été ajoutée ensuite, calibrée sur train + validation. Comme ce test avait alors été vu, retenir 94,6 %
comme estimation prudente. Contrôle sur 196 autres documents jamais utilisés : 196/196, avec ou sans cette règle.

## Limites
- Le score de 96,8 % est dominé par des sources bien représentées à l'entraînement (SROIE, XFUND, Kleister), avec des enseignes et documents différents.
- Factures : 9 documents réels seulement, aucun dans l'entraînement. Le fournisseur reste faux 9 fois sur 9 de bout en bout. Les factures néerlandaises et allemandes ne sont pas prises en charge.
- Les 9 factures avaient déjà été examinées pendant l'audit précédent.
- Les champs des contrats et « autres » réels ne sont pas annotés : leur extraction n'est mesurée que sur les documents synthétiques.
- Reçus : une grande partie des erreurs restantes vient d'une mauvaise lecture OCR (observation sur l'entraînement).
- La validation (126 documents, 100 %) ne contient aucune facture réelle : elle est trop facile.
