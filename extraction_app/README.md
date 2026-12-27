# Application intelligente d'extraction d'informations depuis des documents

API REST (FastAPI) qui importe un PDF ou une image, applique OCR + NLP, **classe** le document (facture, reçu,
contrat, autre), **extrait ses champs**, les **valide**, permet leur **correction**, et **exporte** en JSON / Excel.

```
Streamlit (à venir) ──HTTP/JSON──> FastAPI + Pydantic ──> Pipeline ──> SQLite + fichiers
                                   (auth X-API-Key)       PyMuPDF → OpenCV → Tesseract → classifieur → extracteur → validateur
```

## 1. Installation

**Tesseract OCR (obligatoire, avec le français)**
- Windows : installer le build UB Mannheim (https://github.com/UB-Mannheim/tesseract/wiki) en cochant la langue *French*.
  Puis définir `TESSERACT_CMD` si `tesseract` n'est pas dans le PATH
  (`set TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`).
- Linux : `sudo apt install tesseract-ocr tesseract-ocr-fra`

> ⚠️ Si la langue `fra` manque, Tesseract bascule **silencieusement** sur l'anglais et les accents sont mal lus.
> Vérifier avec `GET /api/v1/health` : `"ocr": {"francais": true}`.

```bash
python -m venv venv && venv\Scripts\activate        # Linux : source venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Lancer

```bash
set API_KEY=ma-cle-secrete                           # Linux : export API_KEY=...
python -m uvicorn app.main:app --reload
```
Documentation interactive : http://127.0.0.1:8000/docs (bouton *Authorize* → clé `X-API-Key`).
Docker : `docker build -t extraction . && docker run -p 8000:8000 -e API_KEY=ma-cle extraction`.

## 3. Endpoints (préfixe `/api/v1`, en-tête `X-API-Key` obligatoire sauf `/health`)

| Méthode | Route | Rôle | Codes d'erreur |
|---|---|---|---|
| POST | `/documents/upload` | Import (PDF/PNG/JPEG), contrôle format/taille/pages, renvoie `document_id` + aperçu | 401, 413, 415, 422 |
| GET | `/documents/{id}/preview` | Aperçu PNG de la 1re page | 404 |
| POST | `/documents/{id}/extract` | Lance le pipeline. Corps optionnel `{"doc_type": "facture"}` = type forcé | 404, 422, 500 |
| GET | `/documents/{id}` | Champs, confiances, positions, avertissements | 404 |
| GET | `/documents/{id}/text` | Texte OCR par page | 404 |
| PUT | `/documents/{id}/fields` | Corrige des champs → revalidation | 404, 409, 422 |
| GET | `/documents/{id}/export?format=json\|xlsx` | Export | 404, 409, 422 |
| DELETE | `/documents/{id}` | Supprime fichier + données | 404 |
| GET | `/health` | État + diagnostic Tesseract / modèle | — |

```bash
curl -H "X-API-Key: ma-cle" -F "file=@facture.pdf" http://127.0.0.1:8000/api/v1/documents/upload
curl -H "X-API-Key: ma-cle" -X POST http://127.0.0.1:8000/api/v1/documents/<id>/extract
curl -H "X-API-Key: ma-cle" -X PUT -H "Content-Type: application/json" \
     -d '{"fields":[{"name":"total_ttc","value":"1200.00"}]}' http://127.0.0.1:8000/api/v1/documents/<id>/fields
curl -H "X-API-Key: ma-cle" "http://127.0.0.1:8000/api/v1/documents/<id>/export?format=xlsx" -o resultat.xlsx
```

## 4. Tests et évaluation

```bash
python -m pytest -q                                  # 46 tests : API, sécurité, extracteurs, validation
python tools/generate_dataset.py --sroie-parquet <train.parquet>   # (re)génère dataset/ (seed 42)
python tools/evaluate.py --split test                # entraîne sur train, évalue classification + pipeline bout-en-bout
# Résultats : evaluation/metrics.json, report.md et errors.json
```

## 5. Structure

```
app/main.py            routes FastAPI           app/security.py   clé d'API
app/schemas.py         schémas Pydantic         app/db.py         SQLite (DOCUMENTS, FIELDS, TEXTS, EVENTS)
app/services/loader.py       DocumentLoader     preprocess.py  Preprocessor (OpenCV)    ocr.py  OCREngine (Tesseract)
classifier.py  DocumentClassifier (TF-IDF + régression logistique, règles de secours)
extractors.py  FieldExtractor + Invoice/Receipt/Contract/GenericExtractor   validator.py  Validator
pipeline.py    Pipeline.process()   exporter.py  Exporter (JSON/Excel)   normalize.py  dates ISO, nombres, devises
tools/         generate_dataset.py, evaluate.py   tests/   models/classifier.joblib   dataset/   evaluation/
```
Ajouter un type de document = une classe `FieldExtractor` + son entrée dans `EXTRACTORS`.

## 6. Choix de conception et limites

- **Données personnelles** : les fichiers sont renommés par UUID, expirent après `RETENTION_HOURS` (24 h) et peuvent
  être supprimés (`DELETE`). La table EVENTS ne stocke que l'étape, la durée et le *type* d'erreur, jamais de contenu.
- **Validation recalculée à chaque lecture** (donc les messages ne sont pas stockés ; seul le statut l'est).
- **Positions (`bbox`)** relatives à la page (0-1). Elles sont `null` pour les dates/montants normalisés
  (la valeur ISO ne ressemble plus au texte lu) : amélioration possible.
- **Extraction par règles** : fiable sur des gabarits courants, mais une mise en page inhabituelle demandera d'enrichir
  les règles. spaCy est optionnel (appoint pour les noms de parties) ; sans lui, le pipeline fonctionne.
- **Évaluation** : `python tools/evaluate.py --split test` entraîne le classifieur uniquement sur le split `train`, puis mesure séparément (1) la classification, (2) l'extraction avec le type réel connu et (3) le pipeline bout-en-bout avec le type prédit. Le rapport indique aussi le taux de documents entièrement corrects. `evaluation/errors.json` détaille les erreurs par document et par champ.
- **Limite du dataset** : le jeu contient 152 documents, dont une partie synthétique. Les documents de test sont séparés des documents d'entraînement, mais les exemples synthétiques peuvent partager des gabarits ou des caractéristiques de génération. Les scores doivent donc être présentés comme des résultats sur ce jeu de test, et non comme une garantie sur des documents réels variés.
