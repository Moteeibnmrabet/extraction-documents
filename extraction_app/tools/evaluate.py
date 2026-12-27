
"""Entraîne le classifieur et évalue la classification et l'extraction.

Usage :
    python tools/evaluate.py [--dataset dataset] [--split test]
                             [--no-train] [--refresh]

Sorties :
    evaluation/metrics.json
    evaluation/report.md
    evaluation/errors.json

Suivi des expériences :
    MLflow
"""

import argparse
import csv
import difflib
import json
import os
import re
import sys
import time
import unicodedata

from collections import defaultdict
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Configuration MLflow
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://host.docker.internal:5000"
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("evaluation_extraction_documents_v2")

from sklearn.metrics import classification_report, confusion_matrix

from app import config
from app.services.classifier import DocumentClassifier
from app.services.extractors import get_extractor
from app.services.pipeline import Pipeline
from app.services.validator import Validator


MIME = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg"
}

TEXT_FIELDS = {
    "fournisseur", "client", "company",
    "partie_1", "partie_2", "objet", "duree"
}


def norm_txt(s):
    s = unicodedata.normalize("NFKD", (s or "").lower())
    s = "".join(
        c for c in s
        if not unicodedata.combining(c)
    )
    return re.sub(r"[^a-z0-9]", "", s)


def match(name, pred, gt):
    if pred in (None, ""):
        return False

    if name in TEXT_FIELDS:
        a, b = norm_txt(pred), norm_txt(gt)

        return bool(a and b) and (
            a == b
            or a in b
            or b in a
            or difflib.SequenceMatcher(
                None, a, b
            ).ratio() >= 0.85
        )

    return str(pred).strip().lower() == str(gt).strip().lower()


def load_texts(ds, rows, refresh):
    cache_f = ds / "_cache_texts.json"

    cache = (
        {}
        if refresh or not cache_f.exists()
        else json.load(open(cache_f, encoding="utf-8"))
    )

    pipe = Pipeline()
    todo = [
        r for r in rows
        if r["filename"] not in cache
    ]

    t0 = time.time()

    for k, r in enumerate(todo, 1):
        p = ds / r["filename"]
        pages = pipe.get_text(
            p,
            MIME[p.suffix.lower()]
        )

        cache[r["filename"]] = {
            "text": "\n".join(x.text for x in pages),
            "words": [
                [w.text, w.conf, list(w.bbox)]
                for w in pages[0].words
            ] if pages else [],
            "conf": (
                sum(x.mean_conf for x in pages)
                / max(1, len(pages))
            )
        }

        if k % 20 == 0:
            print(
                f"  OCR {k}/{len(todo)} "
                f"({time.time() - t0:.0f}s)",
                flush=True
            )

    json.dump(
        cache,
        open(cache_f, "w", encoding="utf-8"),
        ensure_ascii=False
    )

    return cache


def main():

    # --------------------------------------------------
    # 1. Arguments
    # --------------------------------------------------

    ap = argparse.ArgumentParser()

    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--out", default="evaluation")

    a = ap.parse_args()

    # --------------------------------------------------
    # 2. Démarrage de l'expérience MLflow
    # --------------------------------------------------

    with mlflow.start_run(
        run_name=f"evaluation_{a.split}"
    ):

        mlflow.log_params({
            "classifier": "LogisticRegression",
            "vectorizer": "TF-IDF word + char",
            "word_ngram_range": "(1, 2)",
            "char_ngram_range": "(3, 5)",
            "C": 10,
            "max_iter": 2000,
            "class_weight": "balanced",
            "confidence_threshold": 0.5,
            "split": a.split,
            "dataset": a.dataset,
            "training_enabled": not a.no_train
        })

        # --------------------------------------------------
        # 3. Chargement du dataset
        # --------------------------------------------------

        ds = Path(a.dataset)

        rows = list(
            csv.DictReader(
                open(ds / "labels.csv", encoding="utf-8")
            )
        )

        gt = json.load(
            open(ds / "ground_truth.json", encoding="utf-8")
        )

        texts = load_texts(ds, rows, a.refresh)

        train = [
            r for r in rows
            if r["split"] == "train"
        ]

        # --------------------------------------------------
        # 4. Entraînement du classifieur
        # --------------------------------------------------

        if not a.no_train:

            DocumentClassifier.train(
                [
                    texts[r["filename"]]["text"]
                    for r in train
                ],
                [
                    r["doc_type"]
                    for r in train
                ]
            )

            print(
                f"Classifieur entraîné sur {len(train)} "
                f"documents -> {config.MODEL_PATH}"
            )

        clf = DocumentClassifier()

        ev = [
            r for r in rows
            if r["split"] == a.split
        ]

        # --------------------------------------------------
        # 5. Classification
        # --------------------------------------------------

        y_true = [
            r["doc_type"]
            for r in ev
        ]

        preds = [
            clf.predict(texts[r["filename"]]["text"])
            for r in ev
        ]

        y_pred = [
            p.label
            for p in preds
        ]

        labels = config.DOC_TYPES

        acc = sum(
            t == p
            for t, p in zip(y_true, y_pred)
        ) / len(ev)

        rules_pred = [
            clf.fallback_rules(
                texts[r["filename"]]["text"]
            ).label
            for r in ev
        ]

        acc_rules = sum(
            t == p
            for t, p in zip(y_true, rules_pred)
        ) / len(ev)

        rep = classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0
        )

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=labels
        ).tolist()

        # --------------------------------------------------
        # 6. Extraction et évaluation bout-en-bout
        # --------------------------------------------------

        per_field_known = defaultdict(lambda: [0, 0])
        per_format_known = defaultdict(lambda: [0, 0])

        per_field_e2e = defaultdict(lambda: [0, 0])
        per_format_e2e = defaultdict(lambda: [0, 0])

        errors = []
        complete_docs = 0

        val = Validator()

        from app.services.models import Word

        for r, pred in zip(ev, preds):

            t = texts[r["filename"]]

            words = [
                Word(w[0], w[1], tuple(w[2]))
                for w in t["words"]
            ]

            truth = gt[r["filename"]]

            # A. Extraction avec le type réel connu
            fields_known = {
                f.name: f
                for f in get_extractor(
                    r["doc_type"]
                ).extract(t["text"], words)
            }

            # B. Extraction avec le type prédit
            fields_e2e = {
                f.name: f
                for f in get_extractor(
                    pred.label
                ).extract(t["text"], words)
            }

            all_fields_correct_e2e = (
                pred.label == r["doc_type"]
            )

            for name, true_v in truth.items():

                if (
                    name == "devise"
                    and r["doc_type"] != "facture"
                ):
                    continue

                value_known = (
                    fields_known[name].value
                    if name in fields_known
                    else None
                )

                ok_known = match(
                    name,
                    value_known,
                    true_v
                )

                per_field_known[
                    (r["doc_type"], name)
                ][0] += int(ok_known)

                per_field_known[
                    (r["doc_type"], name)
                ][1] += 1

                per_format_known[
                    r["format"]
                ][0] += int(ok_known)

                per_format_known[
                    r["format"]
                ][1] += 1

                value_e2e = (
                    fields_e2e[name].value
                    if name in fields_e2e
                    else None
                )

                ok_e2e = match(
                    name,
                    value_e2e,
                    true_v
                )

                per_field_e2e[
                    (r["doc_type"], name)
                ][0] += int(ok_e2e)

                per_field_e2e[
                    (r["doc_type"], name)
                ][1] += 1

                per_format_e2e[
                    r["format"]
                ][0] += int(ok_e2e)

                per_format_e2e[
                    r["format"]
                ][1] += 1

                all_fields_correct_e2e = (
                    all_fields_correct_e2e and ok_e2e
                )

                if not ok_known or not ok_e2e:

                    errors.append({
                        "file": r["filename"],
                        "type_reel": r["doc_type"],
                        "type_predit": pred.label,
                        "field": name,
                        "attendu": true_v,
                        "obtenu_type_reel": value_known,
                        "obtenu_bout_en_bout": value_e2e,
                        "correct_type_reel": bool(ok_known),
                        "correct_bout_en_bout": bool(ok_e2e)
                    })

            complete_docs += int(
                all_fields_correct_e2e
            )

        # --------------------------------------------------
        # 7. Calcul des métriques
        # --------------------------------------------------

        def rates(counter):
            return {
                f"{k[0]}.{k[1]}": round(
                    v[0] / v[1], 4
                )
                for k, v in sorted(counter.items())
            }

        def format_rates(counter):
            return {
                k: round(v[0] / v[1], 4)
                for k, v in sorted(counter.items())
            }

        known_ok = sum(
            v[0] for v in per_field_known.values()
        )

        known_total = sum(
            v[1] for v in per_field_known.values()
        )

        e2e_ok = sum(
            v[0] for v in per_field_e2e.values()
        )

        e2e_total = sum(
            v[1] for v in per_field_e2e.values()
        )

        metrics = {

            "n_train": len(train),
            "n_eval": len(ev),
            "split": a.split,

            "classification": {
                "accuracy": round(acc, 4),
                "accuracy_regles_seules": round(
                    acc_rules, 4
                ),
                "par_classe": {
                    k: {
                        m: round(v[m], 3)
                        for m in (
                            "precision",
                            "recall",
                            "f1-score"
                        )
                    }
                    for k, v in rep.items()
                    if k in labels
                },
                "matrice_confusion": {
                    "labels": labels,
                    "valeurs": cm
                }
            },

            "extraction_type_reel_connu": {
                "accuracy_globale": round(
                    known_ok / known_total, 4
                ),
                "champs_evalues": known_total,
                "par_champ": rates(per_field_known),
                "par_format": format_rates(
                    per_format_known
                )
            },

            "pipeline_bout_en_bout": {
                "accuracy_champs": round(
                    e2e_ok / e2e_total, 4
                ),
                "champs_evalues": e2e_total,
                "documents_completement_corrects": complete_docs,
                "taux_documents_completement_corrects": round(
                    complete_docs / len(ev), 4
                ),
                "par_champ": rates(per_field_e2e),
                "par_format": format_rates(
                    per_format_e2e
                )
            },

            "ocr_confiance_moyenne": round(
                sum(
                    texts[r["filename"]]["conf"]
                    for r in ev
                ) / len(ev),
                1
            )
        }

        # --------------------------------------------------
        # 8. Enregistrement des métriques dans MLflow
        # --------------------------------------------------

        mlflow.log_metrics({

            "classification_accuracy": acc,
            "rules_accuracy": acc_rules,

            "extraction_accuracy_known_type": (
                known_ok / known_total
            ),

            "extraction_accuracy_end_to_end": (
                e2e_ok / e2e_total
            ),

            "complete_documents_rate": (
                complete_docs / len(ev)
            ),

            "complete_documents_count": complete_docs,

            "ocr_mean_confidence": (
                metrics["ocr_confiance_moyenne"]
            ),

            "n_train": len(train),
            "n_eval": len(ev)
        })

        # Métriques par classe
        for class_name, scores in (
            metrics["classification"]["par_classe"].items()
        ):

            for metric_name, value in scores.items():

                mlflow.log_metric(
                    f"classification_{class_name}_{metric_name}",
                    value
                )

        # Métriques par champ
        for field_name, value in (
            metrics["pipeline_bout_en_bout"]["par_champ"].items()
        ):

            mlflow.log_metric(
                f"field_{field_name}",
                value
            )

        # --------------------------------------------------
        # 9. Génération des fichiers d'évaluation
        # --------------------------------------------------

        out = Path(a.out)
        out.mkdir(exist_ok=True, parents=True)

        (out / "metrics.json").write_text(
            json.dumps(
                metrics,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        (out / "errors.json").write_text(
            json.dumps(
                errors,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        L = [

            f"# Rapport d'évaluation ({a.split}, "
            f"{len(ev)} documents ; entraînement sur {len(train)})",

            "",
            "## 1. Classification",

            f"- Exactitude TF-IDF + régression logistique : **{acc:.1%}**",
            f"- Exactitude des règles seules (secours) : {acc_rules:.1%}",

            "",
            "| Classe | Précision | Rappel | F1 |",
            "|---|---:|---:|---:|"
        ]

        L += [
            f"| {k} | {v['precision']:.2f} | "
            f"{v['recall']:.2f} | {v['f1-score']:.2f} |"
            for k, v in metrics["classification"]["par_classe"].items()
        ]

        L += [
            "",
            "Matrice de confusion (lignes = réel, colonnes = prédit : "
            + ", ".join(labels) + ")",
            "",
            "```"
        ]

        L += [
            f"{label:8s} {row}"
            for label, row in zip(labels, cm)
        ]

        L += [

            "```",
            "",
            "## 2. Extraction avec type réel connu "
            "(mesure isolée des extracteurs)",

            f"- Exactitude globale : **{known_ok / known_total:.1%}** "
            f"sur {known_total} champs.",

            "",
            "| Champ | Exactitude |",
            "|---|---:|"
        ]

        L += [
            f"| {k} | {v:.1%} |"
            for k, v in metrics[
                "extraction_type_reel_connu"
            ]["par_champ"].items()
        ]

        L += [

            "",
            "Par format : " + ", ".join(
                f"{k} {v:.1%}"
                for k, v in metrics[
                    "extraction_type_reel_connu"
                ]["par_format"].items()
            ),

            "",
            "## 3. Pipeline bout-en-bout "
            "(type prédit par le modèle)",

            f"- Exactitude des champs : **{e2e_ok / e2e_total:.1%}** "
            f"sur {e2e_total} champs.",

            f"- Documents avec classification correcte ET tous les "
            f"champs corrects : **{complete_docs}/{len(ev)} "
            f"({complete_docs / len(ev):.1%})**.",

            "",
            "| Champ | Exactitude bout-en-bout |",
            "|---|---:|"
        ]

        L += [
            f"| {k} | {v:.1%} |"
            for k, v in metrics[
                "pipeline_bout_en_bout"
            ]["par_champ"].items()
        ]

        L += [

            "",
            "Par format : " + ", ".join(
                f"{k} {v:.1%}"
                for k, v in metrics[
                    "pipeline_bout_en_bout"
                ]["par_format"].items()
            ),

            "",
            f"## 4. OCR\n- Confiance OCR moyenne : "
            f"**{metrics['ocr_confiance_moyenne']} %**.",

            "",
            "## 5. Interprétation",

            "- L'extraction avec type réel connu mesure les "
            "extracteurs sans pénaliser une erreur de classification.",

            "- Le pipeline bout-en-bout utilise le type prédit : "
            "il représente mieux le comportement de l'application.",

            "- Le taux de documents entièrement corrects est strict : "
            "classification correcte et tous les champs de référence corrects.",

            "- Ces résultats concernent uniquement le jeu évalué ; "
            "ils ne garantissent pas les performances sur tous les documents réels.",

            f"- Détails des erreurs par document et par champ : "
            f"`{out / 'errors.json'}`."
        ]

        (out / "report.md").write_text(
            "\n".join(L),
            encoding="utf-8"
        )

        print("\n".join(L))

        # --------------------------------------------------
        # 10. Enregistrement des rapports comme artefacts MLflow
        # --------------------------------------------------

        mlflow.log_artifact(
            str(out / "metrics.json")
        )

        mlflow.log_artifact(
            str(out / "errors.json")
        )

        mlflow.log_artifact(
            str(out / "report.md")
        )

        print("\nExpérience enregistrée dans MLflow.")
        print(f"Interface MLflow : {MLFLOW_TRACKING_URI}")


if __name__ == "__main__":
    main()
