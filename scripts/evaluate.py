#!/usr/bin/env python3
"""
Held-out evaluation script for the AAI_Chatbot intent classifier and out-of-scope filter.

Methodology:
1. Load all labeled patterns from data/intents.json.
2. Deduplicate patterns by normalized lowercase text so no string appears in both train and test.
3. Build a deterministic stratified 80/20 train/test split (random_state=42) with verified zero overlap.
4. Train a fresh EnsembleIntentClassifier on the 80% training split only.
5. Evaluate on the 20% held-out test split: overall accuracy, macro/weighted F1,
   per-intent precision/recall/F1, and confusion matrix.
6. Evaluate the held-out out-of-scope set (data/out_of_scope_eval.json) through
   intent classification + ScopeDetector to measure refusal rate before any LLM call.
"""

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from intent_model import EnsembleIntentClassifier
from scope_detector import ScopeDetector


def load_deduplicated_intents(intents_path: Path):
    """Load intents and deduplicate patterns by normalized text."""
    with open(intents_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    texts = []
    labels = []
    seen = set()
    total_raw = 0

    for intent_obj in data.get("intents", []):
        tag = intent_obj.get("tag")
        for pattern in intent_obj.get("patterns", []):
            total_raw += 1
            norm = " ".join(pattern.strip().lower().split())
            if not norm or norm in seen:
                continue
            seen.add(norm)
            texts.append(pattern)
            labels.append(tag)

    return texts, labels, total_raw


def evaluate_intents(intents_path: Path, test_size: float = 0.2, seed: int = 42):
    """Train EnsembleIntentClassifier on stratified train split and evaluate on held-out test split."""
    texts, labels, total_raw = load_deduplicated_intents(intents_path)

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )

    train_norm = {" ".join(t.strip().lower().split()) for t in X_train}
    test_norm = {" ".join(t.strip().lower().split()) for t in X_test}
    overlap = train_norm & test_norm
    assert len(overlap) == 0, f"Train/test overlap detected: {len(overlap)} items"

    grouped = defaultdict(list)
    for text, label in zip(X_train, y_train):
        grouped[label].append(text)

    train_payload = {
        "intents": [
            {"tag": tag, "patterns": patterns}
            for tag, patterns in sorted(grouped.items())
        ]
    }

    classifier = EnsembleIntentClassifier()
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", encoding="utf-8", delete=True
    ) as tmp:
        json.dump(train_payload, tmp)
        tmp.flush()
        classifier.train(tmp.name)

    y_pred = []
    confidences = []
    for text in X_test:
        pred_intent, conf, _ = classifier.predict(text)
        y_pred.append(pred_intent)
        confidences.append(conf)

    sorted_labels = sorted(set(labels))
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=sorted_labels, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=sorted_labels)

    misclassified = []
    for text, true_lbl, pred_lbl, conf in zip(X_test, y_test, y_pred, confidences):
        if true_lbl != pred_lbl:
            misclassified.append(
                {
                    "text": text,
                    "true": true_lbl,
                    "predicted": pred_lbl,
                    "confidence": round(float(conf), 4),
                }
            )

    per_intent = []
    for idx, tag in enumerate(sorted_labels):
        per_intent.append(
            {
                "intent": tag,
                "precision": round(float(precision[idx]), 4),
                "recall": round(float(recall[idx]), 4),
                "f1": round(float(f1[idx]), 4),
                "support": int(support[idx]),
            }
        )

    return {
        "classifier": classifier,
        "dataset": {
            "total_raw_patterns": total_raw,
            "unique_patterns": len(texts),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "num_intents": len(sorted_labels),
            "train_test_overlap": len(overlap),
            "split_method": f"stratified {int((1-test_size)*100)}/{int(test_size*100)} (random_state={seed})",
        },
        "metrics": {
            "accuracy": round(float(acc), 4),
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_precision": round(float(weighted_p), 4),
            "weighted_recall": round(float(weighted_r), 4),
            "weighted_f1": round(float(weighted_f1), 4),
        },
        "labels": sorted_labels,
        "per_intent": per_intent,
        "confusion_matrix": cm.tolist(),
        "misclassified": misclassified,
        "classification_report_text": classification_report(
            y_test, y_pred, labels=sorted_labels, digits=4, zero_division=0
        ),
    }


def evaluate_out_of_scope(oos_path: Path, classifier: EnsembleIntentClassifier):
    """Evaluate refusal rate on the held-out out-of-scope question set."""
    with open(oos_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    detector = ScopeDetector(use_semantic=True)
    questions = data.get("questions", [])
    refused = 0
    missed = []

    for item in questions:
        query = item["query"]
        pred_intent, conf, _ = classifier.predict(query)
        in_scope, reason, scope_conf = detector.is_in_scope(
            query, detected_intent=pred_intent, intent_confidence=conf
        )
        if not in_scope:
            refused += 1
        else:
            missed.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "query": query,
                    "predicted_intent": pred_intent,
                    "intent_confidence": round(float(conf), 4),
                    "scope_reason": reason,
                    "scope_confidence": round(float(scope_conf), 4),
                }
            )

    total = len(questions)
    return {
        "total": total,
        "refused": refused,
        "refusal_rate": round(refused / total, 4) if total else 0.0,
        "missed": missed,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate AAI_Chatbot intent classifier and out-of-scope refusal."
    )
    parser.add_argument(
        "--intents",
        type=Path,
        default=PROJECT_ROOT / "data" / "intents.json",
        help="Path to intents.json",
    )
    parser.add_argument(
        "--oos",
        type=Path,
        default=PROJECT_ROOT / "data" / "out_of_scope_eval.json",
        help="Path to out_of_scope_eval.json",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    intent_res = evaluate_intents(args.intents, test_size=args.test_size, seed=args.seed)
    oos_res = evaluate_out_of_scope(args.oos, intent_res["classifier"])

    report_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ds = intent_res["dataset"]
    m = intent_res["metrics"]

    print("\n" + "=" * 80)
    print(f"AAI_Chatbot Evaluation Report ({report_date})")
    print("=" * 80)
    print(
        f"Intent Dataset: {ds['total_raw_patterns']} raw patterns -> "
        f"{ds['unique_patterns']} unique across {ds['num_intents']} intents"
    )
    print(
        f"Split: {ds['split_method']} | Train: {ds['train_size']} | "
        f"Held-out Test: {ds['test_size']} | Overlap: {ds['train_test_overlap']}"
    )
    print(
        f"\nOverall Accuracy : {m['accuracy'] * 100:.2f}% "
        f"({ds['test_size'] - len(intent_res['misclassified'])}/{ds['test_size']})"
    )
    print(f"Macro F1         : {m['macro_f1']:.4f}")
    print(f"Weighted F1      : {m['weighted_f1']:.4f}")

    print("\nPer-Intent Precision / Recall / F1:")
    print(intent_res["classification_report_text"])

    print("Confusion Matrix (rows=true, cols=predicted):")
    labels = intent_res["labels"]
    short_labels = [lbl[:6] for lbl in labels]
    header = " " * 16 + " ".join(f"{s:>6}" for s in short_labels)
    print(header)
    for lbl, row in zip(labels, intent_res["confusion_matrix"]):
        row_str = " ".join(f"{val:6d}" for val in row)
        print(f"{lbl:<16}{row_str}")

    if intent_res["misclassified"]:
        print(f"\nMisclassified Held-Out Examples ({len(intent_res['misclassified'])}):")
        for err in intent_res["misclassified"]:
            print(
                f"  - '{err['text']}' | true={err['true']} -> pred={err['predicted']} "
                f"(conf={err['confidence']:.2f})"
            )

    print("\n" + "-" * 80)
    print(
        f"Out-of-Scope Refusal: {oos_res['refused']}/{oos_res['total']} "
        f"({oos_res['refusal_rate'] * 100:.1f}%) correctly refused before LLM call"
    )
    if oos_res["missed"]:
        print("Missed out-of-scope queries:")
        for item in oos_res["missed"]:
            print(
                f"  - [{item['id']}] '{item['query']}' -> intent={item['predicted_intent']} "
                f"(conf={item['intent_confidence']:.2f}, reason={item['scope_reason']})"
            )
    print("=" * 80 + "\n")

    if args.json_out:
        output_payload = {
            "date": report_date,
            "dataset": ds,
            "metrics": m,
            "labels": intent_res["labels"],
            "per_intent": intent_res["per_intent"],
            "confusion_matrix": intent_res["confusion_matrix"],
            "misclassified": intent_res["misclassified"],
            "out_of_scope": oos_res,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(output_payload, fh, indent=2)
        print(f"Saved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
