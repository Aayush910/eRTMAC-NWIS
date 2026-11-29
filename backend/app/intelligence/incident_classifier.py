"""Incident-type classifier: TF-IDF features + Logistic Regression (scikit-learn).

Predicts which kind of drilling incident a passage describes (Lost Circulation, Stuck Pipe, ...).

Honest-evaluation choices
  * Well codes and numbers are masked, so the model cannot memorise "NW-003" or a depth.
  * The test set holds out WHOLE WELLS (grouped split). Passages from one well are near-identical, so a random
    split would leak and inflate every score.
  * Identical passages are removed before splitting.
  * Metrics come from the held-out wells only. The saved model is then refitted on all data.
  * Low-confidence predictions are returned as "Uncertain" instead of a guess.
  * Labels come from the structured incident records, matched to document passages by well code and depth.

Usage (from the backend folder):
    python -m app.intelligence.incident_classifier train
    python -m app.intelligence.incident_classifier predict "Total losses at 1650 m, pumped LCM pill"
    python -m app.intelligence.incident_classifier info
"""
import argparse
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

# backend/app/intelligence/incident_classifier.py -> backend/data/models/
MODEL_PATH = Path(os.environ.get(
    "INCIDENT_MODEL_PATH", Path(__file__).resolve().parents[2] / "data" / "models" / "incident_classifier.joblib"))

DEFAULT_CONFIDENCE = 0.50   # below this the answer is "Uncertain"
UNCERTAIN = "Uncertain"
MIN_SAMPLES = 12
MAX_TEXT_CHARS = 20000
SYNTHETIC_WARNING = (
    "Scores measured on synthetic, template-generated reports are optimistic: the wording is repetitive and the "
    "classes are easy to separate. They show that the pipeline works, not how it will perform on real reports.")

_WELL_CODE = re.compile(r"\bnw-?\d+\b")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_STOP_WORDS = sorted(ENGLISH_STOP_WORDS | {"wellcode", "num"})


class InsufficientDataError(ValueError):
    """Not enough labelled passages to train."""


class ModelNotTrainedError(RuntimeError):
    """No saved model was found."""


@dataclass
class Sample:
    text: str
    label: str
    group: str   # the well code: samples of one well are never split between train and test


def preprocess(text: str) -> str:
    """Lower-case, then mask well codes and numbers (module-level so the saved model can be unpickled)."""
    text = _WELL_CODE.sub(" wellcode ", text.lower())
    return _NUMBER.sub(" num ", text)


def make_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2), sublinear_tf=True,
                                  stop_words=_STOP_WORDS, min_df=1)),
        ("clf", LogisticRegression(C=5.0, class_weight="balanced", max_iter=2000)),
    ])


# ---------------------------------------------------------------- training data
def _dedupe(samples: list[Sample]) -> list[Sample]:
    seen, kept = set(), []
    for sample in samples:
        key = (" ".join(preprocess(sample.text).split()), sample.label)
        if key not in seen:
            seen.add(key)
            kept.append(sample)
    return kept


def build_training_samples(db, *, page: Optional[int] = 3, include_descriptions: bool = False):
    """Label document passages with the incident recorded for the same well and depth.

    `page` is the report page that holds the incident narrative (3 in the synthetic reports); None uses all pages.
    A passage that matches two different incident types is skipped, because this is a single-label classifier.
    Returns (samples, stats).
    """
    from sqlalchemy import select
    from sqlalchemy.orm import selectinload

    from app.database.models import Document, DocumentChunk, Incident

    index: dict[tuple, set] = {}
    incidents = db.scalars(select(Incident).options(selectinload(Incident.well))).all()
    for incident in incidents:
        if incident.well is not None and incident.depth_start is not None:
            index.setdefault((incident.well.well_code, round(float(incident.depth_start), 1)), set()).add(
                incident.incident_type)

    stmt = select(DocumentChunk).where(
        DocumentChunk.well_code.is_not(None),
        DocumentChunk.document_id.in_(select(Document.id).where(Document.status == "indexed")))
    if page is not None:
        stmt = stmt.where(DocumentChunk.page_number == page)

    stats = Counter()
    samples: list[Sample] = []
    for chunk in db.scalars(stmt):
        stats["chunks_seen"] += 1
        if chunk.depth_start is None or not (chunk.content or "").strip():
            stats["no_depth_or_text"] += 1
            continue
        types = index.get((chunk.well_code, round(float(chunk.depth_start), 1)))
        if not types:
            stats["no_matching_incident"] += 1
        elif len(types) > 1:
            stats["ambiguous_skipped"] += 1
        else:
            samples.append(Sample(chunk.content, next(iter(types)), chunk.well_code))
            stats["labelled"] += 1

    if include_descriptions and hasattr(Incident, "description"):
        for incident in incidents:
            text = (getattr(incident, "description", None) or "").strip()
            if incident.well is not None and len(text) >= 20:
                samples.append(Sample(text, incident.incident_type, incident.well.well_code))
                stats["from_incident_descriptions"] += 1
    stats["incident_records"] = len(incidents)
    return samples, dict(stats)


# ---------------------------------------------------------------- training and evaluation
def _split(texts, labels, groups, test_size, seed):
    """Hold out whole wells. Try a few seeds so the training part still contains every class."""
    indices = np.arange(len(texts))
    all_labels = set(labels)
    if len(set(groups)) >= 4:
        for offset in range(25):
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed + offset)
            train_idx, test_idx = next(splitter.split(indices, labels, groups))
            if set(labels[i] for i in train_idx) == all_labels and len(set(labels[i] for i in test_idx)) >= 2:
                return train_idx, test_idx, "wells held out (grouped split)"
        return train_idx, test_idx, "wells held out (grouped split; some class missing from one side)"
    try:
        train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=seed, stratify=labels)
    except ValueError:
        train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=seed)
    return train_idx, test_idx, "random split (fewer than 4 wells; optimistic because of near-duplicate text)"


def _macro_f1(true, pred) -> float:
    labels = sorted(set(true) | set(pred))
    return float(f1_score(true, pred, labels=labels, average="macro", zero_division=0))


def _cross_validate(texts, labels, groups, seed) -> Optional[dict]:
    n_groups = len(set(groups))
    if n_groups < 3:
        return None
    scores = []
    for train_idx, test_idx in GroupKFold(n_splits=min(5, n_groups)).split(texts, labels, groups):
        if len(set(labels[i] for i in train_idx)) < 2:
            continue
        model = make_pipeline().fit([texts[i] for i in train_idx], [labels[i] for i in train_idx])
        scores.append(_macro_f1([labels[i] for i in test_idx], model.predict([texts[i] for i in test_idx])))
    if not scores:
        return None
    return {"folds": len(scores), "macro_f1_mean": round(float(np.mean(scores)), 4),
            "macro_f1_std": round(float(np.std(scores)), 4)}


def train_classifier(samples: list[Sample], *, test_size: float = 0.25, seed: int = 42,
                     confidence_threshold: float = DEFAULT_CONFIDENCE, label_source: str = "") -> tuple[Pipeline, dict]:
    """Evaluate on held-out wells, then refit on everything. Returns (pipeline, metadata)."""
    raw_count = len(samples)
    samples = _dedupe(samples)
    if len(samples) < MIN_SAMPLES:
        raise InsufficientDataError(
            f"Only {len(samples)} distinct labelled passages were found; at least {MIN_SAMPLES} are needed. "
            "Ingest and index the synthetic reports first (Stages 4-5).")
    counts = Counter(s.label for s in samples)
    if len(counts) < 2:
        raise InsufficientDataError(f"Only one incident type ({next(iter(counts))}) was found; need at least two.")

    texts = [s.text for s in samples]
    labels = [s.label for s in samples]
    groups = [s.group for s in samples]
    train_idx, test_idx, split_method = _split(texts, labels, groups, test_size, seed)
    x_train, y_train = [texts[i] for i in train_idx], [labels[i] for i in train_idx]
    x_test, y_test = [texts[i] for i in test_idx], [labels[i] for i in test_idx]

    evaluation_model = make_pipeline().fit(x_train, y_train)
    predicted = list(evaluation_model.predict(x_test))
    classes = sorted(counts)
    majority = Counter(y_train).most_common(1)[0][0]
    report = classification_report(y_test, predicted, labels=classes, output_dict=True, zero_division=0)

    # How often does the model stay confident, and how accurate is it when it does?
    confidence = evaluation_model.predict_proba(x_test).max(axis=1)
    kept = confidence >= confidence_threshold
    kept_accuracy = (float(np.mean(np.array(predicted)[kept] == np.array(y_test)[kept])) if kept.any() else None)

    metrics = {
        "split_method": split_method,
        "n_train": len(x_train), "n_test": len(x_test),
        "train_wells": len(set(groups[i] for i in train_idx)), "test_wells": len(set(groups[i] for i in test_idx)),
        "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "macro_f1": round(_macro_f1(y_test, predicted), 4),
        "weighted_f1": round(float(f1_score(y_test, predicted, average="weighted", zero_division=0)), 4),
        "majority_class_baseline_accuracy": round(float(np.mean([y == majority for y in y_test])), 4),
        "coverage_at_threshold": round(float(kept.mean()), 4),
        "accuracy_when_confident": None if kept_accuracy is None else round(kept_accuracy, 4),
        "per_class": {c: {k: round(float(report[c][k]), 4) for k in ("precision", "recall", "f1-score")}
                      | {"support": int(report[c]["support"])} for c in classes},
        "confusion_matrix": {"labels": classes,
                             "matrix": confusion_matrix(y_test, predicted, labels=classes).tolist()},
        "cross_validation": _cross_validate(texts, labels, groups, seed),
    }

    final_model = make_pipeline().fit(texts, labels)
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "labels": classes, "class_counts": dict(counts),
        "samples_before_dedupe": raw_count, "samples_used": len(samples),
        "confidence_threshold": confidence_threshold, "label_source": label_source,
        "metrics": metrics, "warning": SYNTHETIC_WARNING,
        "note": "Metrics are from the held-out wells; the saved model was refitted on all samples.",
    }
    return final_model, metadata


def save_model(pipeline: Pipeline, metadata: dict, path: Optional[Path] = None) -> Path:
    path = Path(path or MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, path)
    path.with_suffix(".metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _cache.clear()
    return path


def train_from_database(db, *, page: Optional[int] = 3, include_descriptions: bool = False, test_size: float = 0.25,
                        seed: int = 42, confidence_threshold: float = DEFAULT_CONFIDENCE) -> dict:
    samples, stats = build_training_samples(db, page=page, include_descriptions=include_descriptions)
    if not samples:
        raise InsufficientDataError(
            f"No document passages could be matched to incident records ({stats}). Ingest and index the synthetic "
            "reports first, or use page=None if the incident text is not on page 3.")
    source = ("document passages matched to incident records by well code and depth"
              + (f" (page {page})" if page is not None else " (all pages)"))
    pipeline, metadata = train_classifier(samples, test_size=test_size, seed=seed,
                                          confidence_threshold=confidence_threshold, label_source=source)
    metadata["data_stats"] = stats
    save_model(pipeline, metadata)
    return metadata


# ---------------------------------------------------------------- prediction
_cache: dict = {}


def load_model(path: Optional[Path] = None) -> dict:
    path = Path(path or MODEL_PATH)
    if not path.exists():
        raise ModelNotTrainedError("The incident classifier has not been trained yet. Train it first "
                                   "(POST /intelligence/classifier/train, or python -m app.intelligence.incident_classifier train).")
    stamp = path.stat().st_mtime
    if _cache.get("key") != (str(path), stamp):
        _cache.clear()
        _cache.update(key=(str(path), stamp), bundle=joblib.load(path))   # only ever load a file this app wrote
    return _cache["bundle"]


def predict_incident(text: str, *, top_n: int = 3, path: Optional[Path] = None) -> dict:
    text = (text or "").strip()
    if not text:
        raise ValueError("The text is empty.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"The text is longer than {MAX_TEXT_CHARS} characters.")
    bundle = load_model(path)
    pipeline, metadata = bundle["pipeline"], bundle["metadata"]
    tfidf, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]

    features = tfidf.transform([text])
    known_terms = int(features.nnz)
    probabilities = pipeline.predict_proba([text])[0]
    classes = list(clf.classes_)
    order = np.argsort(-probabilities)
    top = [{"incident_type": classes[i], "probability": round(float(probabilities[i]), 4)} for i in order[:top_n]]
    best = classes[order[0]]
    threshold = float(metadata.get("confidence_threshold", DEFAULT_CONFIDENCE))

    reason = None
    if known_terms == 0:
        reason = "None of the words in the text were seen in training."
    elif top[0]["probability"] < threshold:
        reason = f"The best match ({best}, {top[0]['probability']:.0%}) is below the {threshold:.0%} confidence threshold."

    # Words that pushed the decision towards the best class (coefficient x TF-IDF weight).
    coefficients = clf.coef_[0] if len(classes) == 2 and best == classes[1] else (
        -clf.coef_[0] if len(classes) == 2 else clf.coef_[classes.index(best)])
    names = tfidf.get_feature_names_out()
    coo = features.tocoo()
    contributions = sorted(((float(v * coefficients[c]), names[c]) for c, v in zip(coo.col, coo.data)), reverse=True)
    evidence = [{"term": term, "weight": round(weight, 4)} for weight, term in contributions[:5] if weight > 0]

    return {
        "incident_type": UNCERTAIN if reason else best,
        "best_guess": best,
        "confidence": top[0]["probability"],
        "confident": reason is None,
        "uncertain_reason": reason,
        "top_predictions": top,
        "evidence_terms": evidence,
        "known_terms": known_terms,
        "model_trained_at": metadata.get("trained_at"),
        "note": "A statistical guess from word patterns, not a verified diagnosis. Check the source text.",
    }


def model_info(path: Optional[Path] = None) -> dict:
    return load_model(path)["metadata"]


# ---------------------------------------------------------------- command line
def _print_metrics(metadata: dict) -> None:
    m = metadata["metrics"]
    print(f"\nTrained {metadata['trained_at']}  |  {metadata['samples_used']} passages "
          f"({metadata['samples_before_dedupe']} before removing duplicates)")
    print(f"Classes: {metadata['class_counts']}")
    print(f"Split: {m['split_method']}  (train {m['n_train']} / test {m['n_test']}, "
          f"test wells {m['test_wells']})")
    print(f"\nAccuracy {m['accuracy']:.3f}   macro-F1 {m['macro_f1']:.3f}   weighted-F1 {m['weighted_f1']:.3f}"
          f"   (majority-class baseline accuracy {m['majority_class_baseline_accuracy']:.3f})")
    if m["cross_validation"]:
        cv = m["cross_validation"]
        print(f"Cross-validation by well: macro-F1 {cv['macro_f1_mean']:.3f} +/- {cv['macro_f1_std']:.3f} ({cv['folds']} folds)")
    print(f"At the {metadata['confidence_threshold']:.0%} confidence threshold the model answers "
          f"{m['coverage_at_threshold']:.0%} of test passages (accuracy {m['accuracy_when_confident']}).")
    print(f"\n{'class':<24}{'precision':>10}{'recall':>8}{'f1':>8}{'support':>9}")
    for label, row in m["per_class"].items():
        print(f"{label:<24}{row['precision']:>10.3f}{row['recall']:>8.3f}{row['f1-score']:>8.3f}{row['support']:>9}")
    print("\nConfusion matrix (rows = true, columns = predicted):")
    labels = m["confusion_matrix"]["labels"]
    print(" " * 24 + "".join(f"{l[:9]:>10}" for l in labels))
    for label, row in zip(labels, m["confusion_matrix"]["matrix"]):
        print(f"{label:<24}" + "".join(f"{v:>10}" for v in row))
    print(f"\nNOTE: {metadata['warning']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Incident classifier")
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="train from the database and save the model")
    train.add_argument("--any-page", action="store_true", help="use passages from all pages (default: page 3)")
    train.add_argument("--page", type=int, default=3)
    train.add_argument("--with-descriptions", action="store_true", help="also use incident record descriptions")
    train.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE)
    predict = sub.add_parser("predict", help="classify a piece of text")
    predict.add_argument("text")
    sub.add_parser("info", help="show the saved model's metrics")
    args = parser.parse_args()

    if args.command == "train":
        from app.database.connection import SessionLocal
        with SessionLocal() as db:
            metadata = train_from_database(db, page=None if args.any_page else args.page,
                                           include_descriptions=args.with_descriptions,
                                           confidence_threshold=args.threshold)
        print(f"Data: {metadata['data_stats']}")
        _print_metrics(metadata)
        print(f"\nSaved to {MODEL_PATH}")
    elif args.command == "predict":
        result = predict_incident(args.text)
        print(json.dumps(result, indent=2))
    else:
        _print_metrics(model_info())


if __name__ == "__main__":
    main()
