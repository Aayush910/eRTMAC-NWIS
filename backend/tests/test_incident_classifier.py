import random

import pytest

from app.intelligence import incident_classifier as clf

PHRASES = {
    "Lost Circulation": ["total losses to the formation while drilling", "pumped LCM pill after returns were lost",
                         "partial loss of returns, pit volume dropping"],
    "Stuck Pipe": ["string became stuck while tripping out", "pipe stuck, worked free with jars",
                   "overpull and no rotation, fishing considered"],
    "Kick": ["well flowed after pit gain, shut in the BOP", "influx detected, kill mud pumped",
             "gas kick with rising shut-in casing pressure"],
}


FILLER = ["crew", "pump", "shift", "rig", "bit", "mud", "shaker", "tank", "valve", "line", "report", "morning",
          "night", "sandstone", "shale", "limestone", "connection", "survey", "casing", "stand"]


def make_samples(wells=8, per_well=3, seed=1):
    rng = random.Random(seed)
    samples = []
    for w in range(wells):
        for label, phrases in PHRASES.items():
            for _ in range(per_well):
                text = f"NW-{w:03d} at {rng.randint(900, 3000)} m: {rng.choice(phrases)} ({rng.choice(FILLER)} {rng.choice(FILLER)} {rng.choice(FILLER)})"
                samples.append(clf.Sample(text, label, f"NW-{w:03d}"))
    return samples


@pytest.fixture()
def trained(tmp_path):
    pipeline, metadata = clf.train_classifier(make_samples())
    path = clf.save_model(pipeline, metadata, tmp_path / "model.joblib")
    return path, metadata


def test_preprocess_masks_well_codes_and_numbers():
    assert "nw" not in clf.preprocess("NW-007 lost returns at 1650.5 m").replace("wellcode", "")
    assert "1650" not in clf.preprocess("NW-007 lost returns at 1650.5 m")


def test_training_holds_out_whole_wells_and_reports_metrics(trained):
    _, metadata = trained
    m = metadata["metrics"]
    assert "wells held out" in m["split_method"]
    assert m["train_wells"] >= 1 and m["test_wells"] >= 1 and m["train_wells"] + m["test_wells"] == 8
    assert 0 <= m["accuracy"] <= 1 and 0 <= m["macro_f1"] <= 1
    assert m["accuracy"] >= 0.9                                    # easy synthetic classes
    assert set(m["per_class"]) == set(PHRASES)
    assert metadata["warning"]


def test_duplicates_are_removed_before_splitting():
    samples = make_samples() + make_samples()
    _, metadata = clf.train_classifier(samples)
    assert metadata["samples_used"] < metadata["samples_before_dedupe"]


def test_prediction_is_confident_for_clear_text(trained):
    path, _ = trained
    result = clf.predict_incident("Total losses to the formation, pumped LCM pill, returns lost", path=path)
    assert result["incident_type"] == "Lost Circulation" and result["confident"]
    assert result["evidence_terms"] and abs(sum(p["probability"] for p in result["top_predictions"]) - 1) < 1.0


def test_unknown_words_give_uncertain(trained):
    path, _ = trained
    result = clf.predict_incident("Zebra quantum marmalade", path=path)
    assert result["incident_type"] == clf.UNCERTAIN and not result["confident"]
    assert result["best_guess"] in PHRASES and result["uncertain_reason"]


def test_low_confidence_gives_uncertain(tmp_path):
    pipeline, metadata = clf.train_classifier(make_samples(), confidence_threshold=0.999)
    path = clf.save_model(pipeline, metadata, tmp_path / "strict.joblib")
    assert clf.predict_incident("string stuck and losses at once", path=path)["incident_type"] == clf.UNCERTAIN


def test_empty_and_oversized_text_are_rejected(trained):
    path, _ = trained
    with pytest.raises(ValueError):
        clf.predict_incident("   ", path=path)
    with pytest.raises(ValueError):
        clf.predict_incident("x" * (clf.MAX_TEXT_CHARS + 1), path=path)


def test_too_little_or_single_class_data_is_refused():
    with pytest.raises(clf.InsufficientDataError):
        clf.train_classifier(make_samples(wells=1, per_well=1)[:5])
    one_class = [clf.Sample(f"lost returns number {i} unique {i * 7}", "Kick", f"NW-{i % 5}") for i in range(30)]
    with pytest.raises(clf.InsufficientDataError):
        clf.train_classifier(one_class)


def test_missing_model_raises(tmp_path):
    with pytest.raises(clf.ModelNotTrainedError):
        clf.load_model(tmp_path / "nothing.joblib")


# ---------- API ----------
def test_api_flow(client, db, tmp_path, monkeypatch):
    monkeypatch.setattr(clf, "MODEL_PATH", tmp_path / "api_model.joblib")
    clf._cache.clear()
    assert client.post("/intelligence/classify-incident", json={"text": "lost returns"}).status_code == 409
    assert client.get("/intelligence/classifier").status_code == 409
    assert client.post("/intelligence/classify-incident", json={"text": ""}).status_code == 422

    # No documents are indexed in this test database, so there is nothing to train on: a clear 422.
    response = client.post("/intelligence/classifier/train", json={})
    assert response.status_code == 422

    pipeline, metadata = clf.train_classifier(make_samples())
    clf.save_model(pipeline, metadata)
    reply = client.post("/intelligence/classify-incident", json={"text": "pipe stuck, worked free with jars"})
    assert reply.status_code == 200 and reply.json()["incident_type"] == "Stuck Pipe"
    assert client.get("/intelligence/classifier").json()["metrics"]["accuracy"] >= 0.9
