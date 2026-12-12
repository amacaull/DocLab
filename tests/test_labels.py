from doclab import labels


def test_labels_file_matches_questions():
    rows = labels.load(labels.LABELS)
    ids = {q.id for q in labels.evalset.load()}
    assert rows and all(r["id"] in ids and isinstance(r["label"], bool) for r in rows)


def test_agreement_report():
    report = labels.agreement(labels.LABELS)
    assert "regex vs labels" in report


def test_blind_then_adjudicate(tmp_path, monkeypatch):
    rows = [r for r in labels.load(labels.LABELS) if labels.split_of(r["id"]) == "test"][:3]
    labels.save(tmp_path / "x.jsonl", rows)
    monkeypatch.setattr(labels, "LABEL_DIR", tmp_path)
    monkeypatch.setattr(labels, "BLIND_DIR", tmp_path / "blind")
    # second annotator: flips the first answer, agrees on the others
    keys = iter(
        ["f" if rows[0]["label"] else "t", "", "t" if rows[1]["label"] else "f", ""]
        + ["t" if rows[2]["label"] else "f", ""]
    )
    monkeypatch.setattr("builtins.input", lambda *_: next(keys))
    labels.blind("test")
    assert len(labels.load(tmp_path / "blind" / "x.jsonl")) == 3
    keys = iter(["2"])
    labels.adjudicate("test")
    final = labels.load(tmp_path / "x.jsonl")
    assert final[0]["label"] != rows[0]["label"] and final[0]["reviewed"]
    assert labels.load(tmp_path / "blind" / "x.jsonl")[0]["first"] == rows[0]["label"]
    keys = iter([])
    labels.adjudicate("test")  # nothing left to settle
