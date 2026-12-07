from doclab import labels


def test_labels_file_matches_questions():
    rows = labels.load(labels.LABELS)
    ids = {q.id for q in labels.evalset.load()}
    assert rows and all(r["id"] in ids and isinstance(r["label"], bool) for r in rows)


def test_agreement_report():
    report = labels.agreement(labels.LABELS)
    assert "regex vs labels" in report
