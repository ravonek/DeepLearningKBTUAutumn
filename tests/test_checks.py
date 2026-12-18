"""Validation, duplicates, leakage, checksum, personal-data scan."""
from src.checks import (cross_overlap, exact_duplicates, near_duplicates, normalized_duplicates,
                        pii_scan, sha256_file, validate_rows)
from src.data import TRAIN_COLUMNS

LANGS = ["ru", "kz", "mix"]


def test_valid_fixture_has_no_problems(tiny, labels):
    problems = validate_rows(tiny.astype(str), TRAIN_COLUMNS, labels, LANGS)
    assert not any(problems.values())


def test_invalid_label_language_and_missing_text(tiny, labels):
    df = tiny.astype(str).copy()
    df.loc[0, "label"] = "great"
    df.loc[1, "language"] = "en"
    df.loc[2, "text"] = "  "
    p = validate_rows(df, TRAIN_COLUMNS, labels, LANGS)
    assert p["bad_label"] == ["fx_00"]
    assert p["bad_language"] == ["fx_01"]
    assert p["empty_text"] == ["fx_02"]


def test_label_id_mismatch_and_duplicate_ids(tiny, labels):
    df = tiny.astype(str).copy()
    df.loc[0, "label_id"] = "3"          # positive must be 0
    df.loc[5, "id"] = df.loc[4, "id"]
    p = validate_rows(df, TRAIN_COLUMNS, labels, LANGS)
    assert p["label_id_mismatch"] == ["fx_00"]
    assert p["duplicate_ids"] == ["fx_04"]


def test_missing_column_is_reported(tiny, labels):
    p = validate_rows(tiny.drop(columns=["language"]), TRAIN_COLUMNS, labels, LANGS)
    assert p["missing_columns"] == ["language"]


def test_exact_normalized_and_near_duplicates():
    texts = ["Прислали не тот цвет", "прислали НЕ тот цвет!!", "Прислали не тот цвет.",
             "Прислали не тот цвет", "Совсем другой отзыв про доставку"]
    assert [0, 3] in exact_duplicates(texts)
    assert any(len(g) == 4 for g in normalized_duplicates(texts))
    near = near_duplicates(["Коробка пришла мятая и порванная"], ["Коробка пришла мятая и порвана"])
    assert near and near[0][2] >= 90


def test_cross_overlap_finds_leak_from_test_into_train():
    test = ["Жеткізу кешігіп келді", "Уникальный отзыв"]
    train = ["Өте жақсы", "жеткізу кешігіп келді!"]
    res = cross_overlap(test, train)
    assert (0, 1) in res["normalized"]
    assert all(i != 1 for i, _ in res["normalized"])


def test_checksum_changes_when_file_changes(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("id,text\n1,a\n", encoding="utf-8")
    before = sha256_file(f)
    f.write_text("id,text\n1,b\n", encoding="utf-8")
    assert sha256_file(f) != before and len(before) == 64


def test_pii_scan_finds_phone_and_email_only():
    hits = pii_scan(["звоните +7 701 123 45 67", "почта a.b@mail.kz", "Сапасы жақсы, 5 жұлдыз"])
    kinds = {(pos, kind) for pos, kind, _ in hits}
    assert (0, "phone") in kinds and (1, "email") in kinds
    assert not any(pos == 2 for pos, _ in kinds)
