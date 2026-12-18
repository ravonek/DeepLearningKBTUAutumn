"""Readiness gate stays BLOCKED in every unsafe situation; freeze manifest; audit overlap."""
import copy
import json

import pandas as pd
import pytest

import scripts.check_ready as cr
from scripts.audit import overlap_check, pii_checks_for_test
from scripts.freeze_test import build_manifest
from src.checks import sha256_file
from src.data import TEST_COLUMNS, load_yaml

REAL = load_yaml("configs/data.yaml")


@pytest.fixture
def gate(tmp_path, monkeypatch):
    """check_ready() pointed at files in tmp_path instead of data/test/."""
    cfg = copy.deepcopy(REAL)
    cfg["paths"].update(test=str(tmp_path / "test.csv"),
                        test_manifest=str(tmp_path / "test_manifest.json"),
                        audit_dir=str(tmp_path / "audits"))
    monkeypatch.setattr(cr, "load_yaml", lambda path: cfg)
    return tmp_path


def write_test(path, n, languages=("ru", "kz")):
    """A synthetic test file with n rows (unit-test fixture only)."""
    rows = [{"id": f"t{i}", "text": f"отзыв номер {i}", "language": languages[i % len(languages)],
             "label": "positive", "label_id": "0", "platform": "x", "source_url": "",
             "date_collected": "2026-12-01"} for i in range(n)]
    pd.DataFrame(rows, columns=TEST_COLUMNS).to_csv(path, index=False)


def test_blocked_without_test_file(gate):
    ready, reasons, _ = cr.check_ready(write_record=False)
    assert not ready and "does not exist" in reasons[0]


def test_blocked_without_manifest_and_too_small(gate):
    write_test(gate / "test.csv", 5, languages=("ru",))
    ready, reasons, _ = cr.check_ready(write_record=False)
    text = " ".join(reasons)
    assert not ready
    assert "manifest missing" in text and "need >=" in text and "no 'kz'" in text
    assert "no audit" in text


def test_blocked_when_test_changed_after_freezing(gate):
    write_test(gate / "test.csv", 120)
    (gate / "test_manifest.json").write_text(json.dumps({"sha256": "0" * 64}))
    ready, reasons, _ = cr.check_ready(write_record=False)
    assert not ready and any("checksum differs" in r for r in reasons)


def test_blocked_when_audit_is_for_another_file(gate):
    write_test(gate / "test.csv", 120)
    sha = sha256_file(gate / "test.csv")
    (gate / "test_manifest.json").write_text(json.dumps({"sha256": sha}))
    (gate / "audits").mkdir()
    (gate / "audits" / "audit.json").write_text(json.dumps(
        {"test_sha256": "1" * 64, "checks": [{"name": "x", "status": "FAIL"}]}))
    ready, reasons, _ = cr.check_ready(write_record=False)
    text = " ".join(reasons)
    assert not ready and "different test.csv" in text and "FAIL checks: x" in text


def test_manifest_counts(tmp_path):
    write_test(tmp_path / "test.csv", 10)
    df = pd.read_csv(tmp_path / "test.csv", dtype=str, keep_default_na=False)
    m = build_manifest(tmp_path / "test.csv", df)
    assert m["rows"] == 10 and m["languages"] == {"ru": 5, "kz": 5}
    assert m["sha256"] == sha256_file(tmp_path / "test.csv")


def test_overlap_with_training_data_fails_but_short_public_match_warns():
    test = pd.DataFrame({"id": ["t1", "t2"], "text": ["Керемет!", "Курьер так и не привёз заказ"]})
    cands = []
    leak = overlap_check("test_vs_train", test, ["курьер так и не привёз заказ"], ["tr1"], cands, True)
    assert leak["status"] == "FAIL"
    public = overlap_check("test_vs_pool", test, ["керемет"], ["p1"], cands, False)
    assert public["status"] == "WARN"      # 1-word generic text: WARN, does not block training
    listed = [c for c in cands if c["check"] == "test_vs_pool"]
    assert [(c["a_id"], c["match"], c["severity"]) for c in listed] == [("t1", "normalized", "WARN")]


def test_short_exact_match_with_training_data_still_fails():
    """Train/validation are what the model learned from: even a short identical text is leakage."""
    test = pd.DataFrame({"id": ["t1"], "text": ["Отлично"]})
    cands = []
    assert overlap_check("test_vs_train", test, ["Отлично"], ["tr1"], cands, True)["status"] == "FAIL"
    assert cands[0]["match"] == "exact" and cands[0]["severity"] == "FAIL"


def test_long_public_match_fails_and_near_matches_are_capped():
    long_text = "Курьер привёз коробку мятой и товар внутри был разбит"
    test = pd.DataFrame({"id": ["t1", "t2"], "text": [long_text, "Жақсы"]})
    others = ["жақсы!", "жақсы!!", "Жақсы.", "жақсы ...", "жақсы!!!", long_text + "!"]
    cands = []
    res = overlap_check("test_vs_kazsandra_all_domains", test, others,
                        [f"k{i}" for i in range(len(others))], cands, False)
    assert res["status"] == "FAIL"
    long_rows = [c for c in cands if c["a_id"] == "t1"]
    assert long_rows and all(c["severity"] == "FAIL" for c in long_rows)
    short_rows = [c for c in cands if c["a_id"] == "t2"]
    assert all(c["severity"] == "WARN" for c in short_rows)
    assert short_rows[0]["match"] == "normalized"
    assert len(short_rows) <= 1 + 3               # first exact/normalized + at most 3 near
    assert short_rows[0]["n_matches"] >= 5        # but the total number of matches is kept


def test_pii_listing_gives_every_hit_with_row_id():
    test = pd.DataFrame({"id": ["t1", "t2", "t3"],
                         "text": ["Курьер Асан опоздал, звоните +7 701 123 45 67",
                                  "Номер заказа 123456789, ул. Абая 10",
                                  "Тауар жақсы. Рахмет!"]})
    rows, hits = pii_checks_for_test(test)
    status = {r["name"]: r["status"] for r in rows}
    assert status == {"test_personal_data": "FAIL", "test_possible_names_addresses": "WARN"}
    kinds = {(h["id"], h["kind"]) for h in hits}
    assert {("t1", "phone"), ("t1", "name_after_role"), ("t2", "order_number"),
            ("t2", "address")} <= kinds
    assert not any(h["id"] == "t3" for h in hits)
    # the committed audit shows ids and kinds only, never the matched text
    assert all("Асан" not in str(r["detail"]) for r in rows)
