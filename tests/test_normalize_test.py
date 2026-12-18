"""normalize_test.py: mapping, label_id filling, problem reporting, refusal after freezing."""
import pandas as pd

from scripts.normalize_test import canonical, main, normalize_frame
from src.data import TEST_COLUMNS

LABELS = ["positive", "quality_problem", "delivery_problem", "wrong_item"]
LANGS = ["ru", "kz", "mix"]


def owner_rows():
    """Four rows written the way a person fills a spreadsheet (synthetic placeholders)."""
    return pd.DataFrame({
        "id": ["test_0001", " test_0002", "test_0003", "test_0004"],
        "text": [" placeholder one ", "placeholder two", "placeholder three", "placeholder four"],
        "language": ["RU", "KZ ", "MIX", "kz"],
        "label": ["Positive", "Quality Problem", "Delivery Problem", " Wrong Item"],
        "label_id": ["", "", "2", ""],
        "platform": ["Kaspi.kz", "Sulpak.kz", "Technodom.kz", "Halyk Market"],
        "source_url": ["", "", "", ""], "date_collected": ["2026-12-18"] * 4,
    })


def test_canonical():
    assert canonical(" Quality Problem ") == "quality_problem"
    assert canonical("WRONG-ITEM") == "wrong_item"
    assert canonical("MIX") == "mix"


def test_normalize_maps_codes_and_fills_label_id():
    out, changes, problems = normalize_frame(owner_rows(), LABELS, LANGS)
    assert problems == {}
    assert out["language"].tolist() == ["ru", "kz", "mix", "kz"]
    assert out["label"].tolist() == LABELS
    assert out["label_id"].tolist() == ["0", "1", "2", "3"]
    assert out["id"].iat[1] == "test_0002" and out["text"].iat[0] == "placeholder one"
    assert list(out.columns) == TEST_COLUMNS
    assert changes["labels_changed"] == 4 and changes["label_ids_filled"] == 3


def test_problems_are_reported_not_guessed():
    df = owner_rows()
    df.loc[0, "label"] = "Price"                 # not a class
    df.loc[1, "language"] = "EN"                 # not a language
    df.loc[2, "label_id"] = "0"                  # contradicts Delivery Problem (2)
    df.loc[3, "id"] = "test_0001"                # duplicate id
    df.loc[3, "platform"] = " "
    _, _, problems = normalize_frame(df, LABELS, LANGS)
    assert set(problems) == {"unknown_label", "unknown_language", "label_id_conflict",
                             "duplicate_ids", "empty_platform"}
    assert problems["duplicate_ids"] == ["test_0001"]


def test_main_writes_semicolon_bom_file_and_keeps_backup(tmp_path):
    test, backup = tmp_path / "test.csv", tmp_path / "backup.csv"
    owner_rows().to_csv(test, index=False, sep=";", encoding="utf-8-sig")
    original = test.read_bytes()
    assert main(["--test", str(test), "--manifest", str(tmp_path / "m.json"),
                 "--backup", str(backup), "--check"]) == 0
    assert test.read_bytes() == original           # --check writes nothing
    assert main(["--test", str(test), "--manifest", str(tmp_path / "m.json"),
                 "--backup", str(backup)]) == 0
    assert backup.read_bytes() == original
    written = pd.read_csv(test, dtype=str, keep_default_na=False)
    assert written.columns[0] == "id" and written["label_id"].tolist() == ["0", "1", "2", "3"]


def test_main_writes_nothing_when_problems(tmp_path):
    test = tmp_path / "test.csv"
    df = owner_rows()
    df.loc[0, "label"] = "Price"
    df.to_csv(test, index=False)
    before = test.read_bytes()
    assert main(["--test", str(test), "--manifest", str(tmp_path / "m.json"),
                 "--backup", str(tmp_path / "b.csv")]) == 1
    assert test.read_bytes() == before and not (tmp_path / "b.csv").exists()


def test_main_refuses_after_freeze(tmp_path):
    test, manifest = tmp_path / "test.csv", tmp_path / "test_manifest.json"
    owner_rows().to_csv(test, index=False)
    manifest.write_text("{}")
    before = test.read_bytes()
    assert main(["--test", str(test), "--manifest", str(manifest),
                 "--backup", str(tmp_path / "b.csv")]) == 1
    assert test.read_bytes() == before


def excel_export_bytes():
    """The owner's Excel export format, synthetic placeholders: ';', BOM, CRLF, DD.MM.YYYY,
    no date_collected, product_name/review_date extras, a line break inside a quoted text."""
    rows = [
        "id;platform;product_name;review_date;source_url;text;language;label;label_id;note",
        'CAND_001;Kaspi.kz;product a;07.01.2025;;"placeholder one\nsecond line";KZ;Positive;0;x',
        "CAND_002;Sulpak.kz;product b;20.05.2025;;placeholder two;RU;Wrong Item;3;y",
        "CAND_003;Halyk Market;product c;27.05.2025;;placeholder three;MIX;Delivery Problem;2;z",
    ]
    return "\ufeff".encode() + "\r\n".join(rows).encode("utf-8") + b"\r\n"


def test_excel_export_is_converted_to_standard_csv(tmp_path):
    src, out = tmp_path / "export.csv", tmp_path / "test.csv"
    src.write_bytes(excel_export_bytes())
    original = src.read_bytes()
    code = main(["--input", str(src), "--out", str(out), "--date-collected", "2026-12-18",
                 "--manifest", str(tmp_path / "m.json"), "--backup", str(tmp_path / "b.csv")])
    assert code == 0
    assert src.read_bytes() == original                 # the input is never changed
    assert not (tmp_path / "b.csv").exists()            # no backup needed: input not overwritten
    raw = out.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
    assert raw.split(b"\n")[0] == (",".join(TEST_COLUMNS + ["review_date", "product_name"])).encode()
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert df["review_date"].tolist() == ["2025-01-07", "2025-05-20", "2025-05-27"]
    assert df["date_collected"].tolist() == ["2026-12-18"] * 3
    assert df["language"].tolist() == ["kz", "ru", "mix"]
    assert df["label"].tolist() == ["positive", "wrong_item", "delivery_problem"]
    assert df["label_id"].tolist() == ["0", "3", "2"]
    assert df["text"].iat[0] == "placeholder one\nsecond line"   # text kept, only line ends unified
    assert "note" not in df.columns                               # extra column reported and dropped


def test_bad_date_and_missing_date_collected_are_problems(tmp_path):
    src = tmp_path / "export.csv"
    src.write_bytes(excel_export_bytes().replace(b"20.05.2025", b"31.02.2025"))
    args = ["--input", str(src), "--out", str(tmp_path / "t.csv"), "--manifest",
            str(tmp_path / "m.json"), "--backup", str(tmp_path / "b.csv")]
    assert main(args + ["--date-collected", "2026-12-18"]) == 1      # 31.02 is not a date
    src.write_bytes(excel_export_bytes())
    assert main(args) == 1                                           # no date_collected at all
    assert not (tmp_path / "t.csv").exists()
