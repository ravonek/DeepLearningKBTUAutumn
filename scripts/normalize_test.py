"""Clean up the owner's test file before freezing it. RUN BY THE OWNER ONLY, before freeze_test.py.

Usage:  python scripts/normalize_test.py           # fix data/test/test.csv in place
        python scripts/normalize_test.py --check   # only report, change nothing
        python scripts/normalize_test.py --input data/test/<excel export>.csv \
            --out data/test/test.csv --date-collected 2026-12-18

What it changes (nothing else, review texts are never reworded):
  - trims spaces at the start/end of every cell;
  - language  RU / KZ / MIX            -> ru / kz / mix;
  - label     "Positive", "Quality Problem", "Delivery Problem", "Wrong Item"
                                       -> positive / quality_problem / delivery_problem / wrong_item;
  - label_id  filled from configs/labels.yaml (the single source of the label order);
  - dates     review_date / date_collected written as DD.MM.YYYY -> YYYY-MM-DD;
              a missing or empty date_collected is filled from --date-collected;
  - line ends CRLF inside cells -> LF;
  - reads Excel's "CSV UTF-8" (BOM, CRLF) and ';'-separated files and writes plain UTF-8
    with ',' and LF, no BOM: the schema columns plus review_date and product_name.
It reports every problem it cannot fix (unknown label or language, empty text, duplicate id,
missing platform, label_id that contradicts the label) and then writes NOTHING.
The original file is copied once to data/test_before_normalize.csv (git-ignored).

Refuses to run if data/test/test_manifest.json exists: a frozen test set must never change.
"""

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.data import TEST_COLUMNS, load_labels, load_languages, load_yaml  # noqa: E402

BACKUP = "data/test_before_normalize.csv"
# Kept next to the schema columns (useful for the error analysis); other extra columns are dropped.
KEEP_EXTRA = ["review_date", "product_name"]


def canonical(value):
    """'Quality Problem' / 'quality-problem' / ' QUALITY_PROBLEM ' -> 'quality_problem'."""
    return "_".join(str(value).strip().lower().replace("-", " ").replace("_", " ").split())


def read_owner_csv(path):
    """Read the owner's CSV as strings: accepts a UTF-8 BOM and ';' as separator (Excel)."""
    with open(path, encoding="utf-8-sig") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", sep=sep)
    return df, sep


def iso_date(value):
    """'07.01.2025' or '2025-01-07' -> '2025-01-07'; None if it is neither."""
    for fmt in ("%d.%m.%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def normalize_frame(df, labels, languages, date_collected=None):
    """Return (normalized copy, changes {what: count}, problems {what: [row ids]}).

    problems are things a script must not guess; if any exist the file is not written.
    """
    df = df.copy()
    changes = {}
    if date_collected and ("date_collected" not in df.columns):
        df["date_collected"] = ""
    problems = {"missing_columns": [c for c in TEST_COLUMNS if c not in df.columns]}
    if problems["missing_columns"]:
        return df, {}, problems
    out = df.copy()
    unix = out.apply(lambda col: col.str.replace("\r\n", "\n").str.replace("\r", "\n"))
    changes["cells_crlf_to_lf"] = int((unix != out).sum().sum())
    out = unix
    stripped = out.apply(lambda col: col.str.strip())
    changes["cells_trimmed"] = int((stripped != out).sum().sum())
    out = stripped

    lang = out["language"].map(canonical)
    changes["languages_changed"] = int((lang != out["language"]).sum())
    label = out["label"].map(canonical)
    changes["labels_changed"] = int((label != out["label"]).sum())
    out["language"], out["label"] = lang, label

    label2id = {name: str(i) for i, name in enumerate(labels)}
    ids = out["id"]
    problems["empty_id"] = [f"line {n + 2}" for n, i in enumerate(ids) if i == ""]  # +header, 1-based
    problems["duplicate_ids"] = sorted(set(ids[ids.duplicated() & (ids != "")]))
    problems["empty_text"] = ids[out["text"] == ""].tolist()
    problems["unknown_language"] = [f"{i}: {v!r}" for i, v, ok in
                                    zip(ids, df["language"], lang.isin(languages)) if not ok]
    problems["unknown_label"] = [f"{i}: {v!r}" for i, v, ok in
                                 zip(ids, df["label"], label.isin(label2id)) if not ok]
    # A label_id the owner typed that contradicts the label: which one is right is not ours to guess.
    problems["label_id_conflict"] = [
        f"{i}: label {lab} vs label_id {lid}" for i, lab, lid in zip(ids, label, out["label_id"])
        if lab in label2id and lid != "" and lid != label2id[lab]]
    problems["empty_platform"] = ids[out["platform"] == ""].tolist()

    if date_collected:
        empty = out["date_collected"] == ""
        changes["date_collected_filled"] = int(empty.sum())
        out.loc[empty, "date_collected"] = date_collected
    for col in ("review_date", "date_collected"):
        if col not in out.columns:
            continue
        iso = out[col].map(lambda v: iso_date(v) if v else "")
        problems[f"bad_{col}"] = [f"{i}: {v!r}" for i, v, d in zip(ids, out[col], iso) if pd.isna(d)]
        good = iso.notna()
        changes[f"{col}_to_iso"] = int((good & (iso != out[col])).sum())
        out.loc[good, col] = iso[good]
    problems["empty_date_collected"] = ids[out["date_collected"] == ""].tolist()

    new_ids = label.map(label2id).fillna("")
    changes["label_ids_filled"] = int((new_ids != out["label_id"]).sum())
    out["label_id"] = new_ids
    extra = [c for c in KEEP_EXTRA if c in out.columns]
    dropped = [c for c in out.columns if c not in TEST_COLUMNS + extra]
    if dropped:
        changes["columns_dropped: " + ", ".join(dropped)] = len(dropped)
    return out[TEST_COLUMNS + extra], changes, {k: v for k, v in problems.items() if v}


def main(argv=None):
    """Check / normalize the test file; exit code 0 = clean (or written), 1 = problems / refused."""
    paths = load_yaml("configs/data.yaml")["paths"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="report only, write nothing")
    parser.add_argument("--input", "--test", dest="input", default=str(ROOT / paths["test"]),
                        help="file to read (default data/test/test.csv)")
    parser.add_argument("--out", default=None, help="file to write (default: the input file)")
    parser.add_argument("--date-collected", default=None,
                        help="YYYY-MM-DD for a missing/empty date_collected column")
    parser.add_argument("--manifest", default=str(ROOT / paths["test_manifest"]))
    parser.add_argument("--backup", default=str(ROOT / BACKUP))
    args = parser.parse_args(argv)
    test_path, manifest = Path(args.input), Path(args.manifest)
    out_path = Path(args.out) if args.out else test_path
    if args.date_collected and iso_date(args.date_collected) != args.date_collected:
        print("--date-collected must be YYYY-MM-DD")
        return 1

    if manifest.exists():
        print(f"REFUSED: {manifest} exists - the test set is frozen and must not change.")
        return 1
    if not test_path.exists():
        print(f"{test_path} not found. Copy your labeled file there first.")
        return 1
    try:
        df, sep = read_owner_csv(test_path)
    except UnicodeDecodeError:
        print("The file is not UTF-8. In Excel: Save As -> 'CSV UTF-8 (Comma delimited)'.")
        return 1
    out, changes, problems = normalize_frame(df, load_labels(), load_languages(), args.date_collected)
    print(f"{len(df)} rows read ({'semicolon' if sep == ';' else 'comma'}-separated).")
    for what, n in changes.items():
        print(f"  {what}: {n}")
    if problems:
        print("Fix these by hand, then run again (nothing was written):")
        for what, items in problems.items():
            print(f"  {what} ({len(items)}): {items[:30]}")
        return 1
    if args.check:
        print("No problems. --check: nothing written.")
        return 0
    if out_path.resolve() == test_path.resolve():
        backup = Path(args.backup)
        if not backup.exists():      # keep the very first original, not a later normalized copy
            shutil.copyfile(test_path, backup)
            print(f"Original copied to {backup}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"Written: {out_path} ({len(out)} rows, columns: {', '.join(out.columns)})")
    print("Next: python scripts/audit.py, remove any PII it lists, then python scripts/freeze_test.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
