"""Freeze the owner's test set: record its checksum and statistics. RUN BY THE OWNER ONLY.

Usage:  python scripts/freeze_test.py
Then:   git add data/test/ && git commit -m "Freeze test set" && git push

Writes data/test/test_manifest.json. If a manifest already exists for a DIFFERENT file,
it refuses: a frozen test set must never change (the assignment requires that).
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.checks import is_utf8, pii_scan, pii_scan_test, sha256_file, validate_rows  # noqa: E402
from src.data import (TEST_COLUMNS, load_labels, load_languages, load_yaml, platform_group,  # noqa: E402
                      read_csv)


def build_manifest(test_path, df):
    """Checksum, row count and label x language counts of the test file."""
    return {
        "file": "data/test/test.csv",
        "sha256": sha256_file(test_path),
        "rows": len(df),
        "labels": df["label"].value_counts().to_dict(),
        "languages": df["language"].value_counts().to_dict(),
        "label_x_language": {f"{a}|{b}": int(n) for (a, b), n in
                             df.groupby(["label", "language"]).size().items()},
        "platforms": df["platform"].value_counts().to_dict(),
        "platform_groups": df["platform"].map(platform_group).value_counts().to_dict(),
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }


def main():
    """Validate the test file and write the manifest (once)."""
    paths = load_yaml("configs/data.yaml")["paths"]
    test_path = ROOT / paths["test"]
    manifest_path = ROOT / paths["test_manifest"]
    if not test_path.exists():
        print(f"{paths['test']} not found. Copy your labeled file there first "
              f"(template: {paths['test_template']}).")
        return 1
    if not is_utf8(test_path):
        print("test.csv is not valid UTF-8. Save it as 'CSV UTF-8'.")
        return 1
    df = read_csv(paths["test"])
    problems = {k: v for k, v in validate_rows(df, TEST_COLUMNS, load_labels(),
                                               load_languages()).items() if v}
    if problems:
        print("Fix these problems before freezing:")
        for k, v in problems.items():
            print(f"  {k}: {v}")
        return 1
    soft = [h for h in pii_scan_test(df["text"].tolist()) if h[3] == "WARN"]
    if soft:
        print("Check these by eye (possible names / addresses; not blocking - also listed in "
              "results/audits/test_pii.csv after scripts/audit.py):")
        for pos, kind, match, _ in soft:
            print(f"  {df['id'].iat[pos]}: {kind}: {match}")
    pii = pii_scan(df["text"].tolist())
    if pii:
        print("Possible personal data (remove before freezing):")
        for pos, kind, match in pii:
            print(f"  {df['id'].iat[pos]}: {kind}: {match}")
        return 1
    new = build_manifest(test_path, df)
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old["sha256"] == new["sha256"]:
            print("Already frozen; checksum unchanged.")
            return 0
        print("REFUSED: a manifest exists for a different test.csv. A frozen test set must not "
              "change. If it was never committed/pushed, delete the manifest by hand and rerun.")
        return 1
    manifest_path.write_text(json.dumps(new, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Frozen: {new['rows']} rows, sha256 {new['sha256'][:12]}...")
    print("Next: git add data/test && git commit -m 'Freeze test set' && git push, "
          "then python scripts/audit.py and python scripts/check_ready.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
