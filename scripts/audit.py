"""Data audit: schema, duplicates, leakage, author/group overlap, personal data.

Usage:  python scripts/audit.py
        python scripts/audit.py --test data/test_normalized.csv   # audit a candidate file
Writes results/audits/audit.json, audit.md and duplicate_candidates.csv, and (only when a
test set exists) results/audits/test_pii.csv, which is git-ignored because it quotes the hits.

Every check gets PASS, FAIL, WARN (listed for the owner to decide, does not block training)
or UNVERIFIED (could not be checked, with the reason).
Test checks are UNVERIFIED while data/test/test.csv does not exist. This script only
READS the test set; it never changes it.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.checks import (cross_overlap, is_utf8, near_duplicates, normalized_duplicates,  # noqa: E402
                        pii_scan, pii_scan_test, sha256_file, validate_rows)
from src.data import (TEST_COLUMNS, TRAIN_COLUMNS, load_labels, load_languages,  # noqa: E402
                      load_yaml, read_csv)

CFG = load_yaml("configs/data.yaml")
PATHS = CFG["paths"]
THRESHOLD = CFG["audit"]["near_dup_threshold"]
OUT_DIR = ROOT / PATHS["audit_dir"]
# Short generic texts ("Керемет!", "Отлично") naturally repeat across datasets; a match of a
# longer text means the review was very likely copied from that source.
MIN_WORDS_FOR_SOURCE_MATCH = 5
# A short text can fuzzy-match thousands of source reviews; list a few per test row.
MAX_NEAR_LISTED = 3
CANDIDATE_COLUMNS = ["check", "match", "severity", "a_id", "b_id", "score", "n_matches",
                     "a_words", "a_text", "b_text"]


def check(name, status, detail):
    """One audit result row."""
    return {"name": name, "status": status, "detail": detail}


def schema_checks(prefix, path, df, columns, labels, languages):
    """UTF-8, required columns, empty text, duplicate ids, codes, label<->id consistency."""
    rows = [check(f"{prefix}_utf8", "PASS" if is_utf8(ROOT / path) else "FAIL", str(path))]
    problems = validate_rows(df, columns, labels, languages)
    for key, value in problems.items():
        rows.append(check(f"{prefix}_{key}", "FAIL" if value else "PASS",
                          value[:10] if isinstance(value, list) else value))
    return rows


def internal_duplicates(prefix, df, candidates):
    """Exact/normalized and near duplicates inside one table (FAIL if any)."""
    texts = df["text"].tolist()
    norm_groups = [g for g in normalized_duplicates(texts) if len(g) > 1]
    near = near_duplicates(texts, threshold=THRESHOLD)
    for i, j, score in near:
        candidates.append({"check": f"{prefix}_near_duplicates", "match": "near",
                           "severity": "FAIL", "a_id": df["id"].iat[i], "b_id": df["id"].iat[j],
                           "score": score, "a_text": texts[i][:200], "b_text": texts[j][:200]})
    return [
        check(f"{prefix}_normalized_duplicates", "FAIL" if norm_groups else "PASS",
              f"{len(norm_groups)} groups"),
        check(f"{prefix}_near_duplicates", "FAIL" if near else "PASS",
              f"{len(near)} pairs with ratio >= {THRESHOLD}"),
    ]


def overlap_check(name, test, other_texts, other_ids, candidates, always_fail):
    """Test vs another text collection; every match is listed in duplicate_candidates.csv.

    always_fail=True (train, validation: data the model learns from or is tuned on): any match
    is FAIL. Otherwise (labeling pool, raw sources): FAIL for texts with >= 5 words, WARN for
    shorter ones - generic short texts repeat across sites, so the owner decides on each.
    """
    res = cross_overlap(test["text"].tolist(), other_texts, THRESHOLD)
    per_row = {}   # test row -> list of (match type, other index, score)
    for i, j in res["exact"]:
        per_row.setdefault(i, []).append(("exact", j, 100))
    for i, j in res["normalized"]:
        if not any(m[1] == j for m in per_row.get(i, [])):
            per_row.setdefault(i, []).append(("normalized", j, 100))
    near_by_row = {}
    for i, j, score in res["near"]:
        near_by_row.setdefault(i, []).append((score, j))
    for i, matches in near_by_row.items():
        known = {m[1] for m in per_row.get(i, [])}
        for score, j in sorted(matches, reverse=True)[:MAX_NEAR_LISTED]:
            if j not in known:
                per_row.setdefault(i, []).append(("near", j, score))
    counts = {"FAIL": 0, "WARN": 0}
    for i in sorted(per_row):
        text = test["text"].iat[i]
        words = len(text.split())
        severity = "FAIL" if always_fail or words >= MIN_WORDS_FOR_SOURCE_MATCH else "WARN"
        counts[severity] += 1
        total = len(near_by_row.get(i, [])) + sum(m[0] != "near" for m in per_row[i])
        for kind, j, score in per_row[i]:
            candidates.append({"check": name, "match": kind, "severity": severity,
                               "a_id": test["id"].iat[i], "b_id": other_ids[j], "score": score,
                               "n_matches": total, "a_words": words, "a_text": text[:200],
                               "b_text": other_texts[j][:200]})
    status = "FAIL" if counts["FAIL"] else "WARN" if counts["WARN"] else "PASS"
    detail = (f"test rows matched: {len(per_row)} (FAIL {counts['FAIL']}, WARN {counts['WARN']} "
              f"with < {MIN_WORDS_FOR_SOURCE_MATCH} words); pairs exact {len(res['exact'])}, "
              f"normalized {len(res['normalized'])}, near {len(res['near'])}")
    return check(name, status, detail)


def pii_checks_for_test(test):
    """List EVERY possible personal-data hit in the test set with its row id.

    Returns (check rows, hit rows for test_pii.csv). The audit files show only id + kind;
    the matched text goes to the git-ignored test_pii.csv and the console.
    """
    hits = [{"id": test["id"].iat[pos], "kind": kind, "severity": sev, "match": match,
             "context": str(test["text"].iat[pos])[:160]}
            for pos, kind, match, sev in pii_scan_test(test["text"].tolist())]
    hard = [(h["id"], h["kind"]) for h in hits if h["severity"] == "FAIL"]
    soft = [(h["id"], h["kind"]) for h in hits if h["severity"] == "WARN"]
    rows = [check("test_personal_data", "FAIL" if hard else "PASS",
                  hard or "no phones, emails, order numbers or URLs with parameters"),
            check("test_possible_names_addresses", "WARN" if soft else "PASS",
                  soft or "no candidates")]
    return rows, hits


def train_val_checks(train, val, candidates):
    """Leakage between train and validation: groups, authors, texts."""
    rows = []
    shared_groups = set(train["group_id"]) & set(val["group_id"])
    rows.append(check("train_val_group_overlap", "FAIL" if shared_groups else "PASS",
                      f"{len(shared_groups)} shared group_id"))
    authors = [a for a in set(train["author_id"]) & set(val["author_id"]) if a]
    known = (train["author_id"] != "").mean()
    if known < 0.5:
        rows.append(check("train_val_author_overlap", "UNVERIFIED",
                          f"author_id known for only {known:.0%} of train rows "
                          "(sources publish no author ids)"))
    else:
        rows.append(check("train_val_author_overlap", "FAIL" if authors else "PASS",
                          f"{len(authors)} shared authors"))
    both = pd.concat([train.assign(split="train"), val.assign(split="val")], ignore_index=True)
    texts = both["text"].tolist()
    cross = [(i, j, s) for i, j, s in near_duplicates(texts, threshold=THRESHOLD)
             if both["split"].iat[i] != both["split"].iat[j]]
    for i, j, s in cross:
        candidates.append({"check": "train_val_near_duplicates", "match": "near",
                           "severity": "FAIL", "a_id": both["id"].iat[i],
                           "b_id": both["id"].iat[j], "score": s,
                           "a_text": texts[i][:200], "b_text": texts[j][:200]})
    rows.append(check("train_val_text_overlap", "FAIL" if cross else "PASS",
                      f"{len(cross)} near/exact pairs across train and validation"))
    return rows


def distribution(df):
    """Counts per label x language as a nested dict."""
    return pd.crosstab(df["label"], df["language"]).to_dict()


def test_checks(test, train, val, labels, languages, candidates, test_path=None):
    """Everything about the owner's test set (read-only)."""
    rows = schema_checks("test", test_path or PATHS["test"], test, TEST_COLUMNS, labels, languages)
    min_rows = CFG["audit"]["min_test_rows"]
    rows.append(check("test_size", "PASS" if len(test) >= min_rows else "FAIL",
                      f"{len(test)} rows (need >= {min_rows})"))
    langs = set(test["language"])
    rows.append(check("test_languages", "PASS" if {"ru", "kz"} <= langs else "FAIL",
                      sorted(langs)))
    rows += internal_duplicates("test", test, candidates)
    rows.append(overlap_check("test_vs_train", test, train["text"].tolist(),
                              train["id"].tolist(), candidates, always_fail=True))
    rows.append(overlap_check("test_vs_validation", test, val["text"].tolist(),
                              val["id"].tolist(), candidates, always_fail=True))
    pool = read_csv(PATHS["pool"])
    rows.append(overlap_check("test_vs_pool", test, pool["text"].tolist(),
                              pool["id"].tolist(), candidates, always_fail=False))
    ksd_path = ROOT / CFG["sources"]["kazsandra"]["local_dir"] / "full" / "full.csv"
    if ksd_path.exists():
        ksd = pd.read_csv(ksd_path, dtype=str, keep_default_na=False)
        rows.append(overlap_check("test_vs_kazsandra_all_domains", test, ksd["text"].tolist(),
                                  ("ksd_" + ksd["custom_id"]).tolist(), candidates,
                                  always_fail=False))
    else:
        rows.append(check("test_vs_kazsandra_all_domains", "UNVERIFIED", f"{ksd_path} missing"))
    wb_path = ROOT / CFG["sources"]["wildberries"]["local_file"]
    if wb_path.exists():
        wb = pd.read_csv(wb_path, dtype=str, keep_default_na=False)
        wb_texts = (wb["text"] + " " + wb["pros"] + " " + wb["cons"]).str.strip().tolist()
        rows.append(overlap_check("test_vs_wildberries_raw", test, wb_texts,
                                  ("wb_" + wb["review_id"]).tolist(), candidates,
                                  always_fail=False))
    else:
        rows.append(check("test_vs_wildberries_raw", "UNVERIFIED", f"{wb_path} missing"))
    pii_rows, pii_hits = pii_checks_for_test(test)
    rows += pii_rows
    small = test.groupby("language").size()
    rows.append(check("test_language_groups_n>=20", "PASS" if (small >= 20).all() else "FAIL",
                      small.to_dict()))
    return rows, pii_hits


def write_markdown(report):
    """Human-readable audit.md."""
    lines = ["# Data audit", "", f"Generated: {report['generated_at']}", "",
             f"Test file: `{report['test_file']}` · sha256: `{report['test_sha256']}`", "",
             "| check | status | detail |", "|---|---|---|"]
    for c in report["checks"]:
        detail = str(c["detail"]).replace("|", "/")
        lines.append(f"| {c['name']} | **{c['status']}** | {detail} |")
    lines += ["", "## Distributions (label x language)", ""]
    for name, dist in report["distributions"].items():
        lines += [f"### {name}", "", "```", json.dumps(dist, ensure_ascii=False, indent=1), "```", ""]
    (OUT_DIR / "audit.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    """Run all checks and write the output files."""
    parser = argparse.ArgumentParser(description="Data audit")
    parser.add_argument("--test", default=PATHS["test"],
                        help="test file to audit (default data/test/test.csv; read only)")
    args = parser.parse_args(argv)
    labels, languages = load_labels(), load_languages()
    train, val = read_csv(PATHS["train"]), read_csv(PATHS["validation"])
    candidates, checks = [], []
    columns = TRAIN_COLUMNS + ["group_id"]
    checks += schema_checks("train", PATHS["train"], train, columns, labels, languages)
    checks += schema_checks("validation", PATHS["validation"], val, columns, labels, languages)
    checks += internal_duplicates("train", train, candidates)
    checks += internal_duplicates("validation", val, candidates)
    checks += train_val_checks(train, val, candidates)
    pii = pii_scan(pd.concat([train, val])["text"].tolist())
    checks.append(check("train_val_personal_data", "FAIL" if pii else "PASS",
                        f"{len(pii)} pattern hits (phones, emails, order numbers, URLs)"))
    missing_val = [lab for lab in labels if lab not in set(val["label"])]
    checks.append(check("validation_has_all_classes", "FAIL" if missing_val else "PASS",
                        missing_val))
    distributions = {"train": distribution(train), "validation": distribution(val)}

    test_path = ROOT / args.test
    test_sha, pii_hits = None, None
    if test_path.exists():
        test = read_csv(test_path)
        test_sha = sha256_file(test_path)
        test_rows, pii_hits = test_checks(test, train, val, labels, languages, candidates,
                                          test_path)
        checks += test_rows
        if {"label", "language"} <= set(test.columns):
            distributions["test"] = distribution(test)
    else:
        checks.append(check("test_set", "UNVERIFIED",
                            f"{args.test} does not exist yet (owner adds it)"))

    report = {"generated_at": datetime.now(timezone.utc).isoformat(),
              "test_file": str(args.test), "test_sha256": test_sha,
              "near_dup_threshold": THRESHOLD, "checks": checks, "distributions": distributions}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                   default=str), encoding="utf-8")
    write_markdown(report)
    pd.DataFrame(candidates, columns=CANDIDATE_COLUMNS).to_csv(
        OUT_DIR / "duplicate_candidates.csv", index=False, encoding="utf-8")
    if pii_hits is not None:
        pd.DataFrame(pii_hits, columns=["id", "kind", "severity", "match", "context"]).to_csv(
            OUT_DIR / "test_pii.csv", index=False, encoding="utf-8")
        for h in pii_hits:
            print(f"  PII {h['severity']:4s} {h['id']}: {h['kind']}: {h['match']}")
    counts = pd.Series([c["status"] for c in checks]).value_counts().to_dict()
    print(f"audit: {counts}")
    for c in checks:
        if c["status"] != "PASS":
            print(f"  {c['status']:10s} {c['name']}: {c['detail']}")


if __name__ == "__main__":
    main()
