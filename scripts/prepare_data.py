"""Build the labeling pool, choose rows to label, apply labels, and split train/validation.

Steps (run in order):
  python scripts/prepare_data.py --download   # fetch sources into data/raw/ (gitignored)
  python scripts/prepare_data.py --pool       # normalize all sources -> data/raw/pool.csv
  python scripts/prepare_data.py --select     # choose rows to SHOW for labeling -> data/raw/to_label.csv
  python scripts/prepare_data.py --apply      # merge data/processed/ai_labels.csv -> labeled.csv + label_audit.csv
  python scripts/prepare_data.py --split      # grouped, stratified split -> train.csv / validation.csv

Star ratings are used ONLY in --select to decide which reviews to show (low ratings more
often contain complaints). They are never written into the train/validation files and
never turned into labels. Keywords likewise only choose what to show.
This script never reads or writes data/test/.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.checks import near_duplicates, normalize_for_dupes, sha256_file  # noqa: E402
from src.data import (ROOT, TRAIN_COLUMNS, grouped_split, load_labels, load_yaml,  # noqa: E402
                      read_csv, usable_rows, write_csv)
from src.text import guess_language  # noqa: E402

CFG = load_yaml("configs/data.yaml")
PATHS = CFG["paths"]


def download():
    """Download Wildberries (open) and KazSAnDRA (gated: needs the owner's HF login + accepted terms)."""
    import urllib.request
    wb = CFG["sources"]["wildberries"]
    target = ROOT / wb["local_file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        url = wb["url"].replace("/main/", f"/{wb['revision']}/")
        urllib.request.urlretrieve(url, target)
    print("Wildberries:", target)
    ksd = CFG["sources"]["kazsandra"]
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(ksd["repo_id"], repo_type="dataset", revision=ksd.get("revision"),
                          local_dir=ROOT / ksd["local_dir"], allow_patterns=["full/*", "README.md"])
        print("KazSAnDRA:", ROOT / ksd["local_dir"])
    except Exception as exc:  # gated: we do not try to get around it
        print(f"KazSAnDRA not downloaded ({type(exc).__name__}). Log in with `hf auth login` "
              "and accept the dataset terms on its Hugging Face page, then re-run.")


def keyword_flags(text, language):
    """Return {class: True/False} - does the text contain a mining keyword for that class?"""
    lowered = text.lower()
    lang = "kz" if language in ("kz", "mix") else "ru"
    flags = {}
    for cls, by_lang in CFG["mining_keywords"].items():
        words = by_lang.get(lang, []) + (by_lang.get("ru", []) if language == "mix" else [])
        flags[f"kw_{cls}"] = any(w in lowered for w in words)
    return flags


def load_wildberries():
    """Wildberries reviews -> pool rows. Text = review text + pros + cons joined by spaces.

    group_id = product id: the dataset authors recommend grouping by product, and there is
    no author id, so reviews of one product never end up in both train and validation.
    """
    df = pd.read_csv(ROOT / CFG["sources"]["wildberries"]["local_file"], dtype=str,
                     keep_default_na=False)
    text = (df["text"] + " " + df["pros"] + " " + df["cons"]).str.split().str.join(" ")
    return pd.DataFrame({
        "id": "wb_" + df["review_id"], "text": text, "language": "ru",
        "source": "wildberries", "source_id": df["review_id"], "author_id": "",
        "group_id": "wb_product_" + df["product_id"],
        "rating": df["rating"], "domain": df["category"],
    })


def load_kazsandra():
    """KazSAnDRA 'market' domain only (Kaspi.kz 'kas…' and Flip.kz 'fli…' product reviews).

    Other domains (appstore, mapping = 2GIS places, bookstore) are not product reviews.
    No author or product ids exist, so each review is its own group (author
    independence = UNVERIFIED).
    """
    path = ROOT / CFG["sources"]["kazsandra"]["local_dir"] / "full" / "full.csv"
    if not path.exists():
        print("KazSAnDRA missing - skipped (see --download)")
        return pd.DataFrame()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df[df["domain"] == "market"]
    text = df["text"].str.split().str.join(" ")
    return pd.DataFrame({
        "id": "ksd_" + df["custom_id"], "text": text,
        "language": [guess_language(t) for t in text],
        "source": "kazsandra_" + df["custom_id"].str[:3].map({"kas": "kaspi", "fli": "flip"}),
        "source_id": df["custom_id"], "author_id": "",
        "group_id": "ksd_" + df["custom_id"],
        "rating": df["label"], "domain": "market",
    })


def build_pool():
    """Normalize all sources into data/raw/pool.csv; drop empty texts and duplicates."""
    pool = pd.concat([load_wildberries(), load_kazsandra()], ignore_index=True)
    before = len(pool)
    pool = pool[pool["text"].str.strip() != ""]
    # Exact and normalized duplicates: keep the first occurrence only.
    pool = pool[~pool["text"].map(normalize_for_dupes).duplicated()]
    flags = pd.DataFrame([keyword_flags(t, lang) for t, lang in zip(pool["text"], pool["language"])],
                         index=pool.index)
    pool = pd.concat([pool, flags], axis=1).reset_index(drop=True)
    write_csv(pool, PATHS["pool"])
    stats = {"rows_before_dedup": before, "pool_rows": len(pool),
             "source_x_language": {f"{a}|{b}": int(n) for (a, b), n in
                                   pool.groupby(["source", "language"]).size().items()}}
    out = ROOT / "results" / "audits" / "pool_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"pool: {len(pool)} rows ({before - len(pool)} empty/duplicate dropped)")
    print(pool.groupby(["source", "language"]).size().to_string())


def sample(df, n, seed):
    """Random sample of at most n rows (deterministic for a given seed)."""
    return df.sample(n=min(n, len(df)), random_state=seed)


def select_for_labeling(seed=42):
    """Choose which pool rows to SHOW for labeling (ratings + keywords used only here).

    Buckets per language block: low-rated rows with delivery / wrong-item keywords (rare
    classes), other low-rated rows, high-rated rows with complaint keywords (so keywords
    alone are not a shortcut), and random high-rated rows. Output is shuffled and the
    rating column is dropped so the labeler judges the text only.
    """
    pool = read_csv(PATHS["pool"])
    pool["n_words"] = pool["text"].str.split().str.len()
    low = pool["rating"].isin(["1", "2", "3"])
    high = pool["rating"].isin(["4", "5"])
    kw = pool["kw_delivery_problem"].eq("True") | pool["kw_wrong_item"].eq("True")
    kwq = pool["kw_quality_problem"].eq("True")
    parts = []
    ru = pool["source"].eq("wildberries")
    kz = pool["source"].str.startswith("kazsandra") & pool["n_words"].ge(4)
    plan = [  # (mask, how many, bucket name)
        (ru & low & pool["kw_delivery_problem"].eq("True"), 260, "ru_low_delivery_kw"),
        (ru & low & pool["kw_wrong_item"].eq("True"), 260, "ru_low_wrong_kw"),
        (ru & low & ~kw, 200, "ru_low_other"),
        (ru & high & (kw | kwq), 100, "ru_high_kw"),
        (ru & high, 230, "ru_high_random"),
        (kz & low & (kw | kwq), 350, "kz_low_kw"),
        (kz & low, 450, "kz_low_other"),
        (kz & high & kw, 150, "kz_high_kw"),
        (kz & high, 400, "kz_high_random"),
    ]
    taken = set()
    for mask, n, name in plan:
        candidates = pool[mask & ~pool["id"].isin(taken)]
        chosen = sample(candidates, n, seed).assign(bucket=name)
        taken.update(chosen["id"])
        parts.append(chosen)
    out = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    out = out[["id", "text", "language", "source", "bucket"]]
    write_csv(out, "data/raw/to_label.csv")
    print(out.groupby("bucket").size().to_string())
    print("total to label:", len(out))


def select_round2(seed=42):
    """Second, targeted selection for the rare classes (delivery_problem, wrong_item).

    Round 1 gave too few rare-class rows (Kazakh especially), so this shows extra rows
    that contain narrower phrases from `round2_keywords`. Rows already shown in round 1
    are excluded. Ratings filter Russian rows (low only); Kazakh hits are all taken
    because they are scarce. Output: data/raw/to_label_round2.csv (no rating column).
    """
    kw = CFG["round2_keywords"]
    pool = read_csv(PATHS["pool"])
    shown = set(read_csv("data/raw/to_label.csv")["id"])
    pool = pool[~pool["id"].isin(shown)]
    lowered = pool["text"].str.lower()
    has = lambda words: lowered.apply(lambda s: any(w in s for w in words))
    low = pool["rating"].isin(["1", "2", "3"])
    ru = pool["source"].eq("wildberries")
    kz = pool["source"].str.startswith("kazsandra")
    parts = [pool[kz & has(kw["kz"])].assign(bucket="r2_kz_kw")]
    taken = set(parts[0]["id"])
    for name in ("ru_delivery", "ru_wrong"):
        cand = pool[ru & low & has(kw[name]) & ~pool["id"].isin(taken)]
        chosen = sample(cand, kw["ru_per_group"], seed).assign(bucket=f"r2_{name}")
        taken.update(chosen["id"])
        parts.append(chosen)
    out = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    out = out[["id", "text", "language", "source", "bucket"]]
    write_csv(out, "data/raw/to_label_round2.csv")
    print(out.groupby("bucket").size().to_string())
    print("total to label (round 2):", len(out))


def apply_labels():
    """Merge ai_labels.csv into the pool -> data/processed/labeled.csv (train/val schema).

    ai_labels.csv columns: id, suggested_label, verification_status, language, note.
    suggested_label holds the AI's class; `label` is filled only for usable rows.
    """
    labels = load_labels()
    label2id = {n: str(i) for i, n in enumerate(labels)}
    pool = read_csv(PATHS["pool"]).set_index("id")
    ai = read_csv(PATHS["ai_labels"]).drop_duplicates("id", keep="last")
    rows = []
    for r in ai.itertuples():
        src = pool.loc[r.id]
        usable = r.verification_status in ("verified", "ai_labeled")
        label = r.suggested_label if usable else ""
        rows.append({
            "id": r.id, "text": src["text"], "language": r.language or src["language"],
            "label": label, "label_id": label2id.get(label, ""),
            "source": src["source"], "source_id": src["source_id"], "author_id": src["author_id"],
            "suggested_label": r.suggested_label, "verified_label": "",
            "verification_status": r.verification_status, "group_id": src["group_id"],
        })
    out = pd.DataFrame(rows, columns=TRAIN_COLUMNS + ["group_id"])
    bad = out[(out["verification_status"] == "ai_labeled") & ~out["label"].isin(labels)]
    assert bad.empty, f"invalid labels: {bad['id'].tolist()[:5]}"
    write_csv(out, PATHS["labeled"])
    print(out.groupby(["verification_status"]).size().to_string())
    make_label_audit(usable_rows(out))


def make_label_audit(df, n=150, seed=42):
    """Random audit sample of n ai_labeled rows, stratified by class x language.

    Each class x language cell gets a share proportional to its size but at least 1
    (if it has rows), so rare cells are represented. owner_label stays empty for the owner.
    """
    df = df[df["verification_status"] == "ai_labeled"]
    cells = df.groupby(["label", "language"])
    quota = {k: max(1, round(n * len(g) / len(df))) for k, g in cells}
    while sum(quota.values()) > n:   # trim the largest cells until the total is n
        biggest = max(quota, key=quota.get)
        quota[biggest] -= 1
    parts = [sample(g, quota[k], seed) for k, g in cells]
    audit = pd.concat(parts).sample(frac=1, random_state=seed)
    audit = audit[["id", "text", "language", "source"]].assign(owner_label="", owner_note="")
    path = ROOT / PATHS["label_audit"]
    if path.exists() and read_csv(PATHS["label_audit"])["owner_label"].str.strip().ne("").any():
        print("label_audit.csv already has owner labels - not overwritten")
        return
    write_csv(audit, PATHS["label_audit"])
    print(f"label audit sample: {len(audit)} rows -> {PATHS['label_audit']}")


def split():
    """Grouped (by group_id), label-stratified ~85/15 split of usable rows. Never touches test.

    Rejected / ambiguous rows are kept in labeled.csv for the record but not split.
    """
    df = read_csv(PATHS["labeled"])
    use = usable_rows(df).reset_index(drop=True)
    # Near-duplicate texts (e.g. the same short review posted twice) would sit in
    # different groups and could land in train AND val, inflating val scores.
    # Keep the first row of every near-duplicate pair, drop the other.
    pairs = near_duplicates(use["text"].tolist(), threshold=CFG["audit"]["near_dup_threshold"])
    drop = sorted({j for _, j, _ in pairs})
    if drop:
        print(f"dropping {len(drop)} near-duplicate rows before split: {use.loc[drop, 'id'].tolist()}")
    use = use.drop(index=drop)
    train, val = grouped_split(use, CFG["split"]["val_fraction"], CFG["split"]["seed"])
    assert not set(train["group_id"]) & set(val["group_id"]), "group leaked across splits"
    write_csv(train, PATHS["train"])
    write_csv(val, PATHS["validation"])
    summary = {"labeled_rows": len(df),
               "status_counts": df["verification_status"].value_counts().to_dict(),
               "near_duplicates_dropped": len(drop),
               "train_rows": len(train), "validation_rows": len(val),
               "train_label_x_language": {f"{a}|{b}": int(n) for (a, b), n in
                                          train.groupby(["label", "language"]).size().items()},
               "validation_label_x_language": {f"{a}|{b}": int(n) for (a, b), n in
                                               val.groupby(["label", "language"]).size().items()},
               "source_counts": use["source"].value_counts().to_dict(),
               "train_median_words": {lang: float(g["text"].str.split().str.len().median())
                                      for lang, g in train.groupby("language")}}
    target = 150   # minimum train examples per class x main language we aimed for
    summary["shortfall_to_150_train"] = {
        f"{lab}|{lang}": target - summary["train_label_x_language"].get(f"{lab}|{lang}", 0)
        for lab in load_labels() for lang in ("ru", "kz")
        if summary["train_label_x_language"].get(f"{lab}|{lang}", 0) < target}
    # Checksums let a rebuild (e.g. in Colab) prove it produced exactly the same split.
    summary["train_sha256"] = sha256_file(ROOT / PATHS["train"])
    summary["validation_sha256"] = sha256_file(ROOT / PATHS["validation"])
    out = ROOT / "results" / "audits" / "data_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, part in (("train", train), ("validation", val)):
        print(f"\n{name}: {len(part)} rows")
        print(pd.crosstab(part["label"], part["language"], margins=True).to_string())
        print(part.groupby("verification_status").size().to_string())


def main():
    """Run the requested steps in the fixed order download -> pool -> select -> select2 -> apply -> split."""
    p = argparse.ArgumentParser()
    for step in ("download", "pool", "select", "select2", "apply", "split"):
        p.add_argument(f"--{step}", action="store_true")
    args = p.parse_args()
    if args.download:
        download()
    if args.pool:
        build_pool()
    if args.select:
        select_for_labeling()
    if args.select2:
        select_round2()
    if args.apply:
        apply_labels()
    if args.split:
        split()
    if not any(vars(args).values()):
        p.print_help()


if __name__ == "__main__":
    main()
