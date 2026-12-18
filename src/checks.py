"""Data checks: schema validation, duplicates, near-duplicates, leakage, PII scan, checksum.

Every check returns plain Python data (lists / dicts) so scripts can turn it into
PASS / FAIL / UNVERIFIED. Nothing here modifies or deletes data.
"""
import hashlib
import re
import string
import unicodedata

from rapidfuzz import fuzz, process

PUNCT_TABLE = str.maketrans("", "", string.punctuation + "«»—–…“”„’")


def sha256_file(path):
    """Return the SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_utf8(path):
    """True if the whole file decodes as UTF-8."""
    try:
        with open(path, encoding="utf-8") as f:
            f.read()
        return True
    except UnicodeDecodeError:
        return False


def normalize_for_dupes(text):
    """Lowercase, Unicode NFKC, strip punctuation, collapse whitespace.

    Two reviews that differ only in case, punctuation or spacing map to the same string.
    """
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = text.translate(PUNCT_TABLE)
    return " ".join(text.split())


def validate_rows(df, required_columns, labels, languages):
    """Return a dict of problems: missing columns, empty cells, bad codes, label/id mismatch.

    Each value is a list of row ids (or column names) with the problem; empty list = OK.
    """
    problems = {"missing_columns": [c for c in required_columns if c not in df.columns]}
    if problems["missing_columns"]:
        return problems
    ids = df["id"].astype(str)
    problems["empty_text"] = ids[df["text"].str.strip() == ""].tolist()
    problems["duplicate_ids"] = sorted(set(ids[ids.duplicated()]))
    problems["bad_language"] = ids[~df["language"].isin(languages)].tolist()
    problems["bad_label"] = ids[~df["label"].isin(labels)].tolist()
    label2id = {name: str(i) for i, name in enumerate(labels)}
    mismatch = [i for i, lab, lid in zip(ids, df["label"], df["label_id"])
                if lab in label2id and label2id[lab] != str(lid)]
    problems["label_id_mismatch"] = mismatch
    return problems


def exact_duplicates(texts):
    """Return groups (lists of positions) of texts that are byte-identical."""
    groups = {}
    for pos, text in enumerate(texts):
        groups.setdefault(text, []).append(pos)
    return [g for g in groups.values() if len(g) > 1]


def normalized_duplicates(texts):
    """Return groups of positions whose texts are equal after normalize_for_dupes()."""
    return exact_duplicates([normalize_for_dupes(t) for t in texts])


def near_duplicates(texts_a, texts_b=None, threshold=90):
    """Find pairs with rapidfuzz ratio >= threshold (on normalized text).

    If texts_b is None, compares texts_a with itself (each pair once).
    Returns a list of (index_a, index_b, score).
    """
    norm_a = [normalize_for_dupes(t) for t in texts_a]
    same = texts_b is None
    norm_b = norm_a if same else [normalize_for_dupes(t) for t in texts_b]
    pairs = []
    if not norm_a or not norm_b:
        return pairs
    scores = process.cdist(norm_a, norm_b, scorer=fuzz.ratio, score_cutoff=threshold,
                           dtype="uint8", workers=-1)
    for i, j in zip(*scores.nonzero()):
        if same and j <= i:
            continue
        pairs.append((int(i), int(j), int(scores[i, j])))
    return pairs


def cross_overlap(test_texts, other_texts, threshold=90):
    """Leakage check between the test set and another set of texts.

    Returns {"exact": [...], "normalized": [...], "near": [...]} with (test_idx, other_idx[, score]).
    """
    other_exact = {}
    other_norm = {}
    for j, t in enumerate(other_texts):
        other_exact.setdefault(t, j)
        other_norm.setdefault(normalize_for_dupes(t), j)
    exact = [(i, other_exact[t]) for i, t in enumerate(test_texts) if t in other_exact]
    normalized = [(i, other_norm[normalize_for_dupes(t)]) for i, t in enumerate(test_texts)
                  if normalize_for_dupes(t) in other_norm]
    near = near_duplicates(test_texts, other_texts, threshold)
    return {"exact": exact, "normalized": normalized, "near": near}


# Patterns for personal data. They are deliberately broad: a hit is a candidate to review.
PII_PATTERNS = {
    "phone": re.compile(r"(?:\+7|\b8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "order_number": re.compile(r"(?:заказ|order|тапсырыс)\D{0,12}\d{6,}|\b\d{9,}\b", re.IGNORECASE),
    "url_with_params": re.compile(r"https?://\S+\?\S*=", re.IGNORECASE),
}


def pii_scan(texts):
    """Return a list of (position, pattern_name, matched_text) for possible personal data."""
    hits = []
    for pos, text in enumerate(texts):
        for name, pattern in PII_PATTERNS.items():
            for match in pattern.finditer(str(text)):
                hits.append((pos, name, match.group(0)))
    return hits


# Extra checks for the owner's test set only (it is published). Names cannot be found
# reliably with a regex, so these hits are WARN: a list for the owner to read, not a blocker.
UPPER = "А-ЯЁӘҒҚҢӨҰҮҺІ"
LOWER = "а-яёәғқңөұүһі"
TEST_PII_PATTERNS = {
    # "курьер Асан", "менеджер Ольга", "меня зовут ...", "атым ..."
    "name_after_role": re.compile(
        rf"(?:[Кк]урьер\w*|[Мм]енеджер\w*|[Пп]родав\w*|[Оо]ператор\w*|[Кк]онсультант\w*|"
        rf"[Дд]оставщик\w*|[Сс]атушы\w*|[Мм]еня зовут|[Аа]тым|[Ее]сімім)\s+[{UPPER}][{LOWER}]+"),
    # street / flat / house followed by a number: "ул. Абая 10", "кв. 5", "пәтер 12"
    "address": re.compile(r"(?:\bул\.|улиц\w*|көшесі|проспект\w*|\bпр-т|\bмкр\.?|микрорайон\w*|"
                          r"\bкв\.|квартир\w*|пәтер\w*|\bүй)\s*(?:[\w.-]+\s*){0,2}?\d+", re.IGNORECASE),
}
CAPITALIZED = re.compile(rf"(?<![{UPPER}{LOWER}])[{UPPER}][{LOWER}]{{2,}}")
WARN_PII_KINDS = {"name_after_role", "address", "possible_name"}


def possible_names(text):
    """Capitalized Cyrillic words that do not start a sentence: candidate names (or cities, brands)."""
    found = []
    for match in CAPITALIZED.finditer(str(text)):
        before = str(text)[:match.start()].rstrip()
        if before and before[-1] not in ".!?…\"«(:;-–—\n":
            found.append(match.group(0))
    return found


def pii_scan_test(texts):
    """pii_scan plus the test-only patterns and capitalized-word name candidates.

    Returns (position, kind, matched_text, severity); severity is FAIL for phones, emails,
    order numbers, URLs with parameters, and WARN for names / addresses (the owner decides).
    """
    hits = [(pos, kind, match, "FAIL") for pos, kind, match in pii_scan(texts)]
    for pos, text in enumerate(texts):
        for kind, pattern in TEST_PII_PATTERNS.items():
            for match in pattern.finditer(str(text)):
                hits.append((pos, kind, match.group(0), "WARN"))
        for word in possible_names(text):
            hits.append((pos, "possible_name", word, "WARN"))
    return hits
