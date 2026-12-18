"""Streamlit labeling tool for the owner.

Run:  .venv/bin/streamlit run scripts/label_tool.py

Two modes (sidebar):
1. "Audit AI labels": shows rows of data/processed/label_audit.csv one by one, WITHOUT the
   AI's label (so the owner is not biased), and saves the owner's label in `owner_label`.
   scripts/label_agreement.py then compares owner vs AI labels.
2. "Collect test reviews": the owner pastes a real review, chooses language and label, and
   the row is appended to data/test_draft.csv. The tool never writes into data/test/:
   the owner reviews the draft, removes personal data, and copies it to data/test/test.csv
   by hand, then runs scripts/freeze_test.py.
"""

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.checks import pii_scan  # noqa: E402
from src.data import TEST_COLUMNS, load_labels, load_languages, read_csv, write_csv  # noqa: E402

AUDIT = "data/processed/label_audit.csv"
DRAFT = "data/test_draft.csv"
RULES = ROOT / "docs" / "labeling_rules.md"


def audit_mode(labels):
    """Show the next unlabeled audit row and save the owner's choice."""
    df = read_csv(AUDIT)
    todo = df.index[df["owner_label"].str.strip() == ""].tolist()
    st.write(f"Labeled {len(df) - len(todo)} / {len(df)}")
    if not todo:
        st.success("All audit rows are labeled. Run: python scripts/label_agreement.py")
        return
    i = todo[0]
    row = df.loc[i]
    st.caption(f"id: {row['id']}  |  language: {row['language']}")
    st.text_area("Review", row["text"], height=200, disabled=True)
    choice = st.radio("Label", labels + ["ambiguous", "rejected"], index=None, key=f"a{i}")
    note = st.text_input("Note (optional)", key=f"n{i}")
    if st.button("Save and next", disabled=choice is None):
        df.loc[i, "owner_label"] = choice
        df.loc[i, "owner_note"] = note
        write_csv(df, AUDIT)
        st.rerun()


def next_test_id(draft):
    """Next id like test_0001, continuing the numbering of the draft file."""
    if draft.empty:
        return "test_0001"
    last = max(int(x.split("_")[1]) for x in draft["id"])
    return f"test_{last + 1:04d}"


def collect_mode(labels, languages):
    """Append one hand-labeled real review to the draft test file."""
    path = ROOT / DRAFT
    draft = read_csv(DRAFT) if path.exists() else pd.DataFrame(columns=TEST_COLUMNS)
    st.write(f"Draft rows: {len(draft)}  (saved to {DRAFT}; copy to data/test/ yourself)")
    with st.form("new", clear_on_submit=True):
        text = st.text_area("Review text (paste exactly, do not correct spelling)", height=150)
        language = st.radio("Language", languages, horizontal=True)
        label = st.radio("Label", labels)
        platform = st.text_input("Platform (e.g. kaspi, wildberries, ozon)")
        url = st.text_input("Source URL (product page, no personal data)")
        submitted = st.form_submit_button("Add row")
    if submitted:
        if not text.strip():
            st.error("Empty text")
            return
        hits = [(name, match) for _, name, match in pii_scan([text])]
        if hits:
            st.warning(f"Possible personal data found: {hits}. Remove it before freezing.")
        row = {"id": next_test_id(draft), "text": text.strip(), "language": language,
               "label": label, "label_id": str(labels.index(label)), "platform": platform,
               "source_url": url, "date_collected": date.today().isoformat()}
        draft = pd.concat([draft, pd.DataFrame([row])], ignore_index=True)
        write_csv(draft, DRAFT)
        st.success(f"Added {row['id']}")
    if not draft.empty:
        st.dataframe(pd.crosstab(draft["label"], draft["language"], margins=True))


def main():
    """Streamlit entry point."""
    st.set_page_config(page_title="Review labeling", layout="wide")
    labels, languages = load_labels(), load_languages()
    mode = st.sidebar.radio("Mode", ["Audit AI labels", "Collect test reviews"])
    with st.sidebar.expander("Labeling rules"):
        st.markdown(RULES.read_text(encoding="utf-8"))
    if mode == "Audit AI labels":
        audit_mode(labels)
    else:
        collect_mode(labels, languages)


main()
