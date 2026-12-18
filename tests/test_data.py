"""CSV reading, label map, grouped split."""
import pandas as pd

from src.data import grouped_split, label_maps, load_labels, read_csv, usable_rows, write_csv


def test_utf8_roundtrip_keeps_kazakh_letters(tmp_path):
    text = "Сапасы өте жақсы: әғқңөұүһі ӘҒҚҢӨҰҮҺІ"
    df = pd.DataFrame({"id": ["a"], "text": [text]})
    write_csv(df, tmp_path / "x.csv")
    back = read_csv(tmp_path / "x.csv")
    assert back.loc[0, "text"] == text


def test_empty_cells_stay_empty_strings(tmp_path):
    (tmp_path / "e.csv").write_text("id,text,note\n1,hello,\n", encoding="utf-8")
    df = read_csv(tmp_path / "e.csv")
    assert df.loc[0, "note"] == ""      # not NaN


def test_label_map_matches_config_order():
    labels = load_labels()
    label2id, id2label = label_maps(labels)
    assert labels[0] == "positive"
    assert [label2id[n] for n in labels] == list(range(len(labels)))
    assert all(id2label[i] == n for n, i in label2id.items())


def test_grouped_split_never_shares_a_group(tiny):
    df = pd.concat([tiny, tiny.assign(id=tiny["id"] + "_b")], ignore_index=True)  # 2 rows/group
    train, val = grouped_split(df, val_fraction=0.25, seed=1)
    assert not set(train["group_id"]) & set(val["group_id"])
    assert len(train) + len(val) == len(df)


def test_usable_rows_drops_ambiguous_and_rejected(tiny):
    df = tiny.copy()
    df.loc[0, "verification_status"] = "ambiguous"
    df.loc[1, "verification_status"] = "rejected"
    assert len(usable_rows(df)) == len(tiny) - 2
