"""LSTM preprocessing: tokenizer, vocabulary from train only, encoding, save/load."""
from src.text import PAD, UNK, build_vocab, encode, load_lstm_preprocessing, save_lstm_preprocessing, tokenize


def test_tokenize_keeps_kazakh_letters_negation_and_exclamation():
    toks = tokenize("Сапасы ЖАҚСЫ емес! 👎")
    assert toks == ["сапасы", "жақсы", "емес", "!", "👎"]
    assert "👎" not in tokenize("жақсы емес 👎", keep_emoji=False)


def test_vocab_is_built_from_train_only(tiny_split):
    train, val = tiny_split
    vocab = build_vocab([tokenize(t) for t in train["text"]], max_size=1000, min_freq=1)
    assert vocab[PAD] == 0 and vocab[UNK] == 1
    unseen = {w for t in val["text"] for w in tokenize(t)} - {w for t in train["text"] for w in tokenize(t)}
    assert unseen, "fixture should contain validation-only words"
    assert not unseen & set(vocab)
    ids = encode(sorted(unseen), vocab)
    assert set(ids) == {1}


def test_min_freq_and_max_size():
    vocab = build_vocab([["a", "a", "b"], ["a", "c", "c"]], max_size=3, min_freq=2)
    assert list(vocab) == [PAD, UNK, "a"]          # max_size counts PAD and UNK


def test_encode_truncates(tmp_path):
    vocab = build_vocab([["x", "y"]], min_freq=1)
    assert len(encode(["x"] * 10, vocab, max_len=4)) == 4


def test_preprocessing_roundtrip(tmp_path):
    vocab = {PAD: 0, UNK: 1, "жақсы": 2}
    settings = {"lowercase": True, "keep_emoji": True, "max_len": 64}
    save_lstm_preprocessing(tmp_path, vocab, settings)
    assert load_lstm_preprocessing(tmp_path) == (vocab, settings)
