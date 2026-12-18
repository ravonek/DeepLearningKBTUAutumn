"""Text processing: BiLSTM preprocessing + vocabulary, and the Transformer tokenizer wrapper."""
import json
import re
import unicodedata
from collections import Counter

PAD, UNK = "<PAD>", "<UNK>"

# Word = run of letters/digits. Cyrillic а-я + ё, the Kazakh-specific letters, Latin, digits.
# We do NOT remove stop words, so negations ("не", "нет", "ни", "емес", "жоқ") stay as tokens,
# and Kazakh negative suffixes (-ма/-ме/-па/-пе/-ба/-бе) stay inside the word (no stemming).
WORD = r"[0-9a-zа-яёәғқңөұүһі]+"
EMOJI = r"[\U0001F300-\U0001FAFF\u2600-\u27BF]"
# "!" and "?" carry emotion, so they are kept as tokens; other punctuation is dropped.
PUNCT = r"[!?]"
TOKEN_RE = re.compile(f"{WORD}|{EMOJI}|{PUNCT}", re.IGNORECASE)
TOKEN_RE_NO_EMOJI = re.compile(f"{WORD}|{PUNCT}", re.IGNORECASE)


def normalize(text, lowercase=True):
    """Unicode NFC, collapse whitespace, optionally lowercase."""
    text = unicodedata.normalize("NFC", str(text))
    text = " ".join(text.split())
    return text.lower() if lowercase else text


def tokenize(text, lowercase=True, keep_emoji=True):
    """Normalize, then split into word / emoji / '!' '?' tokens with a regex."""
    pattern = TOKEN_RE if keep_emoji else TOKEN_RE_NO_EMOJI
    return pattern.findall(normalize(text, lowercase))


def build_vocab(token_lists, max_size=30000, min_freq=2):
    """Build token -> id from TRAIN token lists only.

    <PAD>=0, <UNK>=1, then the most frequent tokens with count >= min_freq,
    at most max_size entries in total. Ties are broken alphabetically so the
    vocabulary is identical on every run.
    """
    counts = Counter(tok for tokens in token_lists for tok in tokens)
    kept = sorted((t for t, c in counts.items() if c >= min_freq), key=lambda t: (-counts[t], t))
    vocab = {PAD: 0, UNK: 1}
    for tok in kept[: max_size - 2]:
        vocab[tok] = len(vocab)
    return vocab


def encode(tokens, vocab, max_len=128):
    """Map tokens to ids (unknown -> 1) and truncate to max_len. No padding here."""
    return [vocab.get(tok, vocab[UNK]) for tok in tokens[:max_len]]


def save_lstm_preprocessing(run_dir, vocab, settings):
    """Save vocab.json and preprocessing.json so prediction uses exactly the training setup."""
    with open(run_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    with open(run_dir / "preprocessing.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)


def load_lstm_preprocessing(run_dir):
    """Load (vocab, settings) saved by save_lstm_preprocessing()."""
    with open(run_dir / "vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    with open(run_dir / "preprocessing.json", encoding="utf-8") as f:
        settings = json.load(f)
    return vocab, settings


def load_tokenizer(name_or_path, revision=None):
    """Load the Hugging Face tokenizer that belongs to the pretrained Transformer."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name_or_path, revision=revision)


def transformer_encode(tokenizer, texts, max_len=128):
    """Tokenize texts into subword ids with truncation; padding is done per batch later."""
    return tokenizer(list(texts), truncation=True, max_length=max_len)


KAZAKH_LETTERS = set("әғқңөұүһі")
KAZAKH_WORDS = {"және", "өте", "жақсы", "емес", "жоқ", "бар", "бұл", "мен", "сапасы", "керек",
                "рахмет", "тауар", "ұнады", "келді", "үшін", "болды", "екен", "маған", "барлығы"}
RUSSIAN_WORDS = {"и", "не", "что", "очень", "это", "все", "всё", "как", "но", "на", "товар",
                 "хорошо", "пришел", "пришло", "качество", "спасибо", "просто", "нет", "за", "для"}


def guess_language(text):
    """Rough ru / kz / mix guess used ONLY to filter the labeling pool (never as a label).

    kz  = Kazakh-specific letters or Kazakh function words, almost no Russian function words.
    mix = clear signals of both. ru = otherwise. Brand names alone do not make a text 'mix'.
    The labeler (and the owner for the test set) decides the final language code.
    """
    words = re.findall(WORD, normalize(text, lowercase=True))
    kz = sum(1 for w in words if w in KAZAKH_WORDS or KAZAKH_LETTERS & set(w))
    ru = sum(1 for w in words if w in RUSSIAN_WORDS)
    if kz >= 2 and ru >= 2:
        return "mix"
    if kz >= 1 and ru <= 1:
        return "kz"
    return "ru"
