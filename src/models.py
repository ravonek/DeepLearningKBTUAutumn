"""The two models: a BiLSTM trained from scratch and a pretrained Transformer classifier."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class BiLSTMClassifier(nn.Module):
    """Embedding -> 1-layer BiLSTM -> [last forward ; last backward] -> Dropout -> Linear.

    Shapes (B = batch size, T = longest sequence in the batch, E = embedding_dim,
    H = hidden_dim, C = number of classes):
        input_ids  [B, T]  token ids, 0 = <PAD>
        lengths    [B]     real lengths before padding
        embedded   [B, T, E]
        h_n        [2, B, H]   (num_layers * 2 directions, one layer here)
        features   [B, 2H]     concat of final forward and final backward hidden states
        logits     [B, C]      raw scores; softmax is applied only when probabilities are needed
    """

    def __init__(self, vocab_size, num_classes, embedding_dim=128, hidden_dim=128,
                 num_layers=1, dropout=0.3):
        super().__init__()
        # padding_idx=0: the <PAD> vector stays zero and gets no gradient.
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_dim, num_classes)

    def forward(self, input_ids, lengths):
        """Return logits [B, C] for padded ids [B, T] with true lengths [B]."""
        embedded = self.embedding(input_ids)
        # Packing makes the LSTM stop at each sequence's real end, so the final hidden
        # state is not computed over <PAD> tokens. lengths must be on the CPU.
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        # h_n[-2] = last layer forward direction, h_n[-1] = last layer backward direction.
        features = torch.cat([h_n[-2], h_n[-1]], dim=1)
        return self.classifier(self.dropout(features))


def build_lstm(vocab_size, num_classes, model_cfg):
    """Create a BiLSTMClassifier from the `model:` section of configs/lstm.yaml."""
    return BiLSTMClassifier(vocab_size, num_classes,
                            embedding_dim=model_cfg["embedding_dim"],
                            hidden_dim=model_cfg["hidden_dim"],
                            num_layers=model_cfg["num_layers"],
                            dropout=model_cfg["dropout"])


def build_transformer(name_or_path, labels, revision=None, pretrained=True):
    """Load a sequence-classification Transformer with a new head of len(labels) outputs.

    pretrained=True: download/load the pretrained weights (the classification head is new
    and randomly initialised). pretrained=False: random weights from the config only
    (used by unit tests with a tiny local config, no download).
    """
    from transformers import AutoConfig, AutoModelForSequenceClassification
    id2label = {i: name for i, name in enumerate(labels)}
    label2id = {name: i for i, name in enumerate(labels)}
    if pretrained:
        return AutoModelForSequenceClassification.from_pretrained(
            name_or_path, revision=revision, num_labels=len(labels),
            id2label=id2label, label2id=label2id)
    config = AutoConfig.from_pretrained(name_or_path, num_labels=len(labels),
                                        id2label=id2label, label2id=label2id)
    return AutoModelForSequenceClassification.from_config(config)


def count_parameters(model):
    """Return (total, trainable) parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
