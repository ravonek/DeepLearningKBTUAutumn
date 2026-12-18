"""Model shapes, padding/packing, gradient flow; a tiny local Transformer (no download)."""
import torch

from src.data import lstm_collate
from src.models import BiLSTMClassifier, build_transformer, count_parameters


def test_lstm_output_shape():
    model = BiLSTMClassifier(vocab_size=50, num_classes=4, embedding_dim=8, hidden_dim=6)
    batch = lstm_collate([([2, 3, 4], 0), ([5], 1), ([6, 7], 2)])
    assert batch["input_ids"].shape == (3, 3)
    assert model(batch["input_ids"], batch["lengths"]).shape == (3, 4)


def test_padding_does_not_change_lstm_output():
    """Packing must make extra <PAD> tokens invisible to the LSTM."""
    torch.manual_seed(0)
    model = BiLSTMClassifier(vocab_size=50, num_classes=4, embedding_dim=8, hidden_dim=6).eval()
    short = model(torch.tensor([[2, 3, 4]]), torch.tensor([3]))
    padded = model(torch.tensor([[2, 3, 4, 0, 0, 0]]), torch.tensor([3]))
    assert torch.allclose(short, padded, atol=1e-6)


def test_gradients_reach_embeddings_but_not_pad_row():
    model = BiLSTMClassifier(vocab_size=20, num_classes=4, embedding_dim=8, hidden_dim=6)
    batch = lstm_collate([([2, 3, 4], 0), ([5], 1)])
    loss = torch.nn.functional.cross_entropy(model(batch["input_ids"], batch["lengths"]),
                                             batch["labels"])
    loss.backward()
    grad = model.embedding.weight.grad
    assert grad[2].abs().sum() > 0
    assert grad[0].abs().sum() == 0      # padding_idx gets no gradient
    assert all(p.grad is not None for p in model.parameters())


def test_tiny_transformer_shapes(tiny_hf_dir, labels):
    model = build_transformer(tiny_hf_dir, labels, pretrained=False)
    ids = torch.tensor([[2, 5, 6, 3], [2, 7, 3, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
    logits = model(input_ids=ids, attention_mask=mask).logits
    assert logits.shape == (2, 4)
    assert model.config.id2label[3] == "wrong_item"
    total, trainable = count_parameters(model)
    assert total == trainable > 0
