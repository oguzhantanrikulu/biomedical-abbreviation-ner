from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from ..data import LABELS, SentenceExample


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_LABEL = "<PAD>"


@dataclass
class BiLSTMConfig:
    embedding_dim: int = 128
    hidden_dim: int = 128
    dropout: float = 0.35
    batch_size: int = 32
    epochs: int = 10
    learning_rate: float = 1e-3
    patience: int = 3
    device: str = "cuda"


class TokenDataset(Dataset):
    def __init__(self, sentences: Sequence[SentenceExample], token_to_id: Dict[str, int], label_to_id: Dict[str, int]):
        self.examples = []
        for sentence in sentences:
            token_ids = [token_to_id.get(token.lower(), token_to_id[UNK_TOKEN]) for token in sentence.tokens]
            label_ids = [label_to_id[label] for label in sentence.labels]
            self.examples.append((torch.tensor(token_ids), torch.tensor(label_ids)))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        return self.examples[index]


class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size: int, num_labels: int, config: BiLSTMConfig):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, config.embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.hidden_dim * 2, num_labels)

    def forward(self, token_ids):
        embedded = self.embedding(token_ids)
        encoded, _ = self.encoder(embedded)
        encoded = self.dropout(encoded)
        return self.classifier(encoded)


def _collate_batch(batch):
    token_tensors, label_tensors = zip(*batch)
    token_ids = pad_sequence(token_tensors, batch_first=True, padding_value=0)
    label_ids = pad_sequence(label_tensors, batch_first=True, padding_value=0)
    mask = token_ids != 0
    return token_ids, label_ids, mask


def build_vocab(sentences: Sequence[SentenceExample]) -> Tuple[Dict[str, int], Dict[str, int]]:
    token_to_id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for sentence in sentences:
        for token in sentence.tokens:
            token = token.lower()
            if token not in token_to_id:
                token_to_id[token] = len(token_to_id)
    label_to_id = {PAD_LABEL: 0}
    for label in LABELS:
        label_to_id[label] = len(label_to_id)
    return token_to_id, label_to_id


def _decode_predictions(logits, mask, id_to_label):
    pred_ids = logits.argmax(dim=-1).detach().cpu()
    mask = mask.detach().cpu()
    sequences = []
    for pred_row, mask_row in zip(pred_ids, mask):
        seq = [id_to_label[int(label_id)] for label_id, keep in zip(pred_row, mask_row) if bool(keep)]
        sequences.append(seq)
    return sequences


def train_bilstm(
    train_sentences: Sequence[SentenceExample],
    val_sentences: Sequence[SentenceExample],
    config: BiLSTMConfig,
):
    token_to_id, label_to_id = build_vocab(train_sentences)
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(
        TokenDataset(train_sentences, token_to_id, label_to_id),
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=_collate_batch,
    )
    val_loader = DataLoader(
        TokenDataset(val_sentences, token_to_id, label_to_id),
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=_collate_batch,
    )

    model = BiLSTMTagger(len(token_to_id), len(label_to_id), config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)

    best_state = None
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    for epoch in range(config.epochs):
        model.train()
        train_loss = 0.0
        for token_ids, label_ids, mask in train_loader:
            token_ids = token_ids.to(device)
            label_ids = label_ids.to(device)
            optimizer.zero_grad()
            logits = model(token_ids)
            loss = loss_fn(logits.view(-1, logits.shape[-1]), label_ids.view(-1))
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item())

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for token_ids, label_ids, _ in val_loader:
                token_ids = token_ids.to(device)
                label_ids = label_ids.to(device)
                logits = model(token_ids)
                loss = loss_fn(logits.view(-1, logits.shape[-1]), label_ids.view(-1))
                val_loss += float(loss.item())

        train_loss /= max(len(train_loader), 1)
        val_loss /= max(len(val_loader), 1)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, token_to_id, label_to_id, id_to_label, history


def predict_bilstm(
    model: nn.Module,
    sentences: Sequence[SentenceExample],
    token_to_id: Dict[str, int],
    id_to_label: Dict[int, str],
    batch_size: int = 32,
    device_name: str = "cuda",
) -> List[List[str]]:
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    dataset = TokenDataset(
        sentences,
        token_to_id,
        {label: idx for idx, label in id_to_label.items()},
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate_batch)
    model = model.to(device)
    model.eval()
    predictions: List[List[str]] = []
    with torch.no_grad():
        for token_ids, _, mask in loader:
            token_ids = token_ids.to(device)
            mask = mask.to(device)
            logits = model(token_ids)
            predictions.extend(_decode_predictions(logits, mask, id_to_label))
    return predictions

