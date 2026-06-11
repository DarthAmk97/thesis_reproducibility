#!/usr/bin/env python

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


SEED = 113


@dataclass
class RelationExample:
    example_id: str
    words: list
    features: list
    entity_mask: list
    label: str


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _feature_values(parts):
    values = []
    for value in parts[6:]:
        if value == "_":
            values.append(0.0)
        else:
            values.append(float(value))
    return values


def _relation_label(rows):
    labels = [row[5] for row in rows if row[5] != "O"]
    if not labels:
        return "O"
    label = labels[0]
    if "-" in label:
        return label.split("-", 1)[1]
    return label


def load_relation_sequences(data_path, include_no_relation=False):
    grouped_rows = defaultdict(list)
    data_path = Path(data_path)

    with data_path.open(encoding="utf-8") as relation_file:
        for line in relation_file:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            key = (parts[0], parts[1])
            grouped_rows[key].append(parts)

    examples = []
    for key in sorted(grouped_rows.keys()):
        rows = grouped_rows[key]
        label = _relation_label(rows)
        if label == "O" and not include_no_relation:
            continue
        words = [row[3] for row in rows]
        features = [_feature_values(row) for row in rows]
        entity_mask = [0 if row[5] == "O" else 1 for row in rows]
        examples.append(
            RelationExample(
                example_id="{}:{}".format(key[0], key[1]),
                words=words,
                features=features,
                entity_mask=entity_mask,
                label=label,
            )
        )

    return examples


def build_vocabulary(examples):
    word_counts = Counter()
    char_counts = Counter()
    labels = []
    for example in examples:
        word_counts.update(word.lower() for word in example.words)
        for word in example.words:
            char_counts.update(word)
        labels.append(example.label)

    word_to_id = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in word_counts.most_common():
        if word not in word_to_id:
            word_to_id[word] = len(word_to_id)

    char_to_id = {"<PAD>": 0, "<UNK>": 1}
    for char, _ in char_counts.most_common():
        if char not in char_to_id:
            char_to_id[char] = len(char_to_id)

    label_to_id = {label: idx for idx, label in enumerate(sorted(set(labels)))}
    return word_to_id, label_to_id, char_to_id


def build_relative_position_ids(entity_mask, max_distance=60):
    entity_positions = [idx for idx, value in enumerate(entity_mask) if value]
    if not entity_positions:
        return [0] * len(entity_mask), [0] * len(entity_mask)

    first_entity_pos = entity_positions[0]
    second_entity_pos = entity_positions[-1]

    def distance_id(position, entity_position):
        distance = position - entity_position
        distance = max(-max_distance, min(max_distance, distance))
        return distance + max_distance + 1

    first_positions = [distance_id(idx, first_entity_pos) for idx in range(len(entity_mask))]
    second_positions = [distance_id(idx, second_entity_pos) for idx in range(len(entity_mask))]
    return first_positions, second_positions


def vectorize_examples(examples, word_to_id, label_to_id, char_to_id, max_length=None, max_word_length=None,
                       max_relative_distance=60):
    if max_length is None:
        max_length = max(len(example.words) for example in examples)
    if max_word_length is None:
        max_word_length = max(len(word) for example in examples for word in example.words)

    feature_size = len(examples[0].features[0])
    word_ids = np.zeros((len(examples), max_length), dtype=np.int64)
    char_ids = np.zeros((len(examples), max_length, max_word_length), dtype=np.int64)
    features = np.zeros((len(examples), max_length, feature_size), dtype=np.float32)
    mask = np.zeros((len(examples), max_length), dtype=np.float32)
    entity_mask = np.zeros((len(examples), max_length), dtype=np.float32)
    rel_pos_first = np.zeros((len(examples), max_length), dtype=np.int64)
    rel_pos_second = np.zeros((len(examples), max_length), dtype=np.int64)
    labels = np.zeros((len(examples),), dtype=np.int64)

    for row_idx, example in enumerate(examples):
        labels[row_idx] = label_to_id[example.label]
        first_positions, second_positions = build_relative_position_ids(
            example.entity_mask,
            max_distance=max_relative_distance,
        )
        for token_idx, word in enumerate(example.words[:max_length]):
            word_ids[row_idx, token_idx] = word_to_id.get(word.lower(), word_to_id["<UNK>"])
            for char_idx, char in enumerate(word[:max_word_length]):
                char_ids[row_idx, token_idx, char_idx] = char_to_id.get(char, char_to_id["<UNK>"])
            features[row_idx, token_idx] = np.asarray(example.features[token_idx], dtype=np.float32)
            entity_mask[row_idx, token_idx] = float(example.entity_mask[token_idx])
            rel_pos_first[row_idx, token_idx] = first_positions[token_idx]
            rel_pos_second[row_idx, token_idx] = second_positions[token_idx]
            mask[row_idx, token_idx] = 1.0

    return word_ids, char_ids, features, mask, entity_mask, rel_pos_first, rel_pos_second, labels


def load_pretrained_embeddings(embedding_path, word_to_id, embedding_dim=None):
    embedding_path = Path(embedding_path)
    if embedding_dim is None:
        with embedding_path.open(encoding="utf-8") as embedding_file:
            for line in embedding_file:
                parts = line.strip().split()
                if len(parts) > 2:
                    embedding_dim = len(parts) - 1
                    break
    if embedding_dim is None:
        raise ValueError("No vectors found in {}".format(embedding_path))

    rng = np.random.RandomState(SEED)
    matrix = rng.uniform(-0.05, 0.05, (len(word_to_id), embedding_dim)).astype(np.float32)
    matrix[word_to_id["<PAD>"]] = 0.0

    matched_words = 0
    loaded_vectors = 0
    matched_vocab = set()
    with embedding_path.open(encoding="utf-8") as embedding_file:
        for line in embedding_file:
            parts = line.strip().split()
            if len(parts) != embedding_dim + 1:
                continue
            loaded_vectors += 1
            word = parts[0].lower()
            if word not in word_to_id or word in matched_vocab:
                continue
            matrix[word_to_id[word]] = np.asarray(parts[1:], dtype=np.float32)
            matched_words += 1
            matched_vocab.add(word)

    stats = {
        "path": str(embedding_path),
        "embedding_dim": int(embedding_dim),
        "loaded_vectors": int(loaded_vectors),
        "matched_words": int(matched_words),
        "vocabulary_words": int(len(word_to_id)),
    }
    return matrix, stats


def select_feature_group(features, feature_group):
    if feature_group == "all":
        return features
    if feature_group == "eeg":
        return features[:, :, :4]
    if feature_group == "et":
        return features[:, :, 4:9]
    if feature_group == "eeg_et":
        return features[:, :, :9]
    if feature_group == "freq":
        return features[:, :, 9:10]
    raise ValueError("Unknown feature_group: {}".format(feature_group))


def normalize_features(train_features, all_features, train_mask, all_mask):
    train_values = train_features[train_mask.astype(bool)]
    mean = train_values.mean(axis=0)
    std = train_values.std(axis=0)
    std[std == 0.0] = 1.0
    normalized = (all_features - mean) / std
    normalized[all_mask == 0] = 0.0
    return normalized.astype(np.float32)


def kfold_indices(n_items, n_folds, seed):
    indices = np.arange(n_items)
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)
    return [fold for fold in np.array_split(indices, n_folds) if len(fold) > 0]


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, input_dim, attention_dim, num_heads):
        super(MultiHeadSelfAttention, self).__init__()
        if attention_dim % num_heads != 0:
            raise ValueError("attention_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = attention_dim // num_heads
        self.query = nn.Linear(input_dim, attention_dim)
        self.key = nn.Linear(input_dim, attention_dim)
        self.value = nn.Linear(input_dim, attention_dim)
        self.output = nn.Linear(attention_dim, attention_dim)

    def _split_heads(self, tensor):
        batch_size, seq_len, _ = tensor.size()
        tensor = tensor.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return tensor.transpose(1, 2)

    def forward(self, inputs, mask):
        queries = self._split_heads(self.query(inputs))
        keys = self._split_heads(self.key(inputs))
        values = self._split_heads(self.value(inputs))

        scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        attention_mask = mask[:, None, None, :].bool()
        scores = scores.masked_fill(~attention_mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        attended = torch.matmul(weights, values)
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(inputs.size(0), inputs.size(1), self.num_heads * self.head_dim)
        return torch.relu(self.output(attended))


class CharacterCNN(nn.Module):
    def __init__(self, char_vocab_size, char_dim=25, char_filters=50):
        super(CharacterCNN, self).__init__()
        self.char_embedding = nn.Embedding(char_vocab_size, char_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_dim, char_filters, kernel_size=3, padding=1)

    def forward(self, char_ids):
        batch_size, seq_len, word_len = char_ids.size()
        flat_chars = char_ids.view(batch_size * seq_len, word_len)
        embedded = self.char_embedding(flat_chars).transpose(1, 2)
        convolved = torch.relu(self.conv(embedded))
        pooled = torch.max(convolved, dim=2)[0]
        return pooled.view(batch_size, seq_len, -1)


class RelationTransformer(nn.Module):
    def __init__(self, vocab_size, char_vocab_size, feature_size, num_classes, use_cognitive_features, embedding_dim=100,
                 char_dim=25, char_filters=50, attention_dim=128, num_heads=4, hidden_units=256, dropout=0.5,
                 use_entity_pool=True, pretrained_embeddings=None, freeze_embeddings=False,
                 use_relative_positions=True, relative_position_vocab_size=122, relative_position_dim=20):
        super(RelationTransformer, self).__init__()
        self.use_cognitive_features = use_cognitive_features
        self.use_entity_pool = use_entity_pool
        self.use_relative_positions = use_relative_positions
        if pretrained_embeddings is None:
            self.word_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        else:
            pretrained_tensor = torch.tensor(pretrained_embeddings, dtype=torch.float32)
            embedding_dim = int(pretrained_tensor.size(1))
            self.word_embedding = nn.Embedding.from_pretrained(
                pretrained_tensor,
                freeze=freeze_embeddings,
                padding_idx=0,
            )
        self.char_cnn = CharacterCNN(char_vocab_size=char_vocab_size, char_dim=char_dim, char_filters=char_filters)
        input_dim = embedding_dim + char_filters
        if self.use_relative_positions:
            self.rel_pos_first_embedding = nn.Embedding(relative_position_vocab_size, relative_position_dim, padding_idx=0)
            self.rel_pos_second_embedding = nn.Embedding(relative_position_vocab_size, relative_position_dim, padding_idx=0)
            input_dim = input_dim + (2 * relative_position_dim)
        input_dim = input_dim + feature_size if use_cognitive_features else input_dim
        self.attention = MultiHeadSelfAttention(input_dim=input_dim, attention_dim=attention_dim, num_heads=num_heads)
        self.attention_norm = nn.LayerNorm(attention_dim)
        self.feed_forward = nn.Linear(attention_dim, hidden_units)
        self.feed_forward_norm = nn.LayerNorm(hidden_units)
        self.dropout = nn.Dropout(dropout)
        pooled_dim = hidden_units * 2 if use_entity_pool else hidden_units
        self.classifier = nn.Linear(pooled_dim, num_classes)

    def forward(self, word_ids, char_ids, features, mask, entity_mask, rel_pos_first, rel_pos_second):
        word_features = self.word_embedding(word_ids)
        char_features = self.char_cnn(char_ids) * mask[:, :, None]
        word_features = torch.cat([word_features, char_features], dim=-1)
        if self.use_relative_positions:
            first_position_features = self.rel_pos_first_embedding(rel_pos_first)
            second_position_features = self.rel_pos_second_embedding(rel_pos_second)
            position_features = torch.cat([first_position_features, second_position_features], dim=-1)
            word_features = torch.cat([word_features, position_features * mask[:, :, None]], dim=-1)
        if self.use_cognitive_features:
            inputs = torch.cat([word_features, features], dim=-1)
        else:
            inputs = word_features

        attention_output = self.attention(inputs, mask)
        attention_output = self.attention_norm(attention_output)
        hidden = torch.relu(self.feed_forward(attention_output))
        hidden = self.feed_forward_norm(hidden)
        hidden = hidden.masked_fill(mask[:, :, None] == 0, -1e9)
        pooled = hidden.max(dim=1)[0]
        if self.use_entity_pool:
            safe_entity_mask = entity_mask * mask
            entity_hidden = hidden.masked_fill(safe_entity_mask[:, :, None] == 0, -1e9)
            entity_pooled = entity_hidden.max(dim=1)[0]
            entity_pooled = torch.where(torch.isfinite(entity_pooled), entity_pooled, torch.zeros_like(entity_pooled))
            pooled = torch.cat([pooled, entity_pooled], dim=1)
        pooled = self.dropout(pooled)
        return self.classifier(pooled)


def batch_iter(indices, batch_size, seed):
    rng = np.random.RandomState(seed)
    shuffled = np.array(indices)
    rng.shuffle(shuffled)
    for start in range(0, len(shuffled), batch_size):
        yield shuffled[start:start + batch_size]


def precision_recall_f1(y_true, y_pred, labels):
    per_label = {}
    f1_values = []
    for label_id in labels:
        tp = int(((y_true == label_id) & (y_pred == label_id)).sum())
        fp = int(((y_true != label_id) & (y_pred == label_id)).sum())
        fn = int(((y_true == label_id) & (y_pred != label_id)).sum())
        precision = tp / float(tp + fp) if tp + fp > 0 else 0.0
        recall = tp / float(tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / float(precision + recall) if precision + recall > 0 else 0.0
        per_label[str(label_id)] = {"precision": precision, "recall": recall, "f1": f1, "support": int((y_true == label_id).sum())}
        f1_values.append(f1)

    accuracy = float((y_true == y_pred).mean())
    macro_f1 = float(np.mean(f1_values)) if f1_values else 0.0
    return accuracy, macro_f1, per_label


def build_class_weights(labels, num_classes):
    if isinstance(labels, torch.Tensor):
        train_labels = labels.cpu().numpy()
    else:
        train_labels = np.asarray(labels)
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    counts[counts == 0.0] = 1.0
    weights = np.sqrt(train_labels.shape[0] / (num_classes * counts))
    weights = np.minimum(weights, 8.0)
    return torch.tensor(weights, dtype=torch.float32)


def run_fold(word_ids, char_ids, features, mask, entity_mask, rel_pos_first, rel_pos_second, labels, train_idx, dev_idx, config,
             use_cognitive_features, pretrained_embedding_matrix=None):
    device = torch.device("cpu")
    train_features = features[train_idx]
    all_features = normalize_features(train_features, features.copy(), mask[train_idx], mask)

    model = RelationTransformer(
        vocab_size=int(word_ids.max()) + 1,
        char_vocab_size=int(char_ids.max()) + 1,
        feature_size=features.shape[-1],
        num_classes=int(labels.max()) + 1,
        use_cognitive_features=use_cognitive_features,
        embedding_dim=config["embedding_dim"],
        char_dim=config["char_dim"],
        char_filters=config["char_filters"],
        attention_dim=config["attention_dim"],
        num_heads=config["num_heads"],
        hidden_units=config["hidden_units"],
        dropout=config["dropout"],
        use_entity_pool=config["use_entity_pool"],
        pretrained_embeddings=pretrained_embedding_matrix,
        freeze_embeddings=config["freeze_embeddings"],
        use_relative_positions=config["use_relative_positions"],
        relative_position_vocab_size=config["relative_position_vocab_size"],
        relative_position_dim=config["relative_position_dim"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    class_weights = build_class_weights(labels[train_idx], int(labels.max()) + 1).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    best_macro_f1 = -1.0
    best_metrics = None
    patience_left = config["patience"]

    for epoch in range(config["epochs"]):
        model.train()
        for batch in batch_iter(train_idx, config["batch_size"], SEED + epoch):
            batch_words = torch.tensor(word_ids[batch], dtype=torch.long, device=device)
            batch_chars = torch.tensor(char_ids[batch], dtype=torch.long, device=device)
            batch_features = torch.tensor(all_features[batch], dtype=torch.float32, device=device)
            batch_mask = torch.tensor(mask[batch], dtype=torch.float32, device=device)
            batch_entity_mask = torch.tensor(entity_mask[batch], dtype=torch.float32, device=device)
            batch_rel_pos_first = torch.tensor(rel_pos_first[batch], dtype=torch.long, device=device)
            batch_rel_pos_second = torch.tensor(rel_pos_second[batch], dtype=torch.long, device=device)
            batch_labels = torch.tensor(labels[batch], dtype=torch.long, device=device)

            optimizer.zero_grad()
            logits = model(
                batch_words,
                batch_chars,
                batch_features,
                batch_mask,
                batch_entity_mask,
                batch_rel_pos_first,
                batch_rel_pos_second,
            )
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()

        metrics = evaluate_model(model, word_ids, char_ids, all_features, mask, entity_mask, rel_pos_first, rel_pos_second, labels, dev_idx)
        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_metrics = metrics
            patience_left = config["patience"]
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    return best_metrics


def evaluate_model(model, word_ids, char_ids, features, mask, entity_mask, rel_pos_first, rel_pos_second, labels, indices):
    model.eval()
    with torch.no_grad():
        batch_words = torch.tensor(word_ids[indices], dtype=torch.long)
        batch_chars = torch.tensor(char_ids[indices], dtype=torch.long)
        batch_features = torch.tensor(features[indices], dtype=torch.float32)
        batch_mask = torch.tensor(mask[indices], dtype=torch.float32)
        batch_entity_mask = torch.tensor(entity_mask[indices], dtype=torch.float32)
        batch_rel_pos_first = torch.tensor(rel_pos_first[indices], dtype=torch.long)
        batch_rel_pos_second = torch.tensor(rel_pos_second[indices], dtype=torch.long)
        logits = model(
            batch_words,
            batch_chars,
            batch_features,
            batch_mask,
            batch_entity_mask,
            batch_rel_pos_first,
            batch_rel_pos_second,
        )
        predictions = torch.argmax(logits, dim=1).cpu().numpy()

    true_labels = labels[indices]
    accuracy, macro_f1, per_label = precision_recall_f1(true_labels, predictions, sorted(set(labels.tolist())))
    return {"accuracy": accuracy, "macro_f1": macro_f1, "per_label": per_label}


def mean_metric(fold_results, key):
    return float(np.mean([fold[key] for fold in fold_results]))


def run_experiment(args):
    set_seed(SEED)
    examples = load_relation_sequences(args.data, include_no_relation=args.include_no_relation)
    word_to_id, label_to_id, char_to_id = build_vocabulary(examples)
    pretrained_embedding_matrix = None
    pretrained_embedding_stats = None
    if args.pretrained_embeddings:
        pretrained_embedding_matrix, pretrained_embedding_stats = load_pretrained_embeddings(
            args.pretrained_embeddings,
            word_to_id,
        )
        args.embedding_dim = pretrained_embedding_stats["embedding_dim"]

    word_ids, char_ids, features, mask, entity_mask, rel_pos_first, rel_pos_second, labels = vectorize_examples(
        examples,
        word_to_id,
        label_to_id,
        char_to_id,
        max_word_length=args.max_word_length,
        max_relative_distance=args.max_relative_distance,
    )
    features = select_feature_group(features, args.feature_group)
    folds = kfold_indices(len(examples), args.folds, SEED)

    config = {
        "embedding_dim": args.embedding_dim,
        "char_dim": args.char_dim,
        "char_filters": args.char_filters,
        "attention_dim": args.attention_dim,
        "num_heads": args.num_heads,
        "hidden_units": args.hidden_units,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "use_entity_pool": not args.no_entity_pool,
        "freeze_embeddings": args.freeze_embeddings,
        "use_relative_positions": not args.no_relative_positions,
        "relative_position_dim": args.relative_position_dim,
        "relative_position_vocab_size": (2 * args.max_relative_distance) + 2,
        "max_relative_distance": args.max_relative_distance,
        "feature_group": args.feature_group,
    }

    results = {
        "dataset": str(args.data),
        "n_examples": len(examples),
        "n_labels": len(label_to_id),
        "labels": label_to_id,
        "n_chars": len(char_to_id),
        "pretrained_embedding_stats": pretrained_embedding_stats,
        "config": config,
        "runs": {},
    }
    for run_name, use_cognitive in [("word_only", False), ("word_plus_cognitive", True)]:
        fold_results = []
        for fold_id, dev_idx in enumerate(folds, start=1):
            train_idx = np.setdiff1d(np.arange(len(examples)), dev_idx)
            metrics = run_fold(
                word_ids,
                char_ids,
                features,
                mask,
                entity_mask,
                rel_pos_first,
                rel_pos_second,
                labels,
                train_idx,
                dev_idx,
                config,
                use_cognitive,
                pretrained_embedding_matrix,
            )
            metrics["fold"] = fold_id
            metrics["n_train"] = int(len(train_idx))
            metrics["n_dev"] = int(len(dev_idx))
            fold_results.append(metrics)
            print("{} fold {} accuracy {:.4f} macro_f1 {:.4f}".format(run_name, fold_id, metrics["accuracy"], metrics["macro_f1"]))
        results["runs"][run_name] = {
            "folds": fold_results,
            "mean_accuracy": mean_metric(fold_results, "accuracy"),
            "mean_macro_f1": mean_metric(fold_results, "macro_f1"),
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2, sort_keys=True)

    print("Saved relation transformer results to {}".format(output_path))
    print(json.dumps({run: {"mean_accuracy": vals["mean_accuracy"], "mean_macro_f1": vals["mean_macro_f1"]} for run, vals in results["runs"].items()}, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../multi-task-learning/data/relations/zuco.relext.4eeg.5et.freq.avg.8.tsv")
    parser.add_argument("--output", default="Results_files/future_work_transformer_relation/results.json")
    parser.add_argument("--include-no-relation", action="store_true")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--embedding-dim", type=int, default=100)
    parser.add_argument("--char-dim", type=int, default=25)
    parser.add_argument("--char-filters", type=int, default=50)
    parser.add_argument("--max-word-length", type=int, default=30)
    parser.add_argument("--attention-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--hidden-units", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.00001)
    parser.add_argument("--no-entity-pool", action="store_true")
    parser.add_argument("--pretrained-embeddings", default=None)
    parser.add_argument("--freeze-embeddings", action="store_true")
    parser.add_argument("--no-relative-positions", action="store_true")
    parser.add_argument("--relative-position-dim", type=int, default=20)
    parser.add_argument("--max-relative-distance", type=int, default=60)
    parser.add_argument("--feature-group", choices=["all", "eeg_et", "eeg", "et", "freq"], default="all")
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
