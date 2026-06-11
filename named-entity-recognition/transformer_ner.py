#!/usr/bin/env python

import argparse
import json
import math
import os
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


SEED = 113
PAD_TAG = -100


@dataclass
class NERSentence:
    words: list
    features: list
    tags: list


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _parse_feature_values(parts):
    values = []
    for value in parts[1:-1]:
        if value == "_":
            values.append(0.0)
        else:
            values.append(float(value))
    return values


def load_ner_sentences(data_path):
    data_path = Path(data_path)
    sentences = []
    words = []
    features = []
    tags = []

    with data_path.open(encoding="utf-8") as ner_file:
        for line in ner_file:
            line = line.strip()
            if not line:
                if words:
                    sentences.append(NERSentence(words=words, features=features, tags=tags))
                    words = []
                    features = []
                    tags = []
                continue
            parts = line.split("\t")
            words.append(parts[0])
            features.append(_parse_feature_values(parts))
            tags.append(parts[-1])

    if words:
        sentences.append(NERSentence(words=words, features=features, tags=tags))

    return sentences


def build_mappings(sentences):
    word_counts = Counter()
    tags = set()
    for sentence in sentences:
        word_counts.update(word.lower() for word in sentence.words)
        tags.update(sentence.tags)

    word_to_id = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in word_counts.most_common():
        if word not in word_to_id:
            word_to_id[word] = len(word_to_id)

    tag_to_id = {tag: idx for idx, tag in enumerate(sorted(tags))}
    id_to_tag = {idx: tag for tag, idx in tag_to_id.items()}
    return word_to_id, tag_to_id, id_to_tag


def vectorize_sentences(sentences, word_to_id, tag_to_id, max_length=None):
    if max_length is None:
        max_length = max(len(sentence.words) for sentence in sentences)

    feature_size = len(sentences[0].features[0])
    word_ids = np.zeros((len(sentences), max_length), dtype=np.int64)
    features = np.zeros((len(sentences), max_length, feature_size), dtype=np.float32)
    mask = np.zeros((len(sentences), max_length), dtype=np.float32)
    labels = np.full((len(sentences), max_length), PAD_TAG, dtype=np.int64)

    for row_idx, sentence in enumerate(sentences):
        for token_idx, word in enumerate(sentence.words[:max_length]):
            word_ids[row_idx, token_idx] = word_to_id.get(word.lower(), word_to_id["<UNK>"])
            features[row_idx, token_idx] = np.asarray(sentence.features[token_idx], dtype=np.float32)
            labels[row_idx, token_idx] = tag_to_id[sentence.tags[token_idx]]
            mask[row_idx, token_idx] = 1.0

    return word_ids, features, mask, labels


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


class NERTransformer(nn.Module):
    def __init__(self, vocab_size, feature_size, num_tags, use_cognitive_features, embedding_dim=100,
                 attention_dim=128, num_heads=4, hidden_units=256, dropout=0.5):
        super(NERTransformer, self).__init__()
        self.use_cognitive_features = use_cognitive_features
        self.word_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        input_dim = embedding_dim + feature_size if use_cognitive_features else embedding_dim
        self.attention = MultiHeadSelfAttention(input_dim=input_dim, attention_dim=attention_dim, num_heads=num_heads)
        self.attention_norm = nn.LayerNorm(attention_dim)
        self.feed_forward = nn.Linear(attention_dim, hidden_units)
        self.feed_forward_norm = nn.LayerNorm(hidden_units)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_units, num_tags)

    def forward(self, word_ids, features, mask):
        word_features = self.word_embedding(word_ids)
        if self.use_cognitive_features:
            inputs = torch.cat([word_features, features], dim=-1)
        else:
            inputs = word_features

        attention_output = self.attention(inputs, mask)
        attention_output = self.attention_norm(attention_output)
        hidden = torch.relu(self.feed_forward(attention_output))
        hidden = self.feed_forward_norm(hidden)
        hidden = self.dropout(hidden)
        return self.classifier(hidden)


def batch_iter(indices, batch_size, seed):
    rng = np.random.RandomState(seed)
    shuffled = np.array(indices)
    rng.shuffle(shuffled)
    for start in range(0, len(shuffled), batch_size):
        yield shuffled[start:start + batch_size]


def extract_entities(tags):
    entities = set()
    entity_type = None
    start = None

    def close_entity(end_index):
        if entity_type is not None:
            entities.add((entity_type, start, end_index))

    for idx, tag in enumerate(tags):
        if tag == "O":
            close_entity(idx - 1)
            entity_type = None
            start = None
            continue

        if "-" in tag:
            prefix, current_type = tag.split("-", 1)
        else:
            prefix, current_type = "B", tag

        if prefix == "B" or entity_type != current_type:
            close_entity(idx - 1)
            entity_type = current_type
            start = idx

    close_entity(len(tags) - 1)
    return entities


def entity_f1(true_tag_sequences, pred_tag_sequences):
    true_entities = set()
    pred_entities = set()
    for sent_idx, tags in enumerate(true_tag_sequences):
        true_entities.update((sent_idx,) + entity for entity in extract_entities(tags))
    for sent_idx, tags in enumerate(pred_tag_sequences):
        pred_entities.update((sent_idx,) + entity for entity in extract_entities(tags))

    tp = len(true_entities & pred_entities)
    precision = tp / float(len(pred_entities)) if pred_entities else 0.0
    recall = tp / float(len(true_entities)) if true_entities else 0.0
    f1 = 2 * precision * recall / float(precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1, len(true_entities), len(pred_entities)


def decode_predictions(label_ids, prediction_ids, mask, id_to_tag):
    true_sequences = []
    pred_sequences = []
    token_hits = 0
    token_total = 0

    for row_idx in range(label_ids.shape[0]):
        true_tags = []
        pred_tags = []
        for token_idx in range(label_ids.shape[1]):
            if mask[row_idx, token_idx] == 0:
                continue
            true_id = int(label_ids[row_idx, token_idx])
            pred_id = int(prediction_ids[row_idx, token_idx])
            true_tags.append(id_to_tag[true_id])
            pred_tags.append(id_to_tag[pred_id])
            token_hits += int(true_id == pred_id)
            token_total += 1
        true_sequences.append(true_tags)
        pred_sequences.append(pred_tags)

    precision, recall, f1, true_count, pred_count = entity_f1(true_sequences, pred_sequences)
    accuracy = token_hits / float(token_total) if token_total else 0.0
    return {
        "token_accuracy": accuracy,
        "entity_precision": precision,
        "entity_recall": recall,
        "entity_f1": f1,
        "true_entities": true_count,
        "predicted_entities": pred_count,
    }


def evaluate_model(model, word_ids, features, mask, labels, indices, id_to_tag):
    model.eval()
    with torch.no_grad():
        batch_words = torch.tensor(word_ids[indices], dtype=torch.long)
        batch_features = torch.tensor(features[indices], dtype=torch.float32)
        batch_mask = torch.tensor(mask[indices], dtype=torch.float32)
        logits = model(batch_words, batch_features, batch_mask)
        predictions = torch.argmax(logits, dim=-1).cpu().numpy()

    return decode_predictions(labels[indices], predictions, mask[indices], id_to_tag)


def class_weights_from_training_labels(labels, mask, train_idx, num_tags):
    train_labels = labels[train_idx][mask[train_idx].astype(bool)]
    counts = np.bincount(train_labels, minlength=num_tags).astype(np.float32)
    counts[counts == 0.0] = 1.0
    weights = np.sqrt(train_labels.shape[0] / (num_tags * counts))
    weights = np.minimum(weights, 8.0)
    return torch.tensor(weights, dtype=torch.float32)


def run_fold(word_ids, features, mask, labels, train_idx, dev_idx, id_to_tag, config, use_cognitive_features):
    train_features = features[train_idx]
    all_features = normalize_features(train_features, features.copy(), mask[train_idx], mask)

    model = NERTransformer(
        vocab_size=int(word_ids.max()) + 1,
        feature_size=features.shape[-1],
        num_tags=len(id_to_tag),
        use_cognitive_features=use_cognitive_features,
        embedding_dim=config["embedding_dim"],
        attention_dim=config["attention_dim"],
        num_heads=config["num_heads"],
        hidden_units=config["hidden_units"],
        dropout=config["dropout"],
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    class_weights = class_weights_from_training_labels(labels, mask, train_idx, len(id_to_tag))
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=PAD_TAG)
    best_entity_f1 = -1.0
    best_metrics = None
    patience_left = config["patience"]

    for epoch in range(config["epochs"]):
        model.train()
        for batch in batch_iter(train_idx, config["batch_size"], SEED + epoch):
            batch_words = torch.tensor(word_ids[batch], dtype=torch.long)
            batch_features = torch.tensor(all_features[batch], dtype=torch.float32)
            batch_mask = torch.tensor(mask[batch], dtype=torch.float32)
            batch_labels = torch.tensor(labels[batch], dtype=torch.long)

            optimizer.zero_grad()
            logits = model(batch_words, batch_features, batch_mask)
            loss = criterion(logits.view(-1, logits.size(-1)), batch_labels.view(-1))
            loss.backward()
            optimizer.step()

        metrics = evaluate_model(model, word_ids, all_features, mask, labels, dev_idx, id_to_tag)
        if metrics["entity_f1"] > best_entity_f1:
            best_entity_f1 = metrics["entity_f1"]
            best_metrics = metrics
            patience_left = config["patience"]
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    return best_metrics


def mean_metric(fold_results, key):
    return float(np.mean([fold[key] for fold in fold_results]))


def run_experiment(args):
    set_seed(SEED)
    sentences = load_ner_sentences(args.data)
    word_to_id, tag_to_id, id_to_tag = build_mappings(sentences)
    word_ids, features, mask, labels = vectorize_sentences(sentences, word_to_id, tag_to_id)
    folds = kfold_indices(len(sentences), args.folds, SEED)

    config = {
        "embedding_dim": args.embedding_dim,
        "attention_dim": args.attention_dim,
        "num_heads": args.num_heads,
        "hidden_units": args.hidden_units,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
    }

    results = {"dataset": str(args.data), "n_sentences": len(sentences), "n_tags": len(tag_to_id), "tags": tag_to_id, "runs": {}}
    for run_name, use_cognitive in [("word_only", False), ("word_plus_cognitive", True)]:
        fold_results = []
        for fold_id, dev_idx in enumerate(folds, start=1):
            train_idx = np.setdiff1d(np.arange(len(sentences)), dev_idx)
            metrics = run_fold(word_ids, features, mask, labels, train_idx, dev_idx, id_to_tag, config, use_cognitive)
            metrics["fold"] = fold_id
            metrics["n_train"] = int(len(train_idx))
            metrics["n_dev"] = int(len(dev_idx))
            fold_results.append(metrics)
            print("{} fold {} token_acc {:.4f} entity_f1 {:.4f}".format(run_name, fold_id, metrics["token_accuracy"], metrics["entity_f1"]))
        results["runs"][run_name] = {
            "folds": fold_results,
            "mean_token_accuracy": mean_metric(fold_results, "token_accuracy"),
            "mean_entity_precision": mean_metric(fold_results, "entity_precision"),
            "mean_entity_recall": mean_metric(fold_results, "entity_recall"),
            "mean_entity_f1": mean_metric(fold_results, "entity_f1"),
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, indent=2, sort_keys=True)

    print("Saved NER transformer results to {}".format(output_path))
    print(json.dumps({run: {"mean_token_accuracy": vals["mean_token_accuracy"], "mean_entity_f1": vals["mean_entity_f1"]} for run, vals in results["runs"].items()}, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/zuco.8.tsv")
    parser.add_argument("--output", default="Results_files/future_work_transformer_ner/results.json")
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--embedding-dim", type=int, default=100)
    parser.add_argument("--attention-dim", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--hidden-units", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.00001)
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
