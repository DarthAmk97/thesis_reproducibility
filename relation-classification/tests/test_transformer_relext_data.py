import unittest
from pathlib import Path
import sys


HERE = Path(__file__).resolve()
RELATION_DIR = HERE.parents[1]
sys.path.insert(0, str(RELATION_DIR))

import torch

from transformer_relext import build_class_weights, build_vocabulary, load_relation_sequences, vectorize_examples


class RelationTransformerDataTest(unittest.TestCase):
    def test_loads_non_empty_relation_sequences(self):
        data_path = RELATION_DIR.parent / "multi-task-learning" / "data" / "relations" / "zuco.relext.4eeg.5et.freq.avg.8.tsv"
        examples = load_relation_sequences(data_path, include_no_relation=False)

        self.assertGreater(len(examples), 0)
        self.assertNotIn("O", {example.label for example in examples})
        self.assertTrue(all(example.words for example in examples))
        self.assertTrue(all(len(example.words) == len(example.features) for example in examples))
        self.assertTrue(all(len(example.words) == len(example.entity_mask) for example in examples))
        self.assertTrue(any(any(example.entity_mask) for example in examples))

    def test_vectorizes_character_inputs(self):
        data_path = RELATION_DIR.parent / "multi-task-learning" / "data" / "relations" / "zuco.relext.4eeg.5et.freq.avg.8.tsv"
        examples = load_relation_sequences(data_path, include_no_relation=False)[:5]
        word_to_id, label_to_id, char_to_id = build_vocabulary(examples)
        word_ids, char_ids, features, mask, entity_mask, labels = vectorize_examples(examples, word_to_id, label_to_id, char_to_id)

        self.assertEqual(word_ids.shape[:2], char_ids.shape[:2])
        self.assertEqual(features.shape[:2], word_ids.shape[:2])
        self.assertEqual(mask.shape, word_ids.shape)
        self.assertEqual(entity_mask.shape, word_ids.shape)
        self.assertGreater(entity_mask.sum(), 0)
        self.assertGreater(char_ids.shape[2], 0)

    def test_builds_class_weights_for_imbalanced_training_labels(self):
        labels = torch.tensor([0, 0, 0, 1, 2], dtype=torch.long)
        weights = build_class_weights(labels, num_classes=3)

        self.assertEqual(weights.shape[0], 3)
        self.assertGreater(weights[1].item(), weights[0].item())
        self.assertGreater(weights[2].item(), weights[0].item())


if __name__ == "__main__":
    unittest.main()
