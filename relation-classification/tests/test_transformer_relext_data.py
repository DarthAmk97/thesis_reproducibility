import unittest
from pathlib import Path
import sys
import tempfile


HERE = Path(__file__).resolve()
RELATION_DIR = HERE.parents[1]
sys.path.insert(0, str(RELATION_DIR))

import torch

from transformer_relext import (
    build_class_weights,
    build_relative_position_ids,
    build_vocabulary,
    load_pretrained_embeddings,
    load_relation_sequences,
    select_feature_group,
    vectorize_examples,
)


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
        word_ids, char_ids, features, mask, entity_mask, rel_pos_first, rel_pos_second, labels = vectorize_examples(examples, word_to_id, label_to_id, char_to_id)

        self.assertEqual(word_ids.shape[:2], char_ids.shape[:2])
        self.assertEqual(features.shape[:2], word_ids.shape[:2])
        self.assertEqual(mask.shape, word_ids.shape)
        self.assertEqual(entity_mask.shape, word_ids.shape)
        self.assertEqual(rel_pos_first.shape, word_ids.shape)
        self.assertEqual(rel_pos_second.shape, word_ids.shape)
        self.assertGreater(entity_mask.sum(), 0)
        self.assertGreater(rel_pos_first.sum(), 0)
        self.assertGreater(rel_pos_second.sum(), 0)
        self.assertGreater(char_ids.shape[2], 0)

    def test_builds_class_weights_for_imbalanced_training_labels(self):
        labels = torch.tensor([0, 0, 0, 1, 2], dtype=torch.long)
        weights = build_class_weights(labels, num_classes=3)

        self.assertEqual(weights.shape[0], 3)
        self.assertGreater(weights[1].item(), weights[0].item())
        self.assertGreater(weights[2].item(), weights[0].item())

    def test_loads_pretrained_embedding_matrix_for_known_words(self):
        word_to_id = {"<PAD>": 0, "<UNK>": 1, "known": 2, "missing": 3}
        with tempfile.TemporaryDirectory() as tmp_dir:
            embedding_path = Path(tmp_dir) / "tiny_glove.txt"
            embedding_path.write_text("known 0.1 0.2 0.3\nother 0.4 0.5 0.6\n", encoding="utf-8")

            matrix, stats = load_pretrained_embeddings(embedding_path, word_to_id)

        self.assertEqual(matrix.shape, (4, 3))
        self.assertTrue((matrix[0] == 0.0).all())
        self.assertAlmostEqual(float(matrix[word_to_id["known"], 0]), 0.1, places=6)
        self.assertAlmostEqual(float(matrix[word_to_id["known"], 2]), 0.3, places=6)
        self.assertEqual(stats["matched_words"], 1)
        self.assertEqual(stats["embedding_dim"], 3)

    def test_builds_relative_position_ids_around_entity_mentions(self):
        first, second = build_relative_position_ids([0, 1, 0, 1, 0], max_distance=2)

        self.assertEqual(first, [2, 3, 4, 5, 5])
        self.assertEqual(second, [1, 1, 2, 3, 4])

    def test_selects_relation_feature_groups_without_frequency_leakage(self):
        features = torch.arange(2 * 3 * 10, dtype=torch.float32).view(2, 3, 10).numpy()

        eeg = select_feature_group(features, "eeg")
        et = select_feature_group(features, "et")
        eeg_et = select_feature_group(features, "eeg_et")
        freq = select_feature_group(features, "freq")

        self.assertEqual(eeg.shape[-1], 4)
        self.assertEqual(et.shape[-1], 5)
        self.assertEqual(eeg_et.shape[-1], 9)
        self.assertEqual(freq.shape[-1], 1)
        self.assertTrue((eeg == features[:, :, :4]).all())
        self.assertTrue((et == features[:, :, 4:9]).all())
        self.assertTrue((eeg_et == features[:, :, :9]).all())
        self.assertTrue((freq == features[:, :, 9:10]).all())


if __name__ == "__main__":
    unittest.main()
