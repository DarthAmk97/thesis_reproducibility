import unittest
from pathlib import Path
import sys
import tempfile


HERE = Path(__file__).resolve()
NER_DIR = HERE.parents[1]
sys.path.insert(0, str(NER_DIR))

import torch

from transformer_ner import (
    LinearChainCRF,
    build_mappings,
    load_ner_sentences,
    load_pretrained_embeddings,
    select_feature_group,
    vectorize_sentences,
)


class NERTransformerDataTest(unittest.TestCase):
    def test_loads_zuco_ner_sentences(self):
        data_path = NER_DIR / "data" / "zuco.8.tsv"
        sentences = load_ner_sentences(data_path)

        self.assertGreater(len(sentences), 0)
        self.assertTrue(all(sentence.words for sentence in sentences))
        self.assertTrue(all(len(sentence.words) == len(sentence.tags) for sentence in sentences))
        self.assertTrue(all(len(sentence.words) == len(sentence.features) for sentence in sentences))

    def test_vectorizes_character_inputs(self):
        data_path = NER_DIR / "data" / "zuco.8.tsv"
        sentences = load_ner_sentences(data_path)[:3]
        word_to_id, tag_to_id, id_to_tag, char_to_id = build_mappings(sentences)
        word_ids, char_ids, features, mask, labels = vectorize_sentences(sentences, word_to_id, tag_to_id, char_to_id)

        self.assertEqual(word_ids.shape[:2], char_ids.shape[:2])
        self.assertEqual(features.shape[:2], word_ids.shape[:2])
        self.assertEqual(mask.shape, word_ids.shape)
        self.assertGreater(char_ids.shape[2], 0)

    def test_crf_decodes_one_path_per_sentence(self):
        crf = LinearChainCRF(num_tags=3)
        emissions = torch.randn(2, 4, 3)
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.float32)
        paths = crf.decode(emissions, mask)

        self.assertEqual(len(paths), 2)
        self.assertEqual(len(paths[0]), 4)
        self.assertEqual(len(paths[1]), 2)

    def test_loads_pretrained_embedding_matrix_for_known_words(self):
        word_to_id = {"<PAD>": 0, "<UNK>": 1, "london": 2, "missing": 3}
        with tempfile.TemporaryDirectory() as tmp_dir:
            embedding_path = Path(tmp_dir) / "tiny_glove.txt"
            embedding_path.write_text("london 0.1 0.2 0.3\nother 0.4 0.5 0.6\n", encoding="utf-8")

            matrix, stats = load_pretrained_embeddings(embedding_path, word_to_id)

        self.assertEqual(matrix.shape, (4, 3))
        self.assertTrue((matrix[0] == 0.0).all())
        self.assertAlmostEqual(float(matrix[word_to_id["london"], 1]), 0.2, places=6)
        self.assertEqual(stats["matched_words"], 1)
        self.assertEqual(stats["embedding_dim"], 3)

    def test_selects_ner_feature_groups_by_readme_order(self):
        features = torch.arange(2 * 3 * 25, dtype=torch.float32).view(2, 3, 25).numpy()

        et = select_feature_group(features, "et")
        eeg = select_feature_group(features, "eeg")
        both = select_feature_group(features, "all")

        self.assertEqual(et.shape[-1], 17)
        self.assertEqual(eeg.shape[-1], 8)
        self.assertEqual(both.shape[-1], 25)
        self.assertTrue((et == features[:, :, :17]).all())
        self.assertTrue((eeg == features[:, :, 17:25]).all())


if __name__ == "__main__":
    unittest.main()
