import unittest
from pathlib import Path
import sys


HERE = Path(__file__).resolve()
NER_DIR = HERE.parents[1]
sys.path.insert(0, str(NER_DIR))

from transformer_ner import load_ner_sentences


class NERTransformerDataTest(unittest.TestCase):
    def test_loads_zuco_ner_sentences(self):
        data_path = NER_DIR / "data" / "zuco.8.tsv"
        sentences = load_ner_sentences(data_path)

        self.assertGreater(len(sentences), 0)
        self.assertTrue(all(sentence.words for sentence in sentences))
        self.assertTrue(all(len(sentence.words) == len(sentence.tags) for sentence in sentences))
        self.assertTrue(all(len(sentence.words) == len(sentence.features) for sentence in sentences))


if __name__ == "__main__":
    unittest.main()
