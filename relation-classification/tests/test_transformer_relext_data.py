import unittest
from pathlib import Path
import sys


HERE = Path(__file__).resolve()
RELATION_DIR = HERE.parents[1]
sys.path.insert(0, str(RELATION_DIR))

from transformer_relext import load_relation_sequences


class RelationTransformerDataTest(unittest.TestCase):
    def test_loads_non_empty_relation_sequences(self):
        data_path = RELATION_DIR.parent / "multi-task-learning" / "data" / "relations" / "zuco.relext.4eeg.5et.freq.avg.8.tsv"
        examples = load_relation_sequences(data_path, include_no_relation=False)

        self.assertGreater(len(examples), 0)
        self.assertNotIn("O", {example.label for example in examples})
        self.assertTrue(all(example.words for example in examples))
        self.assertTrue(all(len(example.words) == len(example.features) for example in examples))


if __name__ == "__main__":
    unittest.main()
