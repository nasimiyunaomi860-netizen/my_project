import unittest
from glosser import Glosser
from glosser.preprocess import tokenise


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.g = Glosser()

    def test_tokenise_splits_punctuation(self):
        self.assertEqual(tokenise("Watoto wanasoma."), ["Watoto", "wanasoma", "."])

    def test_verb_with_object_marker(self):
        a = self.g.gloss("alimpenda")[0]
        self.assertEqual(a.segmented(), "a-li-m-pend-a")
        self.assertEqual(a.pos, "VERB")

    def test_noun_class_prefix(self):
        a = self.g.gloss("vitabu")[0]
        self.assertEqual(a.glossed(), "8-book")

    def test_oov_is_flagged_not_crashed(self):
        self.assertEqual(self.g.gloss("daktari")[0].pos, "UNK")

    def test_function_word(self):
        self.assertEqual(self.g.gloss("leo")[0].pos, "ADV")

    def test_interlinear_has_four_rows(self):
        out = self.g.interlinear(self.g.gloss("Watoto wanasoma vitabu."))
        self.assertEqual(len(out.splitlines()), 4)


if __name__ == "__main__":
    unittest.main()