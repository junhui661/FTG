import unittest

from preprocess.language import convert
from preprocess.tabmwp import family, numeric
from utils.language import score_gsm8k
from utils.tasks import last_boxed, math_equal


class DatasetTests(unittest.TestCase):
    def test_gsm8k(self):
        item = convert("gsm8k", {"question": "How many?", "answer": "Sum\n#### 1,230"})
        self.assertEqual(item["gold"], "1230")
        self.assertTrue(score_gsm8k(r"\boxed{1,230}", item["gold"]))

    def test_math(self):
        self.assertTrue(math_equal(last_boxed(r"\boxed{\frac{1}{2}}"), "0.5"))

    def test_tables(self):
        self.assertEqual(numeric("1/2"), numeric("0.5"))
        row = dict(
            ques_type="free_text",
            ans_type="integer_number",
            answer="6",
            solution="1 + 2 + 3 = 6",
            question="Total?",
        )
        self.assertEqual(family(row), "repeated_sum")


if __name__ == "__main__":
    unittest.main()
