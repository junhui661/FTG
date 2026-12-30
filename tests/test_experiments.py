import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from main import parse_args
from models.table_gate import MASK
from models.table_policy import TablePolicy
from preprocess.chartqa import matches, sample_val
from preprocess.language import convert
from runners.experiments import SUITES, arguments
from utils.language import dev_indices, heldout_indices


class ExperimentTests(unittest.TestCase):
    def test_suites(self):
        for suite, jobs in SUITES.items():
            paths = set()
            for job in jobs:
                argv = ["main.py", *arguments(suite, job)]
                with self.subTest(job=job), patch("sys.argv", argv):
                    _, config, path = parse_args()
                    self.assertNotIn(path, paths)
                    paths.add(path)
                    if job[1] == "svamp":
                        self.assertEqual(config["split"], "combined")
                    if job[1] == "gsm8k" and suite in ("supplement", "llada15"):
                        self.assertEqual(config["split"], "heldout")

    def test_splits(self):
        heldout = heldout_indices(7473)
        self.assertEqual(len(heldout), 1319)
        self.assertFalse(set(heldout).intersection(dev_indices(7473)))
        row = convert(
            "svamp", dict(ID="s", Body="Two birds. ", Question=" How many?", Answer=2, Type="A")
        )
        self.assertEqual(row["q"], "Two birds. How many?")
        self.assertEqual(row["gold"], "2")

    def test_chart(self):
        self.assertTrue(matches("1,045", ["1000"], True))
        self.assertFalse(matches("1,045", ["1000"], False))
        rows = [dict(query=f"What is the value of {i}?", label=["1"]) for i in range(220)]
        ids = sample_val(rows)
        self.assertEqual(len(set(ids)), 200)
        self.assertEqual(ids, sample_val(rows))

    def test_verified_prefix(self):
        torch.set_num_threads(1)
        cache = SimpleNamespace(get_seq_length=lambda: 0)
        x = torch.ones((1, 8), dtype=torch.long)
        cur = torch.full_like(x, MASK)
        conf = torch.full((1, 8), 0.72)
        base = cur.eq(MASK)
        pos = torch.arange(8)[None]
        mask = torch.ones(1, 8, 8, dtype=torch.bool)
        logits = torch.zeros(1, 8, 6)
        logits[:, :, 1] = 6

        def model(y, **kwargs):
            z = torch.zeros((1, y.shape[1], 6))
            if y.shape[1] == 16:
                z[:, :, 1] = 5
            else:
                z[:, :, 2] = 5
            return SimpleNamespace(logits=z)

        for method in ("native", "tacg", "s2d2"):
            for preview in (True, False):
                policy = TablePolicy(method, {1, 2}, preview)
                selected = policy(model, cur, x, conf, base, 0, 0, 0, mask, pos, cache, logits)
                self.assertTrue(selected.any())
                if method == "s2d2":
                    self.assertEqual(selected.tolist(), [[True] * 7 + [not preview]])
                    self.assertEqual(policy.stats["extra_calls"], 1 + int(preview))


if __name__ == "__main__":
    unittest.main()
