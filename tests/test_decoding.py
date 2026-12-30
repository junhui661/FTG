import unittest
from types import SimpleNamespace

import torch
from models import policies, tokens
from models.decoding import llada_generate
from models.ftg import token_commits
from models.table_gate import Gate
from runners.language import make_policy


class Model:
    def __init__(self, prediction):
        self.prediction = prediction
        self.calls = 0

    def __call__(self, x, **kwargs):
        self.calls += 1
        logits = torch.zeros(1, x.shape[1], 10)
        logits[:, :, self.prediction] = 12
        return SimpleNamespace(logits=logits)


class DecodingTests(unittest.TestCase):
    def setUp(self):
        tokens.NUM_MASK = torch.arange(10) < 3
        torch.set_num_threads(1)

    def test_boundary(self):
        p = torch.tensor([True, True, True, False])
        c = torch.tensor([0.799, 0.8, 0.7, 0.9])
        d = torch.tensor([True, True, False, True])
        self.assertEqual(token_commits(p, c, d, ~p, 0.8).tolist(), [False, True, True, False])

    def test_neighbor_outside_proposals(self):
        gate = policies.fragile_gate(lambda *args: torch.tensor([True, True, False]), 0.8)
        c = torch.tensor([0.6, 0.7, 0.4])
        m = torch.ones(3, dtype=torch.bool)
        x = torch.tensor([3, 4, 4])
        self.assertEqual(gate(c, c, m, x, x).tolist(), [True, False, False])
        m[2] = False
        self.assertEqual(gate(c, c, m, torch.tensor([3, 4, 6]), x).tolist(), [True, False, False])

    def test_fallback_outside_proposals(self):
        gate = policies.fragile_gate(lambda *args: torch.tensor([True, False]), 0.8)
        c = torch.tensor([0.6, 0.7])
        m = torch.ones(2, dtype=torch.bool)
        self.assertEqual(gate(c, c, m, torch.tensor([1, 3])).tolist(), [False, True])

    def test_entropy_bound(self):
        e = torch.tensor([2.0, 0.25, 0.25, 0.3])
        x = policies.entropy_bound(0.5)(
            torch.tensor([0.9, 0.8, 0.7, 0.6]), e, torch.ones_like(e, dtype=torch.bool)
        )
        self.assertEqual(x.tolist(), [True, True, True, False])

    def test_both_checkpoints(self):
        for shift in [False, True]:
            model = Model(5)
            y, nfe, _ = llada_generate(
                model, torch.tensor([[1, 2]]), 8, 4, policies.ftg(1, 0.8), 9, [8], shift=shift
            )
            self.assertEqual(nfe, model.calls)
            self.assertEqual(y.tolist(), [[1, 2] + [5] * 8])
            self.assertEqual(nfe, 2)

    def test_mask_guard(self):
        with self.assertRaises(RuntimeError):
            llada_generate(Model(9), torch.tensor([[5]]), 4, 4, policies.ftg(1, 0.8), 9, [8])

    def test_methods(self):
        for model in ("llada8b", "dream7b"):
            for method in ("eb", "ftg", "digit", "repetition", "random", "low", "pact", "tacg"):
                with self.subTest(method=method, model=model):
                    policy = make_policy(
                        dict(method=method, task="gsm8k", model=model, gamma=1, tau=0.8), None
                    )
                    y, _, _ = llada_generate(
                        Model(5),
                        torch.tensor([[4]]),
                        4,
                        4,
                        policy,
                        9,
                        [8],
                        shift=model == "dream7b",
                    )
                    self.assertNotIn(9, y)

    def test_table_preview(self):
        for alt, deferred in [(1, False), (2, True), (5, False)]:
            gate = Gate("opportunity", {1, 2})
            model = Model(alt)
            for step in range(2):
                a = gate(
                    model,
                    torch.tensor([[9, 9]]),
                    torch.tensor([[1, 4]]),
                    torch.tensor([[0.72, 0.98]]),
                    torch.tensor([[True, True]]),
                    0,
                    step,
                    0,
                    None,
                    None,
                    None,
                )
                self.assertEqual(bool(a[0, 0]), not deferred or step > 0)
            self.assertEqual(model.calls, 1)


if __name__ == "__main__":
    unittest.main()
