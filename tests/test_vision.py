import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import torch


@unittest.skipUnless(
    find_spec("torchvision") and find_spec("transformers"), "Requires vision dependencies"
)
class VisionTests(unittest.TestCase):
    def test_temporal_adapter(self):
        from runners.captioning.grounding.sdar import TemporalAdapter

        torch.set_num_threads(1)
        for supervision in (True, False):
            model = TemporalAdapter(8, with_segmentation=supervision)
            x = torch.randn(2, 2, 4, 4, 8)
            pair, seg = model(x)
            torch.testing.assert_close(pair, x)
            self.assertEqual(seg is not None, supervision)
            if supervision:
                self.assertEqual(tuple(seg.shape), (2, 3, 4, 4))
            pair[:, 1].sum().backward()
            self.assertTrue(torch.isfinite(model.residual.weight.grad).all())

    def test_sdar_forward_count(self):
        from models.table_policy import TablePolicy
        from third_party.sdar.generate import block_diffusion_generate

        class Model(torch.nn.Module):
            device = torch.device("cpu")
            calls = 0

            def forward(self, input_ids, **kwargs):
                self.calls += 1
                scores = torch.zeros(1, input_ids.shape[1], 8)
                scores[:, :, 3] = 10
                return SimpleNamespace(logits=scores)

        model = Model()
        policy = TablePolicy("native", {1, 2}, True)
        ids = block_diffusion_generate(
            model,
            {"input_ids": torch.ones(1, 8, dtype=torch.long)},
            mask_id=151669,
            gen_length=8,
            block_length=8,
            denoising_steps=8,
            remasking_strategy="low_confidence_dynamic",
            confidence_threshold=0.7,
            top_k=1,
            table_gate=policy,
        )
        self.assertEqual(ids[0, 8:].tolist(), [3] * 8)
        self.assertEqual(model.calls, 3)
        self.assertEqual(policy.stats["steps"], 1)
