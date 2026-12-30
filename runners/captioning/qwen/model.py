import random

import torch
import torch.nn.functional as F
from runners.captioning.grounding.data import background_mask, evidence
from runners.captioning.grounding.sdar import (
    PROMPT,
    LoRALinear,
    TemporalAdapter,
    segmentation_loss,
)
from torch import nn
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
from utils.paths import CAPTIONS, CHECKPOINTS

W = CAPTIONS
MODEL = CHECKPOINTS / "Qwen3.5-4B"
CLASSES = {"road": 1, "building": 2}


class Captioner(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        self.base = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        for layer in self.base.model.language_model.layers:
            attn = getattr(layer, "self_attn", None)
            module = attn if attn is not None else layer.linear_attn
            for name in ("q_proj", "v_proj") if attn is not None else ("in_proj_qkv",):
                setattr(module, name, LoRALinear(getattr(module, name)))
        self.adapter = None
        self.seg = None
        if arm != "baseline":
            self.adapter = TemporalAdapter(
                self.base.config.vision_config.hidden_size, with_segmentation=arm == "grounded"
            )
            self.base.model.visual.merger.register_forward_pre_hook(self.adapt)
        self.cuda()
        content = [
            {"type": "text", "text": "Before:"},
            {"type": "image"},
            {"type": "text", "text": "After:"},
            {"type": "image"},
            {"type": "text", "text": PROMPT},
        ]
        self.prompt = self.proc.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        self.side = 16
        self.merge = self.base.config.vision_config.spatial_merge_size
        self.eos = self.proc.tokenizer.convert_tokens_to_ids("<|im_end|>")

    def adapt(self, module, args):
        x = args[0]
        side, merge = self.side, self.merge
        g = side // merge

        f = x.reshape(-1, 2, g, g, merge, merge, x.shape[-1]).permute(0, 1, 2, 4, 3, 5, 6)
        f, self.seg = self.adapter(f.reshape(-1, 2, side, side, x.shape[-1]))
        packed = f.reshape(-1, 2, g, merge, g, merge, x.shape[-1]).permute(0, 1, 2, 4, 3, 5, 6)
        return (packed.reshape_as(x).to(x.dtype),)

    def prepare(self, pairs):
        images = [frame.permute(1, 2, 0).contiguous().numpy() for pair in pairs for frame in pair]
        inputs = self.proc(text=[self.prompt] * len(pairs), images=images, return_tensors="pt").to(
            "cuda"
        )
        grid = inputs["image_grid_thw"]
        assert (
            grid.shape == (2 * len(pairs), 3)
            and (grid == grid.new_tensor([1, self.side, self.side])).all()
        )
        expected = 2 * (self.side // self.merge) ** 2
        assert ((inputs.input_ids == self.base.config.image_token_id).sum(1) == expected).all()
        return inputs

    def losses(self, pairs, texts, spans):
        inputs = self.prepare(pairs)
        tok = self.proc.tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True)
        width = max(map(len, tok.input_ids)) + 1
        labels = torch.full((len(texts), width), -100, device="cuda", dtype=torch.long)
        focus = torch.zeros_like(labels, dtype=torch.bool)
        for i, (ids, offsets) in enumerate(zip(tok.input_ids, tok.offset_mapping)):
            labels[i, : len(ids) + 1] = labels.new_tensor(ids + [self.eos])
            for j, (lo, hi) in enumerate(offsets):
                focus[i, j] = any(lo < b and hi > a for a, b in spans[i])
        inputs["input_ids"] = torch.cat(
            (inputs.input_ids, labels.masked_fill(labels == -100, self.eos)), 1
        )
        inputs["attention_mask"] = torch.cat((inputs.attention_mask, (labels != -100).long()), 1)
        for name in ("mm_token_type_ids", "token_type_ids"):
            if name in inputs:
                inputs[name] = torch.cat((inputs[name], torch.zeros_like(labels)), 1)
        logits = (
            self.base(**inputs, use_cache=False, logits_to_keep=width + 1).logits[:, :-1].float()
        )
        nll = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
        return nll, labels != -100, focus, self.seg

    def objective(self, examples, auxiliary=False, contrast=False, seed=0):
        pairs, masks, texts = zip(*examples)
        candidates = [
            evidence(t, m, CLASSES) if auxiliary else ([], None) for t, m in zip(texts, masks)
        ]
        spans = [c[0] for c in candidates]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nll, active, focus, seg = self.losses(pairs, texts, spans)
            cap = nll[active].mean()
            loc = segmentation_loss(seg, torch.stack(masks)) if auxiliary else cap.new_zeros(())
            fact = nll[focus].mean() if focus.any() else cap.new_zeros(())
            rank = cap.new_zeros(())
            used = 0
            if auxiliary and contrast:
                rng = random.Random(seed)
                for i, (_, fg) in enumerate(candidates):
                    if fg is None or not focus[i].any():
                        continue
                    bg = background_mask(fg, masks[i], rng)
                    if bg is None:
                        continue
                    altered = [pairs[i].masked_fill(h[None, None], 127) for h in (fg, bg)]
                    alt, _, sel, _ = self.losses(altered, [texts[i]] * 2, [spans[i]] * 2)
                    gap = alt[0, sel[0]].mean() - alt[1, sel[1]].mean()
                    rank = F.relu(0.2 - gap)
                    used = 1
                    break
        return cap + 0.3 * loc + 0.35 * fact + 0.2 * rank, dict(
            caption=cap.item(),
            loc=loc.item(),
            fact=fact.item(),
            rank=rank.item(),
            contrast_pairs=used,
        )

    @torch.no_grad()
    def generate_text(self, pairs):
        inputs = self.prepare(pairs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.base.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=self.eos,
                eos_token_id=self.eos,
                use_cache=True,
            )
        return [
            s.strip()
            for s in self.proc.batch_decode(
                output[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
        ]
