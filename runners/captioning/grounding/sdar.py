"""Shared SDAR language and compact visual prefix for training and native block decoding."""

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor

BLOCK = 8
MASK = 151669
EOS = (151645, 151643)
PROMPT = "Compare these two satellite images of the same area. Describe the visible changes. If there is no substantive change, say so."


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.down = nn.Linear(
            base.in_features, rank, bias=False, device=base.weight.device, dtype=torch.float32
        )
        self.up = nn.Linear(
            rank, base.out_features, bias=False, device=base.weight.device, dtype=torch.float32
        )
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + 2 * self.up(self.down(x)).to(x.dtype)


class TemporalAdapter(nn.Module):
    def __init__(self, dim, with_segmentation=True):
        super().__init__()
        width = 96
        self.reduce = nn.Linear(dim, width)
        self.mix = nn.Sequential(nn.Linear(width * 3, width), nn.GELU(), nn.LayerNorm(width))
        self.segment = nn.Linear(width, 3) if with_segmentation else None
        self.residual = nn.Linear(width, dim, bias=False)
        nn.init.zeros_(self.residual.weight)

    def forward(self, features):
        b, _, h, w, _ = features.shape
        before, after = self.reduce(features).unbind(1)
        channels = before.shape[-1]
        padded = F.pad(before.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate")
        neighbors = F.unfold(padded, 3).reshape(b, channels, 9, h, w).permute(0, 3, 4, 2, 1)
        similarity = (
            F.normalize(neighbors.float(), dim=-1)
            * F.normalize(after.float(), dim=-1).unsqueeze(-2)
        ).sum(-1)
        weights = (similarity * 8).softmax(-1).to(neighbors.dtype)
        aligned = (neighbors * weights.unsqueeze(-1)).sum(-2)
        change = self.mix(torch.cat((aligned, after, after - aligned), -1))
        residual = self.residual(change)
        result = torch.stack((features[:, 0] - residual, features[:, 1] + residual), 1)
        logits = self.segment(change).permute(0, 3, 1, 2) if self.segment is not None else None
        return result, logits


class GroundedSDAR(nn.Module):
    def __init__(self, path, arm):
        super().__init__()
        self.base = (
            AutoModelForImageTextToText.from_pretrained(
                str(path), trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda:0"
            )
            .eval()
            .requires_grad_(False)
        )
        proc = AutoProcessor.from_pretrained(str(path), trust_remote_code=True)
        self.tok = proc.tokenizer
        for layer in self.base.model.language_model.layers:
            for name in ("q_proj", "v_proj"):
                setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name)))
        self.temporal = (
            TemporalAdapter(
                self.base.config.vision_config.hidden_size, with_segmentation=arm == "grounded"
            ).cuda()
            if arm in ("adapter_only", "grounded")
            else None
        )
        self.image_token = self.base.config.image_token_index
        content = [
            {"type": "text", "text": "Before:"},
            {"type": "image"},
            {"type": "text", "text": "After:"},
            {"type": "image"},
            {"type": "text", "text": PROMPT},
        ]
        prompt = proc.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True
        )
        ids = self.tok.encode(prompt, add_special_tokens=False)
        assert ids.count(self.image_token) == 2
        ids = [item for t in ids for item in ([t] * 64 if t == self.image_token else [t])]
        self.register_buffer("prefix", torch.tensor(ids, device="cuda"))
        self.register_buffer(
            "mean", torch.tensor(proc.image_processor.image_mean, device="cuda").view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(proc.image_processor.image_std, device="cuda").view(1, 3, 1, 1)
        )
        self.edge = self.base.config.vision_config.image_size
        self.rescale = proc.image_processor.rescale_factor
        self.eval()

    @property
    def device(self):
        return self.prefix.device

    @torch.no_grad()
    def vision(self, pairs):
        b = len(pairs)
        pix = pairs.flatten(0, 1).to(self.device, dtype=torch.float32)
        pix = F.interpolate(
            pix, (self.edge, self.edge), mode="bicubic", align_corners=False, antialias=True
        ).clamp_(0, 255)
        pix = ((pix * self.rescale - self.mean) / self.std).to(torch.bfloat16)
        tokens = self.base.model.vision_tower(pix, output_hidden_states=True).hidden_states[-1]
        side = math.isqrt(tokens.size(1))
        assert side * side == tokens.size(1)
        grid = tokens.transpose(1, 2).reshape(2 * b, -1, side, side)
        return F.adaptive_avg_pool2d(grid, (14, 14)).permute(0, 2, 3, 1).reshape(b, 2, 14, 14, -1)

    def visual_prefix(self, pairs):
        feat = self.vision(pairs)
        seg = None
        if self.temporal is not None:
            feat, seg = self.temporal(feat)
        pooled = F.adaptive_avg_pool2d(feat.flatten(0, 1).permute(0, 3, 1, 2), (8, 8))
        tokens = self.base.model.multi_modal_projector(pooled.flatten(2).transpose(1, 2))
        return tokens.reshape(len(pairs), 128, -1), seg

    def hidden(self, ids, visual, mask, pos, cache=None, store=False):
        language = self.base.model.language_model
        emb = language.get_input_embeddings()(ids)
        if visual is not None:
            select = ids == self.image_token
            assert torch.all(select.sum(1) == 128)
            emb = emb.masked_scatter(select.unsqueeze(-1), visual.to(emb.dtype).reshape(-1))
        return language(
            inputs_embeds=emb,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=cache,
            use_cache=cache is not None,
            store_kv=store,
        ).last_hidden_state

    def denoise(self, ids, visual, masked):
        pos = torch.arange(ids.shape[1], device=self.device).unsqueeze(0)
        blocks = pos[0] // BLOCK
        att = (blocks[:, None] >= blocks[None, :]).unsqueeze(0)
        hidden = self.hidden(ids, visual, att, pos.expand(len(ids), -1))
        return self.base.lm_head(hidden[masked]).float()

    def forward(
        self,
        input_ids,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        store_kv=False,
        **kwargs,
    ):
        hidden = self.hidden(
            input_ids, pixel_values, attention_mask, position_ids, past_key_values, store_kv
        )
        return SimpleNamespace(logits=self.base.lm_head(hidden))

    @torch.no_grad()
    def caption(self, pair, decoder, return_seg=False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            visual, seg = self.visual_prefix(pair.unsqueeze(0))
            out = decoder(
                self,
                {"input_ids": self.prefix[None], "pixel_values": visual},
                mask_id=MASK,
                gen_length=64,
                block_length=BLOCK,
                denoising_steps=BLOCK,
                temperature=1.0,
                top_k=1,
                top_p=1.0,
                remasking_strategy="low_confidence_dynamic",
                confidence_threshold=0.7,
                stopping_criteria_idx=list(EOS),
            )
        ids = out[0, len(self.prefix) :].tolist()
        end = next((i for i, t in enumerate(ids) if t in (*EOS, MASK)), len(ids))
        text = self.tok.decode(ids[:end], skip_special_tokens=True).strip()
        if not return_seg:
            return text
        predicted = (
            None
            if seg is None
            else F.interpolate(seg.float(), pair.shape[-2:], mode="bilinear", align_corners=False)
            .argmax(1)[0]
            .cpu()
            .numpy()
        )
        return text, predicted

    def trainable(self):
        return {n: p for n, p in self.named_parameters() if p.requires_grad}


def segmentation_loss(logits, masks):
    soft = F.one_hot(masks.to(logits.device), 3).permute(0, 3, 1, 2).float()
    soft = F.adaptive_avg_pool2d(soft, logits.shape[-2:])
    pred = logits.float().softmax(1)
    weight = logits.new_tensor([0.25, 2.0, 2.0]).float()[None, :, None, None]
    ce = -(soft * weight * logits.float().log_softmax(1)).sum() / (soft * weight).sum().clamp_min(
        1.0
    )
    overlap = (pred * soft).sum((2, 3))[:, 1:]
    area = (pred + soft).sum((2, 3))[:, 1:]
    valid = soft.sum((2, 3))[:, 1:] > 0
    dice = ((1 - (2 * overlap + 1) / (area + 1)) * valid).sum() / valid.sum().clamp_min(1)
    return ce + dice
