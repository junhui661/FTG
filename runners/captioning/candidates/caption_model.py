"""Multi-reference visual caption generator and masked content-word refiner."""

import hashlib
import math
import time
from collections import Counter

import torch
from runners.captioning.candidates.visual_cache import ROOT, load_features, rows_for
from runners.captioning.facts.features import base, read, save, torch_save
from torch import nn
from torch.nn import functional as F

PAD, BOS, EOS, MASK, UNK = range(5)
MAX = 34
D = 192
BATCH = 96
EPOCHS = 22
GROUPS = [
    "building buildings house houses villa villas apartment apartments structure structures warehouse warehouses factory factories road roads street streets path paths highway highways",
    "built constructed added removed demolished widened expanded extended replaced appeared disappear disappeared appear appears emerge emerges changed converted transformed developed",
    "left right top bottom upper lower middle center centre corner northern southern eastern western northwest northeast southwest southeast",
    "beside along near around between across behind alongside inside outside",
    "trees forest woods grass grassland meadow bushes wasteland bareland desert farmland ground field fields vegetation",
]


def get_vocab(rows):
    counts = Counter(
        w for r in rows for caption in r["captions"] for w in base.normalize(caption).split()
    )
    return ["<pad>", "<bos>", "<eos>", "<mask>", "<unk>"] + sorted(
        w for w, c in counts.items() if c >= 2
    )


def groups(vocab):
    lookup = {w: i for i, w in enumerate(vocab)}
    return [[lookup[w] for w in g.split() if w in lookup] for g in GROUPS]


def tokenize(rows, vocab):
    ids = {w: i for i, w in enumerate(vocab)}

    def sentence(c):
        seq = [BOS] + [ids.get(w, UNK) for w in base.normalize(c).split()][: MAX - 2] + [EOS]
        return seq + [PAD] * (MAX - len(seq))

    return torch.tensor([[sentence(c) for c in r["captions"]] for r in rows], device="cuda")


class Captioner(nn.Module):
    def __init__(self, dim, vocab_size):
        super().__init__()
        self.width = (dim - 3) // 2
        self.vn = nn.LayerNorm(self.width)
        self.vis = nn.Linear(3 * self.width + 3, D)
        self.vpos = nn.Parameter(torch.randn(1, 64, D) * 0.02)
        enc = nn.TransformerEncoderLayer(
            D, 6, D * 3, 0.15, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc, 1, nn.LayerNorm(D), enable_nested_tensor=False)
        self.map = nn.Linear(D, 3)
        self.word = nn.Embedding(vocab_size, D, padding_idx=PAD)
        self.tpos = nn.Parameter(torch.randn(1, MAX, D) * 0.02)
        self.mode = nn.Embedding(2, D)
        dec = nn.TransformerDecoderLayer(
            D, 6, D * 3, 0.16, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec, 2, nn.LayerNorm(D))
        self.head = nn.Linear(D, vocab_size)
        self.register_buffer(
            "causal", torch.ones(MAX, MAX, dtype=torch.bool).triu(1), persistent=False
        )

    def encode(self, x):
        a, b, s = x.float().split((self.width, self.width, 3), -1)
        a, b = self.vn(a), self.vn(b)
        return self.encoder(self.vis(torch.cat((a, b, b - a, s), -1)) + self.vpos)

    def decode(self, mem, ids, masked=False):
        t = ids.shape[1]
        h = self.word(ids) + self.tpos[:, :t] + self.mode.weight[int(masked)]
        h = self.decoder(
            h,
            mem,
            tgt_mask=None if masked else self.causal[:t, :t],
            tgt_key_padding_mask=ids.eq(PAD),
        )
        return self.head(h)


def prepare_masks(rows):
    out = []
    for r in rows:
        raw = torch.from_numpy(base.array(r["paths"][2], "RGB")[:, :, 0].copy())
        label = torch.where(raw == 255, 2, (raw == 128).long())
        out.append(
            F.adaptive_avg_pool2d(F.one_hot(label, 3).permute(2, 0, 1).float(), (8, 8)).flatten(1).T
        )
    return torch.stack(out).cuda()


def loss(model, x, seq, mask, content):
    mem = model.encode(x)
    pred = model.decode(mem, seq[:, :-1])
    ar = F.cross_entropy(
        pred.flatten(0, 1), seq[:, 1:].flatten(), ignore_index=PAD, label_smoothing=0.06
    )
    ok = seq >= UNK
    cand = content[seq]
    rate = torch.rand(len(seq), 1, device=x.device) * 0.35 + 0.15
    chosen = (torch.rand(seq.shape, device=x.device) < rate + 0.25 * cand) & ok
    chosen[:, 1] |= ok[:, 1] & ~chosen.any(1)
    restored = model.decode(mem, seq.masked_fill(chosen, MASK), True)
    denoise = F.cross_entropy(restored[chosen], seq[chosen], label_smoothing=0.04)
    target = mask * mask.new_tensor([0.25, 2.0, 2.0])
    spatial = -(target * model.map(mem).log_softmax(-1)).sum() / target.sum().clamp_min(1)
    return ar + 0.55 * denoise + 0.18 * spatial


@torch.inference_mode()
def validation(model, x, seq, index):
    model.eval()
    total = n = 0
    for batch in index.split(BATCH):
        mem = model.encode(x[batch])
        for ref in range(5):
            ids = seq[batch, ref]
            p = model.decode(mem, ids[:, :-1])
            total += F.cross_entropy(
                p.flatten(0, 1), ids[:, 1:].flatten(), ignore_index=PAD, reduction="sum"
            ).item()
            n += int(ids[:, 1:].ne(PAD).sum())
    return total / n


def train():
    torch.manual_seed(31415)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    rows = rows_for("train")
    names, x = load_features("train")
    assert names == [r["name"] for r in rows]
    internal = [
        int(hashlib.sha256(("caption-hold|" + n).encode()).hexdigest(), 16) % 16 == 0 for n in names
    ]
    ins = torch.tensor(internal, device="cuda")
    tr = (~ins).nonzero().flatten()
    valid = ins.nonzero().flatten()
    vocab = get_vocab([r for r, h in zip(rows, internal) if not h])
    seq = tokenize(rows, vocab)
    masks = prepare_masks(rows)
    content = torch.zeros(len(vocab), dtype=torch.bool, device="cuda")
    for g in groups(vocab):
        content[g] = True
    model = Captioner(x.shape[-1], len(vocab)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.02)
    flat = (tr[:, None] * 5 + torch.arange(5, device="cuda")).flatten()
    save(
        ROOT / "model_settings.json",
        dict(
            dim=x.shape[-1],
            vocab=vocab,
            batch=BATCH,
            train_changed=len(tr),
            inner_changed=len(valid),
            refs_per_train_image=5,
            seed=31415,
            max_epochs=EPOCHS,
        ),
    )
    best = float("inf")
    stale = 0
    start = time.monotonic()
    for epoch in range(EPOCHS):
        model.train()
        for i, ids in enumerate(flat[torch.randperm(len(flat), device="cuda")].split(BATCH)):
            frac = epoch + i / math.ceil(len(flat) / BATCH)
            lr = (
                0.0004
                * min(1.0, (frac + 0.025) / 0.8)
                * (0.25 + 0.75 * (1 + math.cos(math.pi * frac / EPOCHS)) / 2)
            )
            opt.param_groups[0]["lr"] = lr
            img = ids // 5
            obj = loss(model, x[img], seq[img, ids % 5], masks[img], content)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if (i + 1) % 50 == 0:
                save(
                    ROOT / "train_progress.json",
                    dict(
                        epoch=epoch + 1,
                        step=i + 1,
                        steps=math.ceil(len(flat) / BATCH),
                        max_epochs=EPOCHS,
                        elapsed=time.monotonic() - start,
                    ),
                )
        nll = validation(model, x, seq, valid)
        if not math.isfinite(nll):
            raise ValueError("nonfinite held-out NLL")
        if nll < best - 0.002:
            best = nll
            stale = 0
            torch_save(
                ROOT / "caption_best.pt",
                dict(
                    state={k: t.detach().cpu() for k, t in model.state_dict().items()},
                    epoch=epoch + 1,
                    nll=nll,
                ),
            )
        else:
            stale += 1
        print(
            epoch + 1,
            "validation NLL",
            round(nll, 4),
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        save(
            ROOT / "train_progress.json",
            dict(
                epoch=epoch + 1,
                max_epochs=EPOCHS,
                nll=nll,
                best=best,
                stale=stale,
                elapsed=time.monotonic() - start,
            ),
        )
        if epoch >= 8 and stale >= 5:
            break
    save(
        ROOT / "trained.json",
        dict(best_nll=best, epochs=epoch + 1, seconds=time.monotonic() - start),
    )


def restore():
    cfg = read(ROOT / "model_settings.json")
    vocab = cfg["vocab"]
    m = Captioner(cfg["dim"], len(vocab)).cuda()
    m.load_state_dict(torch.load(ROOT / "caption_best.pt", weights_only=True)["state"])
    return m.eval(), vocab


if __name__ == "__main__":
    train()
