"""Out-of-fold visual priors for learning the value of caption corrections."""

import hashlib
import time

import torch
from runners.captioning.facts.features import base, save, torch_save
from runners.captioning.facts.verifier import ACTS, OBJS, Verifier, labels, load_x, loss
from utils.paths import stage

HERE = stage("crossfit")
K = 5


def bucket(name, salt, modulus):
    return (
        int.from_bytes(hashlib.sha256((salt + "|" + name).encode()).digest()[:8], "big") % modulus
    )


def predictions(model, x, idx, names):
    result = {}
    with torch.no_grad():
        for batch in idx.split(128):
            logits, _ = model(x[batch])
            scene = logits[:, 0].sigmoid().cpu().tolist()
            obj = logits[:, 1:3].sigmoid().cpu().tolist()
            act = logits[:, 3:].reshape(-1, 2, 3).softmax(-1).cpu().tolist()
            for i, j in enumerate(batch.tolist()):
                k = max(range(2), key=obj[i].__getitem__)
                a = max(range(3), key=act[i][k].__getitem__)
                result[names[j]] = dict(
                    p=scene[i],
                    objects=obj[i],
                    actions=act[i],
                    obj=OBJS[k],
                    act=ACTS[a],
                    obj_p=obj[i][k],
                    act_p=act[i][k][a],
                )
    return result


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    data = base.v.load_rows(base.ROOT / "data")
    names, x = load_x("train")
    assert names == [r["name"] for r in data["train"]]
    y, o, a, m = labels(data["train"])
    folds = torch.tensor([bucket(n, "fact-head", K) for n in names], device="cuda")
    for f in range(K):
        path = HERE / f"fold_{f}.pt"
        if path.exists():
            continue
        torch.manual_seed(1981 + f)
        model = Verifier(True).cuda().train()
        opt = torch.optim.AdamW(model.parameters(), lr=0.0007, weight_decay=0.02)
        train = (folds != f).nonzero().flatten()
        started = time.monotonic()
        for epoch in range(12):
            for idx in train[torch.randperm(len(train), device="cuda")].split(128):
                h, seg = model(x[idx])
                value = loss(h, seg, y[idx], o[idx], a[idx], m[idx], True)
                opt.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            save(
                HERE / "prior_progress.json",
                dict(
                    fold=f + 1,
                    epoch=epoch + 1,
                    epochs=12,
                    folds=K,
                    seconds_in_fold=time.monotonic() - started,
                ),
            )
        torch_save(path, {k: v.detach().cpu() for k, v in model.state_dict().items()})
        print("completed fold", f, len(train), flush=True)
    del x, y, o, a, m
    for split in ("train", "val", "test"):
        names, x = load_x(split)
        folds = torch.tensor([bucket(n, "fact-head", K) for n in names], device="cuda")
        result = {}
        for f in range(K):
            model = Verifier(True).cuda().eval()
            model.load_state_dict(torch.load(HERE / f"fold_{f}.pt", weights_only=True))
            result.update(predictions(model, x, (folds == f).nonzero().flatten(), names))
        assert len(result) == len(names)
        save(HERE / f"{split}_priors.json", result)
        del x
    print("visual priors ready", flush=True)


if __name__ == "__main__":
    main()
