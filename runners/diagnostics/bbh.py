import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from models.baselines.pact import pol_pact
from models.decoding import llada_generate
from models.policies import entropy_bound, ftg
from models.tokens import set_num_mask
from utils.language import load_model, prompt_ids, score_gsm8k

root = Path(__file__).resolve().parents[2] / "outputs" / "bbh"
raw = (Path(__file__).resolve().parents[2] / "datasets" / "bbh.json").read_bytes()
assert (
    hashlib.sha256(raw).hexdigest()
    == "c9d5a6433c9b78256422a15c78463949c8bec8d85607aa28b52d7234ad4a8595"
)
data = json.loads(raw)["examples"]
assert len(data) == len({r["input"] for r in data}) == 250
grid = {"ftg": [3, 10], "eb": [3, 10, 5, 1, 0.3], "pact": [0.3, 0.2, 0.5, 0.1, 0.9]}
name = sys.argv[1]
m, tok = load_model(name)
set_num_mask(tok, getattr(m.config, "vocab_size", None))
dream = name == "dream7b"
args = (151666, [151643, 151645]) if dream else (126336, [126081, 126348])
for method, params in grid.items():
    for p in params:
        folder = root / "rows" / name / f"{method}_{p}"
        folder.mkdir(parents=True, exist_ok=True)
        policy = {
            "ftg": lambda: ftg(p, 0.8),
            "eb": lambda: entropy_bound(p),
            "pact": lambda: pol_pact(p, 8),
        }[method]()
        print("START", name, method, p, time.time(), flush=True)
        for i, r in enumerate(data):
            path = folder / f"{i:03}.json"
            if path.is_file():
                continue
            torch.manual_seed(i)
            ids = prompt_ids(tok, r["input"], instr=True)
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                output, nfe, _ = llada_generate(m, ids, 256, 32, policy, *args, shift=dream)
            torch.cuda.synchronize()
            sec = time.perf_counter() - start
            text = tok.decode(output[0, ids.shape[1] :], skip_special_tokens=True)
            row = dict(
                i=i,
                text=text,
                gold=r["target"],
                ok=bool(score_gsm8k(text, r["target"])),
                nfe=int(nfe),
                sec=sec,
            )
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(path)
            if i == 0 or (i + 1) % 25 == 0:
                print("SAVED", name, method, p, i + 1, flush=True)
print("DONE", name, flush=True)
