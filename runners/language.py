import json
import os
from pathlib import Path
from time import perf_counter

import torch
from models import policies, tokens
from models.decoding import llada_generate
from utils import language, tasks
from utils.paths import ROOT


def make_policy(c, model):
    gamma, tau, method = c["gamma"], c["tau"], c["method"]
    if method == "fixed":
        return policies.fixed_count(4)
    if method == "threshold":
        return policies.confidence_threshold(0.9)
    if method == "ftg":
        return policies.ftg(gamma, tau)
    if method == "eb":
        return policies.entropy_bound(gamma)
    if method == "adas":
        policies.install(model)
        return policies.attention_bound(gamma)
    if method == "pact":
        from models.baselines.pact import pol_pact

        return pol_pact(c.get("pact_tau", 0.3), 8)
    if method == "uncode":
        from models.baselines.uncode import pol_ebunc

        ref = "dream" if c["model"] == "dream7b" else "llada"
        path = Path(c["data_root"]) / "uncode" / f"reference_corpus_{ref}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        os.environ["UNC_REF"] = str(path)
        return pol_ebunc(gamma, 0.25)
    if method == "eb_tacg":
        from models.baselines.tacg import TACGLLaDA

        return TACGLLaDA(base=policies.entropy_bound(gamma), escape=0.95)
    if method == "tacg_default":
        from models.baselines.tacg import TACGDream, TACGLLaDA

        return (
            TACGDream(conf_threshold=0.9, escape=0.97)
            if c["model"] == "dream7b"
            else TACGLLaDA(conf_threshold=0.9)
        )
    if method == "tacg":
        from models.baselines.tacg import TACGDream, TACGLLaDA

        model_key = "llada8b" if c["model"] == "llada15" else c["model"]
        task_key = "gsm8k" if c["task"] == "svamp" else c["task"]
        args = json.loads((ROOT / "configs/tacg.json").read_text())[model_key][task_key]
        return TACGDream(args[0], *args[3:]) if c["model"] == "dream7b" else TACGLLaDA(*args)
    controls = {"digit": "num", "repetition": "dupo", "low": "low", "random": "rand"}
    return policies.control_gate(policies.entropy_bound(gamma), tau, controls[method])


def run(c, out):
    task = c["task"]
    if task == "gsm8k":
        data = language.gsm8k("train" if c["split"] == "heldout" else c["split"])
        score = lambda text, row: language.score_gsm8k(text, row["gold"])
    else:
        data, score = tasks.load_task(task)
    if c["split"] == "heldout":
        if len(data) != 7473:
            raise ValueError("Held-out evaluation requires the full GSM8K training split")
        indices = language.heldout_indices(len(data))
    elif c["split"] == "train":
        indices = language.dev_indices(len(data))
    else:
        indices = list(range(len(data)))
    if c["split"] in ("test", "combined") and not c["limit"]:
        expected = {"svamp": 1000, "gsm8k": 1319, "math500": 500, "mbpp": 257, "humaneval": 164}[
            task
        ]
        if len(indices) != expected:
            raise ValueError(f"Expected {expected} examples, got {len(indices)}")
    indices = indices[: c["limit"]]
    if not indices:
        raise ValueError("Empty dataset")
    if task in ("mbpp", "humaneval"):
        from utils.code_eval import check_environment

        check_environment()
    model, tok = language.load_model(c["model"], c["checkpoint"])
    tokens.set_num_mask(tok, getattr(model.config, "vocab_size", None))
    policy = make_policy(c, model)
    shift = c["model"] == "dream7b"
    mask, stop = (151666, [151643, 151645]) if shift else (126336, [126081, 126348])
    correct = nfe = 0
    with (out / "predictions.jsonl").open("x", encoding="utf8") as stream:
        for n, i in enumerate(indices, 1):
            language.ram_guard()
            row = data[i]
            prompt = language.prompt_ids(tok, row["q"], instr=task == "gsm8k")
            torch.manual_seed(i)
            torch.cuda.synchronize()
            t = perf_counter()
            with torch.inference_mode():
                y, calls, trace = llada_generate(
                    model, prompt, c["length"], c["block"], policy, mask, stop, c["trace"], shift
                )
            torch.cuda.synchronize()
            seconds = perf_counter() - t
            new = y[0, prompt.shape[1] :]
            text = tok.decode(new, skip_special_tokens=True)
            ok = bool(score(text, row))
            correct += ok
            nfe += calls
            record = dict(i=i, ok=ok, nfe=calls, ntok=new.numel(), sec=seconds, text=text)
            if c["trace"]:
                record.update(steps=trace, ids=new.tolist(), prompt_len=prompt.shape[1])
            print(json.dumps(record, ensure_ascii=False), file=stream, flush=True)
            if n % 25 == 0:
                print(f"{n}/{len(indices)}  score {correct/n:.2%}  NFE {nfe/n:.2f}", flush=True)
    report = dict(n=n, correct=correct, score_pct=100 * correct / n, mean_nfe=nfe / n)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
