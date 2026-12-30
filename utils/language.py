import json
import os
import random
import re
from pathlib import Path

import psutil
import torch

RAM_FLOOR_GB = 3.0
PROC_RSS_CAP_GB = 10.0


def ram_guard():
    vm = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss / 2**30
    if vm.available / 2**30 < RAM_FLOOR_GB or rss > PROC_RSS_CAP_GB:
        raise MemoryError(f"RAM guard: available={vm.available/2**30:.1f}GB rss={rss:.1f}GB")
    return vm.available / 2**30, rss


def _rope_default_shim():
    """transformers 5 dropped ROPE_INIT_FUNCTIONS['default'] that Dream's remote code still uses."""
    from transformers import modeling_rope_utils as r

    if "default" in r.ROPE_INIT_FUNCTIONS:
        return

    def _default(config, device=None, seq_len=None, **kw):
        base = getattr(config, "rope_theta", None) or (
            getattr(config, "rope_parameters", None) or {}
        ).get("rope_theta", 10000.0)
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        inv = 1.0 / (
            base
            ** (
                torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float)
                / dim
            )
        )
        return inv, 1.0

    r.ROPE_INIT_FUNCTIONS["default"] = _default


ROOT = os.environ.get("FTG_ROOT", str(Path(__file__).resolve().parents[1] / "outputs"))
HF = os.environ.get("FTG_MODELS", str(Path(__file__).resolve().parents[1] / "checkpoints"))
MODEL_DIR = {
    "llada15": f"{HF}/LLaDA-1.5",
    "llada8b": f"{HF}/LLaDA-8B-Instruct",
    "dream7b": f"{HF}/Dream-v0-Instruct-7B",
}


def load_model(name, checkpoint=None):
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    path = str(checkpoint or MODEL_DIR[name])
    if name.startswith("dream"):
        _rope_default_shim()
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        gcls = get_class_from_dynamic_module("generation_utils.DreamGenerationConfig", path)
        gcls.validate = lambda self, *a, **k: None
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    cls = AutoModel
    if name.startswith("llada"):
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        lcls = get_class_from_dynamic_module("modeling_llada.LLaDAModelLM", path)
        lcls.all_tied_weights_keys = {}
        lcls.tie_weights = lambda self, *a, **k: None
        kw = {}
        if torch.cuda.get_device_properties(0).total_memory < 30e9:
            print("Loading LLaDA in INT8 on GPUs with less than 30 GB of memory.")
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        m = AutoModel.from_pretrained(
            path, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda", **kw
        )
        m.config.use_cache = False
    else:
        m = cls.from_pretrained(
            path, trust_remote_code=True, dtype=torch.bfloat16, device_map="cuda"
        )
    if name.startswith("dream"):
        cfg = m.config
        dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        inv = 1.0 / (
            cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=m.device) / dim)
        )
        for mod in m.modules():
            if hasattr(mod, "inv_freq"):
                mod.inv_freq = inv.clone()
                mod.original_inv_freq = mod.inv_freq
                if hasattr(mod, "attention_scaling"):
                    mod.attention_scaling = 1.0
    m.eval()
    ram_guard()
    return m, tok


GSM_INSTR = "Solve the following math problem. Put the final numerical answer inside \\boxed{} at the very end.\n\n"
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_BOX = re.compile(r"\\boxed\{([^{}]+)\}")


def score_gsm8k(text, gold):
    b = _BOX.findall(text)
    pred = b[-1].strip() if b else None
    if pred is None and "final answer is" in text.lower():
        n = _NUM.findall(text[text.lower().rfind("final answer is") :].replace(",", ""))
        pred = n[0] if n else None
    if pred is None:
        n = _NUM.findall(text.replace(",", ""))
        pred = n[-1] if n else None
    if pred is None:
        return False
    pred = pred.replace(",", "").replace("$", "").strip()
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return pred == gold


def gsm8k(split="test"):
    cache = os.path.join(
        os.environ.get("FTG_DATA", str(Path(__file__).resolve().parents[1] / "datasets")),
        f"gsm8k_{split}.jsonl",
    )
    return [json.loads(l) for l in open(cache, encoding="utf-8")]


def dev_indices(n_total, n=500, seed=0):
    idx = list(range(n_total))
    random.Random(seed).shuffle(idx)
    return sorted(idx[:n])


def heldout_indices(n_total, start=1000, n=1319, seed=0):

    idx = list(range(n_total))
    random.Random(seed).shuffle(idx)
    return sorted(idx[start : start + n])


TACG_SYS = (
    "Your task is to answer the question below. Give step by step reasoning before you answer, and when you're "
    "ready to answer, please use the format 'The final answer is'."
)


def prompt_ids(tok, q, device="cuda", instr=True, style="default"):
    if style == "tacg":
        msgs = [{"role": "system", "content": TACG_SYS}, {"role": "user", "content": q}]
    else:
        msgs = [{"role": "user", "content": (GSM_INSTR + q) if instr else q}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(text, return_tensors="pt").input_ids.to(device)
