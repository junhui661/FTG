import json
import os
import re
from pathlib import Path

from utils.code_eval import run_program

ROOT = os.environ.get("FTG_DATA", str(Path(__file__).resolve().parents[1] / "datasets"))

MATH_INSTR = "Solve the following math problem step by step. Put the final answer inside \\boxed{} at the very end.\n\n"
CODE_INSTR_HE = (
    "Complete the following Python function. Return the full function (with imports) in a single "
    "```python code block.\n\n"
)
CODE_INSTR_MBPP = "Write a Python function for the task below. Return the code in a single ```python code block.\n\n"


def _load(name):
    return [json.loads(l) for l in open(f"{ROOT}/{name}.jsonl", encoding="utf-8")]


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k]
    return None


def _strip_math(s):
    s = s.strip()
    s = re.sub(r"\\text\{\s*([^{}]*)\}", r"\1", s)
    for a, b in [
        ("\\left", ""),
        ("\\right", ""),
        ("\\!", ""),
        ("\\,", ""),
        ("\\;", ""),
        ("\\ ", ""),
        ("dfrac", "frac"),
        ("tfrac", "frac"),
        ("^\\circ", ""),
        ("^{\\circ}", ""),
        ("\\%", ""),
        ("%", ""),
        ("\\$", ""),
        ("$", ""),
        ("\\displaystyle", ""),
        (" ", ""),
    ]:
        s = s.replace(a, b)
    s = re.sub(r"(degrees?|units?|cm|inches|inch|meters?)$", "", s)
    s = re.sub(r"^[a-zA-Z]\s*=", "", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    if s.endswith(".0"):
        s = s[:-2]
    s = s.rstrip(".")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    if s.startswith("0.") is False and re.fullmatch(r"\.\d+", s):
        s = "0" + s
    return s


def _num(s):
    try:
        m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
        if m:
            v = float(m.group(2)) / float(m.group(3))
            return -v if m.group(1) else v
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


def math_equal(pred, gold):
    if pred is None:
        return False
    p, g = _strip_math(pred), _strip_math(gold)
    if p == g:
        return True
    a, b = _num(p), _num(g)
    if a is not None and b is not None:
        return abs(a - b) < 1e-6 * max(1.0, abs(b))

    if "," in p and "," in g:
        ps, gs = p.strip("()[]{}").split(","), g.strip("()[]{}").split(",")
        if len(ps) == len(gs) and p[:1] == g[:1]:
            return all(math_equal(x, y) for x, y in zip(ps, gs))
    return False


def score_math(text, item):
    return math_equal(last_boxed(text), item["answer"])


_CODE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text, item=None):
    blocks = _CODE.findall(text)
    if blocks:
        return max(blocks, key=len) if item is None else _pick_block(blocks, item)
    i = text.find("```")
    if i >= 0:
        return text[i:].split("\n", 1)[-1]
    return text


def _pick_block(blocks, item):
    ep = item.get("entry_point")
    for b in blocks:
        if ep and f"def {ep}" in b:
            return b
    return max(blocks, key=len)


def score_humaneval(text, item):
    code = extract_code(text, item)
    if f"def {item['entry_point']}" not in code:
        code = item["prompt"] + code
    prog = code + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
    return run_program(prog)


def score_mbpp(text, item):
    code = extract_code(text)
    prog = (
        "\n".join(item.get("test_imports") or [])
        + "\n"
        + code
        + "\n\n"
        + "\n".join(item["test_list"])
        + "\n"
    )
    return run_program(prog)


def load_task(name):
    if name == "svamp":
        from utils.language import GSM_INSTR, score_gsm8k

        items = [dict(q=GSM_INSTR + r["q"], gold=r["gold"], id=r["id"]) for r in _load(name)]
        return items, lambda text, item: score_gsm8k(text, item["gold"])
    if name == "math500":
        items = [
            dict(q=MATH_INSTR + r["problem"], answer=r["answer"], level=r["level"])
            for r in _load("math500")
        ]
        return items, score_math
    if name == "humaneval":
        items = [
            dict(
                q=CODE_INSTR_HE + "```python\n" + r["prompt"] + "```",
                prompt=r["prompt"],
                test=r["test"],
                entry_point=r["entry_point"],
                task_id=r["task_id"],
            )
            for r in _load("humaneval")
        ]
        return items, score_humaneval
    if name == "mbpp":
        items = []
        for r in _load("mbpp"):
            q = (
                CODE_INSTR_MBPP
                + r["prompt"]
                + "\nYour code should pass this test:\n"
                + r["test_list"][0]
            )
            items.append(
                dict(
                    q=q,
                    test_list=r["test_list"],
                    test_imports=r.get("test_imports", []),
                    task_id=r["task_id"],
                )
            )
        return items, score_mbpp
    raise ValueError(name)
