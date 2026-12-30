"""Evaluate the same question with and without FTG preview."""

import io
import json
import re
from collections import Counter
from pathlib import Path

import requests
import torch
from models import table_gate as exp
from models.table_policy import TablePolicy
from PIL import Image
from preprocess import chartqa
from preprocess.tabmwp import REV, ROOT, family, load_split, numeric, save, selection
from third_party.sdar.generate import block_diffusion_generate
from transformers import AutoModelForImageTextToText, AutoProcessor

PROMPT = (
    "Answer in two lines. On line 1 write only the arithmetic expression(s) "
    "with numbers and operations. On line 2 write 'Final answer: <number>'."
)
LIMIT = 384


def fetch_image(i):
    path = ROOT / "tables" / f"{i}.png"
    for host in (
        f"https://raw.githubusercontent.com/lupantech/PromptPG/{REV}",
        f"https://cdn.jsdelivr.net/gh/lupantech/PromptPG@{REV}",
    ):
        if path.exists():
            return
        try:
            response = requests.get(f"{host}/data/tabmwp/tables/{i}.png", timeout=(6, 12))
            response.raise_for_status()
            with Image.open(io.BytesIO(response.content)) as image:
                assert image.format == "PNG"
                image.verify()
            temp = path.with_suffix(".fetch")
            temp.write_bytes(response.content)
            temp.replace(path)
            return
        except (requests.RequestException, OSError, AssertionError):
            continue


def parse(text, row):
    parts = [s.strip() for s in text.strip().splitlines() if s.strip()]
    if not parts:
        return None
    tail = parts[-1].replace("**", "").replace(r"\(", "").replace(r"\)", "").strip()

    tail = re.split(r"\b(?:final\s+answer|answer)\s*[:=]\s*", tail, flags=re.I)[-1]
    tail = tail.strip().rstrip(".").strip().strip("$").strip()
    tail = re.sub(r"\\(?:d?frac)\{([+-]?\d+)\}\{(\d+)\}", r"\1/\2", tail)
    tail = re.sub(r"\\boxed\{([^{}]+)\}", r"\1", tail).strip().rstrip(".").strip()
    unit = str(row.get("unit") or "").strip()
    if unit and tail.lower().endswith(" " + unit.lower()):
        tail = tail[: -(len(unit) + 1)].strip()
    if (
        tail.endswith("%")
        and "%" not in str(row["answer"])
        and not re.search("percent|%", unit + " " + row["question"], re.I)
    ):
        return None
    return numeric(tail)


def score(output, row):
    ans = parse(output, row)
    return dict(
        prediction=str(ans) if ans is not None else None,
        correct=ans is not None and ans == numeric(row["answer"]),
    )


def inputs_for(proc, device, i, row, mode):
    title = row.get("table_title") or ""
    question = row["question"] + "\n" + PROMPT
    if title:
        question = f"Table title: {title}\n" + question
    content = []
    if mode == "text":
        question = row["table"] + "\n\n" + question
    else:
        content.append({"type": "image"})
    content.append({"type": "text", "text": question})
    prompt = proc.apply_chat_template(
        [{"role": "user", "content": content}], add_generation_prompt=True
    )
    if mode == "text":
        return proc.tokenizer(prompt, return_tensors="pt").to(device)
    with Image.open(ROOT / "tables" / f"{i}.png") as img:
        return proc(images=img.convert("RGB"), text=prompt, return_tensors="pt").to(
            device, torch.bfloat16
        )


def decode(core, proc, inputs, digits, row, config, preview):
    chart = config["task"] == "chartqa"
    policy = TablePolicy(config["method"], digits, preview, config["tau"])
    gate = policy.gate

    counts = Counter()

    def tick(*_):
        counts["nfe"] += 1

    hook = core.register_forward_pre_hook(tick)
    try:
        torch.manual_seed(42)
        ids = block_diffusion_generate(
            core,
            inputs,
            table_gate=policy,
            mask_id=exp.MASK,
            gen_length=32 if chart else LIMIT,
            block_length=exp.BLOCK,
            denoising_steps=exp.BLOCK,
            temperature=1.0,
            top_k=1,
            top_p=1.0,
            remasking_strategy="low_confidence_dynamic",
            confidence_threshold=0.7,
            stopping_criteria_idx=list(exp.EOS),
        )
    finally:
        hook.remove()
    tokens = ids[0, inputs.input_ids.shape[1] :].tolist()
    end = next((j for j, t in enumerate(tokens) if t in (*exp.EOS, exp.MASK)), len(tokens))
    output = proc.tokenizer.decode(tokens[:end], skip_special_tokens=True).strip()
    assert gate.next_pos is None
    metrics = (
        dict(
            prediction=output or None,
            correct=chartqa.matches(output, row["label"], False),
            relaxed=chartqa.matches(output, row["label"], True),
        )
        if chart
        else score(output, row)
    )
    return dict(
        output=output,
        **metrics,
        event=gate.event,
        counts=dict(gate.stats + policy.stats),
        nfe=counts["nfe"],
        length=end,
        emitted_eos=any(t in exp.EOS for t in tokens[: end + 1]),
    )


def summarize(records):
    base = [r["off"] for r in records]
    gate = [r["on"] for r in records]
    return dict(
        n=len(records),
        off_correct=sum(x["correct"] for x in base),
        on_correct=sum(x["correct"] for x in gate),
        wins=sum(b["correct"] and not a["correct"] for a, b in zip(base, gate)),
        losses=sum(a["correct"] and not b["correct"] for a, b in zip(base, gate)),
        eligible=sum(x["event"] is not None for x in gate),
        deferred=sum(bool(x["event"] and x["event"]["deferred"]) for x in gate),
        off_parsed=sum(x["prediction"] is not None for x in base),
        on_parsed=sum(x["prediction"] is not None for x in gate),
        off_without_eos=sum(not x["emitted_eos"] for x in base),
        on_without_eos=sum(not x["emitted_eos"] for x in gate),
        off_nfe=sum(x["nfe"] for x in base) / len(base),
        on_nfe=sum(x["nfe"] for x in gate) / len(gate),
    )


@torch.inference_mode()
def run(config, output):
    checkpoint, mode, split, limit = (
        config[key] for key in ("checkpoint", "mode", "split", "limit")
    )
    chart = config["task"] == "chartqa"
    if chart:
        rows = chartqa.load(Path(config["data_root"]) / "chartqa" / "val.parquet")
        ids = list(rows)
    else:
        rows = load_split(split)
        ids = selection(rows, split)
    if split == "test" and len(ids) != 1611:
        raise ValueError(f"Expected 1611 eligible questions, found {len(ids)}")
    if not ids:
        raise ValueError("No eligible questions")
    if limit:
        ids = ids[:limit]
    core = AutoModelForImageTextToText.from_pretrained(
        str(checkpoint), torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cuda:0"
    ).eval()
    proc = AutoProcessor.from_pretrained(str(checkpoint), trust_remote_code=True)
    digits = {
        i
        for i, s in enumerate(
            proc.tokenizer.batch_decode(
                [[i] for i in range(len(proc.tokenizer))], clean_up_tokenization_spaces=False
            )
        )
        if re.fullmatch(r"\s*\d+", s)
    }
    if not digits:
        raise ValueError("Tokenizer produced no digit tokens")
    if not chart and mode == "image":
        (ROOT / "tables").mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    with (output / "predictions.jsonl").open("x", encoding="utf8") as stream:
        for i in ids:
            if not chart and mode == "image":
                fetch_image(i)
                if not (ROOT / "tables" / f"{i}.png").exists():
                    raise FileNotFoundError(f"Missing table {i}.png")
            row = rows[i]
            inputs = (
                chartqa.inputs_for(proc, core.device, row)
                if chart
                else inputs_for(proc, core.device, i, row, mode)
            )
            args = (core, proc, inputs, digits, row, config)
            off = decode(*args, False)
            on = decode(*args, True) if off["event"] else off
            if off["event"]:
                assert off["event"]["state"] == on["event"]["state"]
            record = dict(
                id=i,
                mode=mode,
                family="numeric" if chart else family(row),
                answer=row["label"] if chart else row["answer"],
                off=off,
                on=on,
            )
            print(json.dumps(record, ensure_ascii=False), file=stream, flush=True)
            records.append(record)
    report = summarize(records)
    for arm in ("off", "on"):
        if chart:
            report[arm + "_relaxed"] = 100 * sum(r[arm]["relaxed"] for r in records) / len(records)
        report[arm + "_em"] = 100 * report[arm + "_correct"] / len(records)
    save(output / "summary.json", report)
    print(json.dumps(report, indent=2))
