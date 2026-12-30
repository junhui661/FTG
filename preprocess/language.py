"""Convert one benchmark split to the JSONL layout used by FTG."""

import argparse
import json
from pathlib import Path

SOURCES = {
    "svamp": ("ChilleD/SVAMP", None),
    "gsm8k": ("openai/gsm8k", "main"),
    "math500": ("HuggingFaceH4/MATH-500", None),
    "mbpp": ("google-research-datasets/mbpp", "sanitized"),
    "humaneval": ("openai/openai_humaneval", None),
}


def convert(task, row):
    if task == "svamp":
        if "gold" in row:
            return row
        return dict(
            id=row["ID"],
            q=row["Body"].strip() + " " + row["Question"].strip(),
            gold=str(row["Answer"]),
            type=row["Type"],
        )
    if task == "gsm8k":
        if "gold" in row:
            return {"q": row["q"], "gold": str(row["gold"])}
        return {
            "q": row["question"],
            "gold": row["answer"].split("####")[-1].strip().replace(",", ""),
        }
    if task == "mbpp" and "prompt" not in row:
        row["prompt"] = row["text"]
    required = {
        "math500": ["problem", "answer", "level"],
        "humaneval": ["prompt", "test", "entry_point", "task_id"],
        "mbpp": ["prompt", "test_list", "task_id"],
    }
    for k in required[task]:
        if k not in row:
            raise ValueError(f"{task} is missing {k}")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=SOURCES)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument(
        "--source", type=Path, help="Use a local JSONL file instead of Hugging Face"
    )
    parser.add_argument(
        "--data-root", type=Path, default=Path(__file__).resolve().parents[1] / "datasets"
    )
    a = parser.parse_args()
    if a.split == "train" and a.task != "gsm8k":
        parser.error("Only GSM8K uses training examples")
    if a.source:
        rows = [
            json.loads(l) for l in a.source.read_text(encoding="utf8").splitlines() if l.strip()
        ]
    else:
        from datasets import load_dataset

        split = "train+test" if a.task == "svamp" else a.split
        rows = load_dataset(*SOURCES[a.task], split=split)
    result = [convert(a.task, row) for row in rows]
    if a.task == "svamp" and len({row["id"] for row in result}) != len(result):
        raise ValueError("Duplicate SVAMP question IDs")
    if not result:
        raise ValueError("Empty split")
    a.data_root.mkdir(parents=True, exist_ok=True)
    name = f"gsm8k_{a.split}" if a.task == "gsm8k" else a.task
    dest = a.data_root / f"{name}.jsonl"
    with dest.open("x", encoding="utf8") as f:
        for row in result:
            print(json.dumps(row, ensure_ascii=False), file=f)
    print(f"{len(result)} examples saved to {dest}")


if __name__ == "__main__":
    main()
