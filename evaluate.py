import json
import os
import re
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn

import explore
import sft
import train
from generate import answer

MAX_TOKENS = 200
MODELS = {"base": "model.pt", "sft": "sft.pt"}
SETTINGS = {"greedy": {"temperature": 0}, "temperature 0.7": {"temperature": 0.7}}


def has(text, words):
    return any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.IGNORECASE) for w in words)


def list_items(text):
    lines = [line for line in text.splitlines() if re.match(r"\s*(\d+[.)]|[-*•])\s+", line)]
    if lines:
        return len(lines)
    first = text.strip().splitlines()[0] if text.strip() else ""
    return len([part for part in re.split(r",|\band\b", first) if part.strip(" .")])


def code_of(text):
    start = text.find("def ")
    if start == -1:
        return ""
    lines = []
    for line in text[start:].replace("```", "").splitlines():
        if lines and line.strip() and not line[0].isspace() and not line.startswith(("def ", "import ", "from ")):
            break
        lines.append(line)
    return "\n".join(lines)


def run_tests(code, tests):
    program = "import math\n" + code + "\n" + "\n".join(f"assert {test}" for test in tests) + "\n"
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "test.py")
        open(path, "w").write(program)
        try:
            return subprocess.run([sys.executable, "-I", path], cwd=folder, capture_output=True,
                                  timeout=5).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def passed(q, text):
    if q["type"] == "fact":
        return has(text, q["answers"])
    if q["type"] == "code":
        return run_tests(code_of(text), q["tests"])
    if q["check"] == "list":
        return list_items(text) >= q["n"]
    if q["check"] == "contains":
        return has(text, q["answers"])
    if q["check"] == "short":
        return has(text, q["answers"]) and len(text.split()) <= q["n"]
    return has(text, q["answers"]) and len(text.split()) >= q["n"]


def repeats(text):
    words = text.lower().split()
    grams = [tuple(words[i:i + 6]) for i in range(len(words) - 5)]
    return len(grams) != len(set(grams))


def percent(rows, key, kind=None):
    rows = [row for row in rows if kind is None or row["type"] == kind]
    return 100 * sum(row[key] for row in rows) / len(rows)


def main():
    questions = json.load(open("evals/questions.json"))
    rows, summary = [], {}
    for name, path in MODELS.items():
        model, bpe = train.load_model(path)
        for setting, options in SETTINGS.items():
            torch.manual_seed(0)
            for q in questions:
                text = "".join(answer(model, bpe, q["question"], max_new_tokens=MAX_TOKENS, **options)).strip()
                rows.append(dict(model=name, setting=setting, type=q["type"], question=q["question"], answer=text,
                                 passed=passed(q, text), stopped=len(bpe.encode(text)) < MAX_TOKENS - 5,
                                 repeats=repeats(text)))
            done = [row for row in rows if row["model"] == name and row["setting"] == setting]
            summary[f"{name}, {setting}"] = {"facts": percent(done, "passed", "fact"),
                                            "instructions": percent(done, "passed", "instruction"),
                                            "code": percent(done, "passed", "code"),
                                            "stops": percent(done, "stopped"), "repeats": percent(done, "repeats")}
        model.to(train.DEVICE)
        _, val = sft.examples(bpe)
        summary[name] = {"answer loss": sft.val_loss(model, val, nn.CrossEntropyLoss(), bpe.eos_id),
                         **explore.validation(model)}
    print(f"\n{'model, setting':24} {'facts':>6} {'instr':>6} {'code':>6} {'stops':>6} {'repeats':>8}")
    for key, v in summary.items():
        if "," in key:
            print(f"{key:24} {v['facts']:5.0f}% {v['instructions']:5.0f}% {v['code']:5.0f}% {v['stops']:5.0f}% "
                  f"{v['repeats']:7.0f}%")
    print(f"\n{'model':8} {'answer loss':>12} {'stories':>8} {'web':>6} {'code':>6}")
    for name in MODELS:
        v = summary[name]
        print(f"{name:8} {v['answer loss']:12.3f} {v['stories']:8.3f} {v['web']:6.3f} {v['code']:6.3f}")
    json.dump({"summary": summary, "answers": rows}, open("logs/eval_34m.json", "w"), indent=1)


if __name__ == "__main__":
    main()
