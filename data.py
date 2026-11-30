import difflib
import hashlib
import os
import re
import sys
import urllib.request
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import get_token

from bpe import BPE

EOS = "<|endoftext|>"
CHARS_PER_TOKEN = 4
HF = "https://huggingface.co/datasets/"
STARCODER = HF + "bigcode/starcoderdata/resolve/main/"
STACKOVERFLOW = HF + "mikex86/stackoverflow-posts/resolve/main/"
FINEWEB = HF + "HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/"


def starcoder(folder, n, total):
    return [f"{STARCODER}{folder}/train-{i:05d}-of-{total:05d}.parquet" for i in range(n)]


FILES = {
    "python": starcoder("python", 6, 59),
    "javascript": starcoder("javascript", 2, 65),
    "typescript": starcoder("typescript", 1, 27),
    "java": starcoder("java", 2, 87),
    "c": starcoder("c", 1, 53),
    "cpp": starcoder("cpp", 1, 48),
    "go": starcoder("go", 1, 24),
    "rust": starcoder("rust", 1, 9),
    "shell": starcoder("shell", 1, 4),
    "sql": starcoder("sql", 1, 11),
    "html": starcoder("html", 1, 29),
    "css": starcoder("css", 1, 12),
    "yaml": starcoder("yaml", 1, 4),
    "dockerfile": starcoder("dockerfile", 1, 1),
    "markdown": starcoder("markdown", 2, 79),
    "notebooks": starcoder("jupyter-structured-clean-dedup", 2, 6),
    "issues": starcoder("github-issues-filtered-structured", 2, 59),
    "commits": starcoder("git-commits-cleaned", 7, 55),
    "stackoverflow": [f"{STACKOVERFLOW}stackoverflow-posts-{i:05d}-of-00058.parquet" for i in range(7)],
    "web": [f"{FINEWEB}{i:03d}_00000.parquet" for i in range(2)],
}
TOKENS = {
    "python": 1.10e9, "javascript": 0.25e9, "typescript": 0.15e9, "java": 0.20e9, "c": 0.10e9, "cpp": 0.10e9,
    "go": 0.08e9, "rust": 0.07e9, "shell": 0.06e9, "sql": 0.06e9, "html": 0.03e9, "css": 0.02e9, "yaml": 0.02e9,
    "dockerfile": 0.01e9, "markdown": 0.25e9, "notebooks": 0.25e9, "issues": 0.30e9, "commits": 0.20e9,
    "stackoverflow": 0.75e9, "web": 1.00e9,
}
HEADER = re.compile(r"^(?:<(?:reponame|filename|gh_stars)>[^<\n]*)+\n?")
CODE = ["python", "javascript", "typescript", "java", "c", "cpp", "go", "rust", "shell", "sql", "html", "css",
        "yaml", "dockerfile", "commits"]
SECRET = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|sk-[A-Za-z0-9]{32,}")


def path_of(source, url):
    return f"data/raw/{source}/{url.split('/')[-1]}"


def download(source, url):
    path = path_of(source, url)
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {get_token()}"})
    with urllib.request.urlopen(request) as response, open(path + ".part", "wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)
    os.rename(path + ".part", path)
    print(f"{path}  {os.path.getsize(path) / 1e9:.2f} GB", flush=True)


def rows(source, column):
    for url in FILES[source]:
        parquet = pq.ParquetFile(path_of(source, url))
        for group in range(parquet.num_row_groups):
            yield from parquet.read_row_group(group, columns=[column]).column(column).to_pylist()


def notebook(text):
    out = []
    parts = re.split(r"(<jupyter_text>|<jupyter_code>|<jupyter_output>)", text.replace("<jupyter_start>", ""))
    for tag, cell in zip(parts[1::2], parts[2::2]):
        cell = cell.strip()
        if tag == "<jupyter_text>" and cell:
            out.append(cell)
        if tag == "<jupyter_code>" and cell:
            out.append(f"```python\n{cell}\n```")
        if tag == "<jupyter_output>" and cell and cell != "<empty_output>" and len(cell) < 500:
            out.append(f"Output:\n{cell}")
    return "\n\n".join(out)


def issue(text):
    text = text.replace("<issue_start>", "").replace("<issue_closed>", "\n\n(closed)")
    return text.replace("<issue_comment>", "\n\n").strip()


def commit(text):
    parts = re.split(r"<commit_msg>|<commit_after>", text.removeprefix("<commit_before>"))
    if len(parts) != 3:
        return ""
    before, message, after = parts
    if len(before) + len(after) > 100_000:
        return ""
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=3)
    return message.strip() + "\n\n" + "\n".join(list(diff)[2:])


def stackoverflow():
    answers = defaultdict(list)
    for url in FILES["stackoverflow"]:
        table = pq.read_table(path_of("stackoverflow", url), columns=["Id", "PostTypeId", "ParentId", "Score", "Body"])
        table = table.filter(pc.and_(pc.equal(table["PostTypeId"], 2), pc.greater_equal(table["Score"], 0)))
        for parent, score, body in zip(*(table[c].to_pylist() for c in ["ParentId", "Score", "Body"])):
            answers[parent].append((score, body))
    for url in FILES["stackoverflow"]:
        table = pq.read_table(path_of("stackoverflow", url), columns=["Id", "PostTypeId", "Title", "Body"])
        table = table.filter(pc.equal(table["PostTypeId"], 1))
        for id, title, body in zip(*(table[c].to_pylist() for c in ["Id", "Title", "Body"])):
            if id in answers:
                best = sorted(answers.pop(id), key=lambda a: -a[0])[:3]
                yield f"Question: {title}\n\n{body.strip()}" + "".join(f"\n\nAnswer:\n{b.strip()}" for _, b in best)


def documents(source):
    if source == "stackoverflow":
        yield from stackoverflow()
    elif source == "web":
        yield from rows(source, "text")
    else:
        for text in rows(source, "content"):
            if source == "notebooks":
                yield notebook(text)
            elif source == "issues":
                yield issue(text)
            elif source == "commits":
                yield commit(text)
            else:
                yield HEADER.sub("", text)


def good(source, text):
    if not 100 <= len(text) <= 100_000 or SECRET.search(text):
        return False
    lines = text.splitlines()
    if source in CODE and (max(map(len, lines)) > 1000 or len(text) / len(lines) > 100):
        return False
    return sum(c.isalpha() for c in text) / len(text) >= 0.25


def prepare(source, seen):
    os.makedirs("data/text", exist_ok=True)
    target = TOKENS[source] * CHARS_PER_TOKEN
    counts = {"train": [0, 0], "val": [0, 0]}
    with open(f"data/text/train_{source}.txt", "w") as train, open(f"data/text/val_{source}.txt", "w") as val:
        for text in documents(source):
            text = text.replace("\r\n", "\n").strip()
            digest = hashlib.md5(text.encode()).digest()
            if digest in seen or not good(source, text):
                continue
            seen.add(digest)
            split = "val" if len(seen) % 100 == 0 else "train"
            (val if split == "val" else train).write(text + "\n" + EOS + "\n")
            counts[split][0] += 1
            counts[split][1] += len(text)
            if counts["train"][1] >= target:
                break
    n, chars = counts["train"]
    print(f"{source:14} {n:>10,} docs {chars / 1e9:6.2f}B chars ~{chars / CHARS_PER_TOKEN / 1e9:5.2f}B tokens "
          f"(target {TOKENS[source] / 1e9:.2f}B)  val {counts['val'][0]:,} docs", flush=True)


def tokenize(name):
    bpe = BPE.load("bpe_32k.json")
    total = 0
    with open(f"data/text/{name}.txt") as f, open(f"data/tokens/{name}.bin", "wb") as out:
        while text := f.read(10_000_000):
            while (line := f.readline()) and line != EOS + "\n":
                text += line
            ids = np.array(bpe.encode(text + line), dtype=np.int16)
            ids.tofile(out)
            total += len(ids)
            if len(bpe.cache) > 1_000_000:
                bpe.cache.clear()
    return name, total


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        for source, urls in FILES.items():
            for url in urls:
                download(source, url)
    if sys.argv[1:2] == ["prepare"]:
        seen = set()
        for source in sys.argv[2:] or FILES:
            prepare(source, seen)
    if sys.argv[1:] == ["tokenize"]:
        os.makedirs("data/tokens", exist_ok=True)
        names = sorted((n[:-4] for n in os.listdir("data/text")), key=lambda n: -os.path.getsize(f"data/text/{n}.txt"))
        with Pool(8) as pool:
            for name, total in pool.imap_unordered(tokenize, names):
                print(f"{name:20} {total:>14,} tokens", flush=True)
        with open("data/tokens/train.bin", "wb") as out:
            for source in FILES:
                out.write(open(f"data/tokens/train_{source}.bin", "rb").read())
