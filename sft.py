import json
import math
import os
import random
import time
import urllib.request

import torch
import torch.nn as nn

import train
from generate import template

HF = "https://huggingface.co/datasets/"
SOURCES = {
    "alpaca": HF + "yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json",
    "code_alpaca": HF + "sahil2801/CodeAlpaca-20k/resolve/main/code_alpaca_20k.json",
}
BATCH_SIZE = 16
EPOCHS = 2
LR = 1e-4
WARMUP = 100
EVAL_EVERY = 500
CHECKPOINT = "sft_checkpoint.pt"


def download():
    os.makedirs("data/sft", exist_ok=True)
    for name, url in SOURCES.items():
        path = f"data/sft/{name}.json"
        if not os.path.exists(path):
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path)


def examples(bpe):
    out = []
    for name in SOURCES:
        for row in json.load(open(f"data/sft/{name}.json")):
            question = row["instruction"] + ("\n" + row["input"] if row["input"] else "")
            prompt = bpe.encode(template(question))
            ids = prompt + bpe.encode(row["output"]) + [bpe.eos_id]
            if len(ids) <= train.CONTEXT_LEN:
                out.append((ids, len(prompt)))
    random.Random(0).shuffle(out)
    n_val = len(out) // 50
    return out[n_val:], out[:n_val]


def make_batch(batch, eos_id):
    T = max(len(ids) for ids, _ in batch) - 1
    xs, ys = [], []
    for ids, n_prompt in batch:
        x = ids[:-1] + [eos_id] * (T - len(ids) + 1)
        y = [-100] * (n_prompt - 1) + ids[n_prompt:] + [-100] * (T - len(ids) + 1)
        xs.append(x)
        ys.append(y)
    return torch.tensor(xs).to(train.DEVICE), torch.tensor(ys).to(train.DEVICE)


def learning_rate(step, steps):
    if step < WARMUP:
        return LR * step / WARMUP
    return LR * 0.5 * (1 + math.cos(math.pi * (step - WARMUP) / (steps - WARMUP)))


@torch.no_grad()
def val_loss(model, val, loss_fn, eos_id):
    model.eval()
    total, count = 0, 0
    for i in range(0, len(val), BATCH_SIZE):
        x, y = make_batch(val[i:i + BATCH_SIZE], eos_id)
        n = (y != -100).sum().item()
        total += train.forward_loss(model, loss_fn, x, y).item() * n
        count += n
    model.train()
    return total / count


def main():
    torch.manual_seed(42)
    download()
    model, bpe = train.load_model("model.pt")
    model.to(train.DEVICE).train()
    train_set, val = examples(bpe)
    print(f"examples: {len(train_set):,} train, {len(val):,} val")
    order, rng = [], random.Random(1)
    for _ in range(EPOCHS):
        shuffled = rng.sample(train_set, len(train_set))
        order += [shuffled[i:i + BATCH_SIZE] for i in range(0, len(shuffled), BATCH_SIZE)]
    steps = len(order)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    first_step = 1
    if os.path.exists(CHECKPOINT):
        checkpoint = torch.load(CHECKPOINT, map_location=train.DEVICE)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        first_step, best = checkpoint["step"] + 1, checkpoint["best"]
        print(f"resuming from step {checkpoint['step']}", flush=True)
    else:
        best = val_loss(model, val, loss_fn, bpe.eos_id)
        print(f"step 0  val {best:.4f}  (base model)", flush=True)

    losses, start = [], time.time()
    for step in range(first_step, steps + 1):
        batch = order[step - 1]
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, steps)
        x, y = make_batch(batch, bpe.eos_id)
        loss = train.forward_loss(model, loss_fn, x, y)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.item())

        if step % EVAL_EVERY == 0 or step == steps:
            loss = val_loss(model, val, loss_fn, bpe.eos_id)
            if loss < best:
                best = loss
                torch.save(model.state_dict(), "sft.pt")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                        "best": best}, CHECKPOINT)
            print(f"step {step}/{steps}  train {sum(losses) / len(losses):.4f}  val {loss:.4f}  "
                  f"lr {learning_rate(step, steps):.6f}  {(time.time() - start) / 60:.1f} min", flush=True)
            losses = []


if __name__ == "__main__":
    main()
