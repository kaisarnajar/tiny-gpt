import math
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn

from bpe import BPE
from model import GPT

BPE_PATH = "bpe_32k.json"
CONTEXT_LEN = 1024
D_MODEL = 768
N_HEADS = 12
N_LAYERS = 14
BATCH_SIZE = 8
ACCUMULATE = 4
STEPS = 150_000
LR = 6e-4
WARMUP = 2000
WEIGHT_DECAY = 0.1
LOG_EVERY = 100
EVAL_EVERY = 2000
REST = 0.5
SAVE_MINUTES = 15
WORK_MINUTES = 15
BREAK_MINUTES = 15
MODEL = "model_125m.pt"
CHECKPOINT = "checkpoint_125m.pt"
LOG = "logs/train_125m.log"
REPORT = "logs/train_125m.md"
STOP = "stop"
VAL = {
    "python": ["python"],
    "code": ["javascript", "typescript", "java", "c", "cpp", "go", "rust", "shell", "sql", "html", "css", "yaml",
             "dockerfile"],
    "notebooks": ["notebooks"],
    "markdown": ["markdown"],
    "issues": ["issues"],
    "commits": ["commits"],
    "stackoverflow": ["stackoverflow"],
    "web": ["web"],
}
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def forward_loss(model, loss_fn, x, y):
    with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "mps"):
        return loss_fn(model(x).flatten(0, 1).float(), y.flatten())


def tokens(name):
    return np.memmap(f"data/tokens/{name}.bin", dtype=np.int16, mode="r")


def get_batch(data, generator=None):
    starts = torch.randint(len(data) - CONTEXT_LEN - 1, (BATCH_SIZE,), generator=generator)
    x = torch.from_numpy(np.stack([data[i:i + CONTEXT_LEN] for i in starts]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i + 1:i + CONTEXT_LEN + 1] for i in starts]).astype(np.int64))
    return x.to(DEVICE), y.to(DEVICE)


def learning_rate(step):
    if step < WARMUP:
        return LR * step / WARMUP
    progress = (step - WARMUP) / (STEPS - WARMUP)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


@torch.no_grad()
def val_losses(model, val, loss_fn, batches=20):
    model.eval()
    losses = {}
    for name, data in val.items():
        generator = torch.Generator().manual_seed(0)
        total = 0
        for _ in range(batches):
            x, y = get_batch(data, generator)
            total += forward_loss(model, loss_fn, x, y).item()
        losses[name] = total / batches
    model.train()
    return losses


def log(text):
    print(f"{time.strftime('%Y-%m-%d %H:%M')}  {text}", flush=True)


def push(message):
    subprocess.run(["python3", "progress.py"], capture_output=True)
    subprocess.run(["git", "add", LOG, REPORT], capture_output=True)
    subprocess.run(["git", "commit", "-m", message, "--", LOG, REPORT], capture_output=True)
    subprocess.run(["git", "push"], capture_output=True)


def train():
    torch.manual_seed(42)
    bpe = BPE.load(BPE_PATH)
    train_data = tokens("train")
    val = {group: np.concatenate([tokens(f"val_{s}") for s in sources]) for group, sources in VAL.items()}
    model = GPT(bpe.vocab_size, D_MODEL, CONTEXT_LEN, N_HEADS, N_LAYERS).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    groups = [{"params": [p for p in model.parameters() if p.dim() >= 2], "weight_decay": WEIGHT_DECAY},
              {"params": [p for p in model.parameters() if p.dim() < 2], "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=LR)
    first_step, best, val_loss = 1, float("inf"), None
    if os.path.exists(CHECKPOINT):
        checkpoint = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["rng"].cpu())
        first_step, best, val_loss = checkpoint["step"] + 1, checkpoint["best"], checkpoint["val"]
        log(f"resuming from step {checkpoint['step']}")
    log(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    log(f"tokens: {len(train_data):,} train, device: {DEVICE}")

    def save(step):
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(),
                    "step": step, "best": best, "val": val_loss}, CHECKPOINT)

    losses, start = [], time.time()
    work_start = last_save = time.time()
    for step in range(first_step, STEPS + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step)
        loss = 0
        for _ in range(ACCUMULATE):
            x, y = get_batch(train_data)
            micro = forward_loss(model, loss_fn, x, y) / ACCUMULATE
            micro.backward()
            loss += micro.item()
            time.sleep(REST)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss)
        seen = step * BATCH_SIZE * ACCUMULATE * CONTEXT_LEN

        if step % LOG_EVERY == 0:
            hours = (time.time() - start) / 3600
            log(f"step {step}  train {sum(losses) / len(losses):.4f}  lr {learning_rate(step):.6f}  "
                f"tokens {seen / 1e9:.3f}B  {hours:.2f} h")
            losses = []

        if step % EVAL_EVERY == 0:
            val_loss = val_losses(model, val, loss_fn)
            mean = sum(val_loss.values()) / len(val_loss)
            if mean < best:
                best = mean
                torch.save(model.state_dict(), MODEL)
            per_group = "  ".join(f"{name} {v:.3f}" for name, v in val_loss.items())
            log(f"step {step}  val {mean:.4f} ({per_group})")

        if time.time() - last_save >= SAVE_MINUTES * 60 or step == STEPS:
            save(step)
            log(f"step {step}  checkpoint")
            val_text = f", val loss {sum(val_loss.values()) / len(val_loss):.2f}" if val_loss else ""
            push(f"Train 125M: step {step:,}, {seen / 1e9:.2f}B tokens{val_text}")
            last_save = time.time()
            if os.path.exists(STOP):
                os.remove(STOP)
                log(f"step {step}  stopped")
                return

        if time.time() - work_start >= WORK_MINUTES * 60:
            log(f"step {step}  break for {BREAK_MINUTES} minutes")
            time.sleep(BREAK_MINUTES * 60)
            work_start = time.time()
            last_save += BREAK_MINUTES * 60


def load_model(path="model.pt"):
    weights = torch.load(path, map_location="cpu")
    vocab_size, d_model = weights["token_emb.weight"].shape
    context_len = weights["pos_emb.weight"].shape[0]
    n_layers = len({k.split(".")[1] for k in weights if k.startswith("blocks.")})
    bpe = BPE.load("bpe.json" if vocab_size == 16384 else BPE_PATH)
    model = GPT(vocab_size, d_model, context_len, d_model // 64, n_layers)
    model.load_state_dict(weights)
    model.eval()
    return model, bpe


if __name__ == "__main__":
    train()
