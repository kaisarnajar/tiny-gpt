import re
import subprocess
from datetime import datetime, timedelta

LOG = "logs/train_125m.log"
REPORT = "logs/train_125m.md"
STEPS = 150_000
TOKENS_PER_STEP = 32_768
SECONDS_PER_STEP = 8.3
FORMAT = "%Y-%m-%d %H:%M"


def git_checkpoints():
    out = subprocess.run(["git", "log", "--reverse", "--format=%ct %s", "--", LOG],
                         capture_output=True, text=True).stdout
    points = []
    for line in out.splitlines():
        match = re.match(r"(\d+) Train 125M: step ([\d,]+)", line)
        if match:
            points.append((int(match[2].replace(",", "")), datetime.fromtimestamp(int(match[1]))))
    return points


def read_sessions():
    sessions, previous = [], ""
    for line in open(LOG):
        match = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d)  (.*)", line.strip())
        stamp, text = (datetime.strptime(match[1], FORMAT), match[2]) if match else (None, line.strip())
        if text.startswith("resuming from step"):
            sessions.append({"from": int(text.split()[-1]), "lines": []})
        elif text.startswith("parameters") and not previous.startswith("resuming"):
            sessions.append({"from": 0, "lines": []})
        elif text.startswith("step"):
            sessions[-1]["lines"].append((stamp, text))
        previous = text
    return sessions


def assign_checkpoints(sessions, points):
    for s in sessions:
        steps = [int(t.split()[1]) for _, t in s["lines"]]
        s["to"] = max(steps) if steps else s["from"]
        s["checkpoints"] = []
    i = 0
    for step, when in points:
        while i < len(sessions) and not sessions[i]["from"] < step <= sessions[i]["to"]:
            i += 1
        if i < len(sessions):
            sessions[i]["checkpoints"].append((step, when))


def session_start(s):
    stamped = [stamp for stamp, _ in s["lines"] if stamp]
    if stamped:
        return stamped[0], True
    rows = [(int(t.split()[1]), float(t.split()[-2])) for _, t in s["lines"] if " train " in t]
    guesses = []
    for step, when in s["checkpoints"]:
        before = [(st, h) for st, h in rows if st <= step]
        if before:
            st, h = before[-1]
            guesses.append(when - timedelta(seconds=h * 3600 + (step - st) * SECONDS_PER_STEP))
    return (sorted(guesses)[len(guesses) // 2] if guesses else None), False


def fmt(when, exact=True):
    if when is None:
        return "unknown"
    return when.strftime(FORMAT) if exact else "~" + when.strftime(FORMAT)


def build():
    sessions = read_sessions()
    assign_checkpoints(sessions, git_checkpoints())
    rows, vals, checkpoints, table = [], [], {}, []
    for n, s in enumerate(sessions, 1):
        start, exact = session_start(s)
        for stamp, text in s["lines"]:
            parts = text.split()
            step = int(parts[1])
            when = stamp or (start + timedelta(hours=float(parts[-2])) if start and " train " in text else None)
            if " train " in text:
                rows.append((step, fmt(when, bool(stamp)), parts[3], parts[5], parts[7], n, parts[-2]))
            elif " val " in text:
                when = stamp or (start + timedelta(hours=float(rows[-1][6])) if start and rows and rows[-1][0] == step
                                 else None)
                vals.append((step, fmt(when, bool(stamp)), parts[3], re.findall(r"(\w+) ([\d.]+)", text.split("(")[1])))
            elif text.endswith("checkpoint") and stamp:
                checkpoints[step] = fmt(stamp)
        for step, when in s["checkpoints"]:
            checkpoints.setdefault(step, fmt(when))
        last = s["lines"][-1][1] if s["lines"] else ""
        if last.endswith("stopped"):
            end = "stopped"
        elif n == len(sessions):
            end = "running"
        else:
            end = "interrupted"
        stamped = [stamp for stamp, text in s["lines"] if stamp and text.endswith("checkpoint")]
        last_point = stamped[-1] if stamped else s["checkpoints"][-1][1] if s["checkpoints"] else None
        table.append((n, fmt(start, exact), fmt(last_point), s["from"], s["to"], end))
    for i, (step, when, val, groups) in enumerate(vals):
        if step in checkpoints and when == "unknown":
            vals[i] = (step, checkpoints[step], val, groups)

    step = max(checkpoints) if checkpoints else 0
    best = min(vals, key=lambda v: float(v[2])) if vals else None
    out = ["# 125M training progress", "",
           f"Updated {datetime.now().strftime(FORMAT)}. Times starting with ~ are reconstructed from the hours "
           "column of the log and the git time of each checkpoint push; the others are exact.", "",
           "| | |", "|---|---|",
           f"| Last checkpoint | step {step:,} / {STEPS:,} ({step / STEPS:.1%}) |",
           f"| Tokens | {step * TOKENS_PER_STEP / 1e9:.2f}B / {STEPS * TOKENS_PER_STEP / 1e9:.2f}B |"]
    if best:
        out.append(f"| Best val loss | {best[2]} at step {best[0]:,} |")
    out += ["", "## Validation", ""]
    if vals:
        names = [name for name, _ in vals[0][3]]
        out += ["| Step | Time | Val loss | " + " | ".join(names) + " |",
                "|---|---|---|" + "---|" * len(names)]
        out += [f"| {s:,} | {w} | **{v}** | " + " | ".join(x for _, x in g) + " |" for s, w, v, g in vals]
    out += ["", "## Sessions", "", "| # | Start | Last checkpoint | From step | To step | End |",
            "|---|---|---|---|---|---|"]
    out += [f"| {n} | {a} | {b} | {f:,} | {t:,} | {e} |" for n, a, b, f, t, e in table]
    out += ["", "## Training loss (every 100 steps)", "",
            "| Step | Time | Train loss | LR | Tokens | Session |", "|---|---|---|---|---|---|"]
    out += [f"| {s:,} | {w} | {l} | {lr} | {t} | {n} |" for s, w, l, lr, t, n, _ in rows]
    out += ["", "## Checkpoints", "", "| Step | Time | Tokens |", "|---|---|---|"]
    out += [f"| {s:,} | {checkpoints[s]} | {s * TOKENS_PER_STEP / 1e9:.3f}B |" for s in sorted(checkpoints)]
    open(REPORT, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    build()
