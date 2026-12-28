# tiny-gpt

**A small GPT, written from scratch to understand how language models work.**

PyTorch · FastAPI · React

<img src="images/chat_answers.png" alt="The chat page answering “What is the capital of France?” and writing a reverse_string function" width="900" />

## What is tiny-gpt?

tiny-gpt is a small GPT language model with 34M parameters. It is pre-trained on a mix of children's stories,
educational web pages and Python code, then instruction-tuned to answer questions in a small chat page. Simple
questions often get good answers, but many facts are wrong and only very simple code works.

## Highlights

<table>
  <tr>
    <td width="50%"><b>Built from scratch</b><br>The tokenizer, the Transformer, the training loop and the KV cache are written by hand in PyTorch.</td>
    <td width="50%"><b>Trained at home</b><br>34M parameters, trained on a Mac in 7 hours, on stories, web pages and Python code.</td>
  </tr>
  <tr>
    <td width="50%"><b>It answers questions</b><br>After instruction tuning it answers, writes lists and simple functions, and stops by itself.</td>
    <td width="50%"><b>Measured, not guessed</b><br>100 test questions, checked automatically. The code it writes runs against unit tests.</td>
  </tr>
  <tr>
    <td width="50%"><b>Fast answers</b><br>The KV cache makes it 5.4 times faster: 392 tokens per second on the CPU.</td>
    <td width="50%"><b>A bigger one is coming</b><br>A 125M model for software engineering is in training, with the same code.</td>
  </tr>
</table>

## Quick start

You need Python 3.12 and Node.js. The trained model is not in the repository, so you train it yourself: about 8 hours
on an Apple-silicon Mac, with 2.7 GB of data to download.

**1. Get the code of the 34M model.** The newest code trains the 125M model, so this uses an earlier commit:

```bash
git clone https://github.com/kaisarnajar/tiny-gpt.git
cd tiny-gpt
git checkout 5f3b7fa
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**2. Download the data and train:**

| Command | What it does |
|---|---|
| `python data.py` | downloads about 2.7 GB and writes the data files |
| `python train.py` | pre-training, about 7 hours; resumes from `checkpoint.pt` |
| `python sft.py` | instruction tuning, about 1 hour; saves `sft.pt` |

**3. Ask a question:**

```bash
python generate.py "What is photosynthesis?"
```

**4. Or chat in the browser:**

```bash
cd frontend && npm install && npm run build && cd ..
python server.py
```

Then open http://localhost:8000.

<details>
<summary><b>The chat page</b></summary>

![The chat page with example questions and sliders for temperature, top-k and top-p](images/chat_start.png)
</details>

## How it works

The diagram shows the 125M model now in training (see below);
the 34M model has the same parts with smaller sizes. The text flows left to right, one row after another. Under each
part are its learned parameters (purple) and the shape of the data (gray); T is the number of tokens.

<p align="center">
  <img src="images/architecture_125m.png" alt="125M architecture: 32k BPE tokenizer, token and position embeddings, 14 Transformer blocks with LayerNorm, 12-head masked attention, a 3,072 feed-forward network and residual connections, final LayerNorm, output layer and softmax">
</p>

Each block computes `x = x + attention(ln1(x))` and then `x = x + ffn(ln2(x))`: the lines above the boxes are these
residual connections, which add the block's input back after attention and after the feed-forward network.

<details>
<summary><b>Sizes of the 34M model</b></summary>

| Setting | Value |
|---|---|
| tokenizer | byte-level BPE, 16,384 tokens (including `<|endoftext|>`) |
| context length | 512 tokens |
| numbers per token (d_model) | 512 |
| attention heads | 8 × 64 |
| FFN hidden size | 2,048 |
| blocks | 8 |
</details>

<details>
<summary><b>All parameters: 33,870,848</b></summary>

| Layer | Shape | Parameters |
|---|---|---|
| Token embedding | 16,384 × 512 | 8,388,608 |
| Position embedding | 512 × 512 | 262,144 |
| **Block** (× 8) | | **3,150,336** each |
| &nbsp;&nbsp;LayerNorm 1 | 512 + 512 | 1,024 |
| &nbsp;&nbsp;Attention W_q, W_k, W_v, W_o | 4 × 512 × 512 | 1,048,576 |
| &nbsp;&nbsp;LayerNorm 2 | 512 + 512 | 1,024 |
| &nbsp;&nbsp;FFN layer 1 | 512 × 2,048 + 2,048 | 1,050,624 |
| &nbsp;&nbsp;FFN layer 2 | 2,048 × 512 + 512 | 1,049,088 |
| 8 blocks | 8 × 3,150,336 | 25,202,688 |
| Final LayerNorm | 512 + 512 | 1,024 |
| Output layer | weights shared with the token embedding, + 16,384 biases | 16,384 |
| **Total** | | **33,870,848** |

74% of the parameters are in the 8 blocks and 25% in the token embedding. The output layer reuses the token
embedding (weight tying), which saves 8.4M parameters. Stored as 32-bit floats, `model.pt` is 138 MB.
</details>

<details>
<summary><b>Data</b></summary>

| Source | Characters | Documents |
|---|---|---|
| stories: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | 300M | ~373,000 stories |
| web: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (one file) | 700M | ~147,000 pages |
| code: [codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) (one file) | 500M | ~56,000 Python files |

`data.py` shuffles each source, keeps 1% of it for validation (`data/val_stories.txt`, `data/val_web.txt`,
`data/val_code.txt`) and mixes the rest into `data/train.txt`: 570,752 documents, 1.5 GB, 382.6M tokens.
</details>

<details>
<summary><b>Pre-training</b></summary>

| | |
|---|---|
| batches | 16 random windows of 512 tokens; the target is the same window shifted by one token |
| steps | 60,000 (492M tokens, about 1.3 passes over the data) |
| optimizer | AdamW; learning rate warms up to 0.0006 in 1,000 steps, then decays to 0.00006 (cosine); gradients clipped at 1.0 |
| speed | bfloat16 on the Mac's GPU (MPS), 0.4 s per step, about 19,500 tokens per second |
| saving | every 1,000 steps: `checkpoint.pt` (model, optimizer and step, so training can resume) and `model.pt` when the mean validation loss is the best so far |
| time | 7.0 hours; full training output in [`logs/train_34m.log`](logs/train_34m.log) |

| Validation | Loss | Perplexity | Next token guessed right |
|---|---|---|---|
| stories | 1.46 | 4.3 | 62.5% |
| web | 3.62 | 37.2 | 35.2% |
| code | 1.85 | 6.3 | 62.9% |

The loss starts at 9.8, close to a random guess among 16,384 tokens (ln 16,384 = 9.7).

![Pre-training loss: train loss and validation loss for stories, web text and code over 60,000 steps](images/pretraining_loss.png)

Stories are the easiest (simple words, repeated patterns), web text the hardest (facts and names cannot be guessed).
</details>

<details>
<summary><b>Instruction tuning</b></summary>

Pre-training teaches the model to continue text. Instruction tuning (supervised fine-tuning) teaches it to answer.
`sft.py` starts from `model.pt` and saves `sft.pt`; the chat uses `sft.pt`.

| | |
|---|---|
| data | [Alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) (51,760 general instructions) and [CodeAlpaca-20k](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) (20,022 coding tasks); examples over 512 tokens dropped → 68,841 train, 1,404 validation |
| format | `### Question:` + question + `### Answer:` + answer + `<\|endoftext\|>` |
| loss | only on the answer and the end token; question and padding targets are −100, which the loss ignores |
| batches | 16 examples, padded to the longest one |
| training | 2 passes (8,606 steps), learning rate 0.0001 (100 warm-up steps, cosine to 0), bf16 on the Mac's GPU; 59 minutes of training, with three 10-minute cooling pauses at steps 2,500, 4,500 and 6,500 |
| checkpoint | `sft_checkpoint.pt` (model, optimizer and step) every 500 steps; running `sft.py` again resumes from it |
| log | [`logs/sft_34m.log`](logs/sft_34m.log) |

![Instruction tuning loss: validation answer loss falls from 2.86 to 2.18 over 8,606 steps](images/sft_loss.png)

| | Before (`model.pt`) | After (`sft.pt`) |
|---|---|---|
| answer loss on validation questions | 2.856 | **2.181** |
| “What is the capital of France?” | repeats the question again and again | The capital of France is Paris. |
| “Write a Python function that adds two numbers.” | repeats the question | `def add_numbers(num1, num2): return num1 + num2` |
| “Translate 'good morning' into French.” | repeats `### Answer:` | In French, the French people are not alone. They are not alone. … |

Answers above are at temperature 0. The chat uses temperature 0.7 by default: asked “What is the capital of
France?” 20 times, it says Paris 15 times at 0.7 but only 6 times at 1.0.

The tuned model forgets a little of its pre-training: validation loss rises from 1.46 to 1.67 on stories, 3.62 to
3.84 on web text and 1.85 to 2.10 on code. That is the usual price of fine-tuning.
</details>

<details>
<summary><b>Generation speed and the KV cache</b></summary>

- **Time to first token (TTFT):** the time from sending the prompt until the first new token is ready. This is
  how long you wait before the answer starts to appear.
- **Time per token:** the time to generate each following token. This sets how fast the answer streams;
  1 / time per token is the speed in tokens per second.

Generation uses a **KV cache**: the keys and values of every token are stored after they are computed, so each
new token only computes its own. The first step reads the whole prompt (**prefill**) and fills the cache; every
later step processes only the new token (**decode**). The text is exactly the same as without the cache.

Measured with `stream()` on the Mac's CPU (Apple M6), temperature 0.8, up to 300 new tokens, for three prompts,
three runs each:

| | Without KV cache | With KV cache |
|---|---|---|
| time to first token | 5 ms | **5 ms** |
| time per token, first 50 tokens | 5.6 ms | **2.3 ms** |
| time per token, last 50 of 300 tokens | 23.9 ms | **2.7 ms** |
| time per token, average | 14.0 ms (72 tokens per second) | **2.6 ms (392 tokens per second)** |
| a full 300-token answer | 4.3 seconds | **0.8 seconds** |

Without the cache each token gets slower as the text grows, because the model reads the whole text again for every
new token. With the cache the time per token stays nearly flat: **5.4 × faster** on average.
</details>

<details>
<summary><b>The next model: 125M parameters for software engineering</b></summary>

The same code (`model.py`), scaled up and trained on code, documentation, GitHub issues and commits, Stack Overflow
and educational web pages. Training is in progress: see [logs/train_125m.md](logs/train_125m.md).

| Setting | 34M | 125M |
|---|---|---|
| tokenizer | 16,384 tokens | 32,768 tokens |
| context length | 512 tokens | 1,024 tokens |
| numbers per token (d_model) | 512 | 768 |
| attention heads | 8 × 64 | 12 × 64 |
| FFN hidden size | 2,048 | 3,072 |
| blocks | 8 | 14 |
| parameters | 33,870,848 | 125,173,760 |
| training tokens | 492M | 4.9B (planned) |
</details>

<details>
<summary><b>How we got here, step by step</b></summary>

The model was built one piece at a time, checking after each piece that the validation loss went down.

**Building the Transformer** on 50,000 made-up sentences ("he is a doctor", "the cow lives on the farm"),
with a vocabulary of 225 words:

| # | What was added | Parameters | Train loss | Val loss |
|---|---|---|---|---|
| 1 | A dummy model: one weight and one bias, trained with AdamW, to learn the training loop | 2 | – | – |
| 2 | Token and position embeddings, softmax and cross-entropy loss | 29,537 | 1.273 | 1.270 |
| 3 | Masked self-attention (one head): each word can look at the earlier words | 45,921 | 0.907 | 0.904 |
| 4 | Multi-head attention (4 heads × 16) | 45,921 | 0.908 | 0.906 |
| 5 | Residual connection: `x = x + attention(x)` | 45,921 | 0.905 | 0.901 |
| 6 | LayerNorm before attention and before the output layer | 46,177 | 0.902 | 0.899 |
| 7 | Feed-forward network (64 → 256 → GELU → 64) | 79,393 | 0.900 | 0.895 |
| 8 | Two Transformer blocks stacked: the same structure as GPT-2 | 129,121 | 0.900 | 0.894 |
| 9 | Byte-level BPE tokenizer written by hand, so the model can read any text | – | – | – |

Attention made the biggest difference. Before it, "he is a" and "she is a" got the same predictions,
because the model saw only the current word.

**Scaling up** on real text, with the same code:

| # | Model | Data | Parameters | Training | Train loss | Val loss |
|---|---|---|---|---|---|---|
| 10 | 4 blocks, d_model 128, 4,096-token BPE | 22.5 MB of TinyStories | 1.86M | 2 minutes | 2.32 | 2.38 |
| 11 | 6 blocks, d_model 384 | 500 MB of TinyStories | 12.3M | 43 minutes | 1.91 | 1.90 |
| 12 | 8 blocks, d_model 512, 16,384-token BPE | 1.5 GB of stories, web text and Python code | 33.9M | 7 hours | 2.52 | 2.30 (stories 1.46, web 3.64, code 1.81) |

The train loss is the average over the last part of training, while the model was still improving, so it is a
little above the val loss of the final model. Train and val staying close means the model is not memorizing the
training data. Row 10 is the exception: with only 22.5 MB of stories the train loss fell below the val loss,
the first sign of memorizing, which is why the next run used 500 MB. In the last row both are averages over the
mixed data.

Along the way the project also got a chat page, temperature, top-k and top-p sampling, and a model report
(`explore.py`). Losses can be compared within the first table (same data and vocabulary), but not between
the two tables, or between rows of the second table that use a different tokenizer or data.
</details>

## Results

100 hand-written questions, checked automatically. None of them is in the training data.

| Model, decoding | Facts | Instructions | Code (tests pass) | Stops by itself | Repeats itself |
|---|---|---|---|---|---|
| base (`model.pt`), greedy | 2% | 5% | 0% | 3% | 97% |
| base, temperature 0.7 | 5% | 15% | 0% | 4% | 92% |
| **instruction-tuned (`sft.pt`), greedy** | **15%** | **50%** | **25%** | **92%** | **23%** |
| instruction-tuned, temperature 0.7 | 18% | 55% | 8% | 89% | 21% |

What the numbers say:

- **Instruction tuning taught the form.** The base model repeats the question in 97% of answers and almost never
  stops; the tuned model answers, writes lists and code when asked, and stops in 92% of answers.
- **It did not add knowledge.** Facts stay weak: “What is the capital of Japan?” gets “The capital of Japan is
  Japan.” “Paris” works in the chat because the capital of France appears 21 times in the instruction data.
- **Simple code works.** 10 of 40 functions pass all tests, for example `is_even`, `reverse_string`,
  `sort_list` and `remove_duplicates`. Typical failures: `subtract` returns `a * b`, or the function gets another
  name than the one asked for.
- **Temperature 0.7** helps facts and instructions a little but hurts code (25% → 8%): one wrong token breaks a
  program.

<details>
<summary><b>How we tested</b></summary>

`evaluate.py` asks both models 100 hand-written questions from [`evals/questions.json`](evals/questions.json) and
checks the answers automatically. None of the questions is in the training data (10 that were too close to an
Alpaca question were rephrased).

| Group | Questions | Checked by |
|---|---|---|
| facts | 40, e.g. “What is the capital of Japan?” | the answer contains the expected word (Tokyo) |
| instructions | 20, e.g. “List three fruits.”, “Answer yes or no: is the Earth round?” | the right form: a list with 3 items, a short answer with the right word |
| code | 40, e.g. “Write a Python function is_prime(n) …” | the function is run against unit tests in a separate process (5-second limit) |

| Model | Answer loss | Stories | Web | Code |
|---|---|---|---|---|
| base | 2.856 | 1.459 | 3.618 | 1.847 |
| instruction-tuned | **2.181** | 1.674 | 3.843 | 2.096 |

Every question, answer and result is in [`logs/eval_34m.json`](logs/eval_34m.json). These numbers are the baseline
for the next, larger model.
</details>

## Known limits

- **Facts are often wrong:** it knows only 15 to 18% of the facts we asked for.
- **Only very simple code:** 10 of 40 functions pass all their tests.
- **Short memory:** it sees at most 512 tokens at once, question and answer together.
- **English only:** asked for “good morning” in French, it repeats a sentence about French people.
- **No ready model to download:** you have to train it first.

## Project files

This is the newest code, for the 125M model. The commit in the quick start has the older `data.py`, `bpe.py`,
`train.py` and `explore.py`.

| File | What it does |
|---|---|
| `data.py` | downloads, cleans and tokenizes the data of the 125M model: `python data.py download`, then `prepare`, then `tokenize`. It also needs `pip install huggingface_hub`, a Hugging Face login and access to StarCoder's data |
| `bpe.py` | byte-level BPE tokenizer; `python bpe.py` trains `bpe_32k.json` on the prepared data. The 34M model uses `bpe.json` |
| `model.py` | the model: `Attention`, `FFN`, `Block` and `GPT`; attention can take a KV cache for fast generation |
| `train.py` | trains the 125M model and saves `model_125m.pt`; resumes from `checkpoint_125m.pt`. After each checkpoint it commits and pushes its log |
| `sft.py` | downloads the instruction data into `data/sft/`, fine-tunes `model.pt` to answer questions and saves `sft.pt`; resumes from `sft_checkpoint.pt` |
| `generate.py` | generates text token by token (`stream`) with a KV cache, and temperature, top-k and top-p sampling; `answer` wraps a question in the instruction format; `python generate.py "question"` answers with `sft.pt` |
| `explore.py` | model report: settings, validation per source, fixed samples and next-token guesses |
| `evaluate.py` | asks both models the 100 questions in `evals/questions.json`, checks the answers (runs the code against unit tests) and saves `logs/eval_34m.json` |
| `server.py` | web server for the chat page; answers with `sft.pt` and streams each new piece of text with Server-Sent Events (SSE) |
| `frontend/` | the chat page (React) |

## License

[MIT](LICENSE)

## Let's talk

I'm **Kaisar Ahmad Najar**, and I built tiny-gpt end to end: the tokenizer, the model, the training, the evaluation
and the chat page. If you're building an AI product and want someone who understands how these models work inside,
I'd love to hear from you.

**[Open an issue](https://github.com/kaisarnajar/tiny-gpt/issues)** or find me on
**[GitHub](https://github.com/kaisarnajar)**.
