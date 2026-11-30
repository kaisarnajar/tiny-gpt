# tiny-gpt

A small GPT language model written from scratch in PyTorch. It is pre-trained on a mix of children's stories,
educational web pages and Python code, then instruction-tuned to answer questions in a small chat page:

![The chat page answering “What is the capital of France?” and writing a reverse_string function](images/chat_answers.jpg)

Simple questions often get good answers. With only 34M parameters, many facts are wrong and only very simple code
works: see [Evaluation](#evaluation).

## Model

The text flows from top to bottom. T is the number of tokens in the input (at most 512). On the left is the shape
of the data after each part, on the right its learned parameters.

<p align="center">
  <img src="images/architecture.png" alt="Architecture: tokenizer, token and position embeddings, 8 Transformer blocks with LayerNorm, masked multi-head attention, feed-forward network and residual connections, final LayerNorm, output layer and softmax" width="640">
</p>

Each block computes `x = x + attention(ln1(x))` and then `x = x + ffn(ln2(x))`: the arrows on the left are these
residual connections, which add the block's input back after attention and after the feed-forward network.

| Setting | Value |
|---|---|
| tokenizer | byte-level BPE, 16,384 tokens (including `<|endoftext|>`) |
| context length | 512 tokens |
| numbers per token (d_model) | 512 |
| attention heads | 8 × 64 |
| FFN hidden size | 2,048 |
| blocks | 8 |

## Parameters: 33,870,848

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

## Next: 125M model for software engineering

The same code (`model.py`), scaled up and trained on code, documentation, GitHub issues and commits, Stack Overflow
and educational web pages. Training is about to start.

<p align="center">
  <img src="images/architecture_125m.png" alt="125M architecture: 32k BPE tokenizer, token and position embeddings, 14 Transformer blocks with 12 attention heads and a 3,072 feed-forward layer, final LayerNorm, output layer and softmax" width="640">
</p>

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

## Data

| Source | Characters | Documents |
|---|---|---|
| stories: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | 300M | ~373,000 stories |
| web: [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (one file) | 700M | ~147,000 pages |
| code: [codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) (one file) | 500M | ~56,000 Python files |

`data.py` shuffles each source, keeps 1% of it for validation (`data/val_stories.txt`, `data/val_web.txt`,
`data/val_code.txt`) and mixes the rest into `data/train.txt`: 570,752 documents, 1.5 GB, 382.6M tokens.

## Training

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

## Generation speed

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

## Instruction tuning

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

## Evaluation

`evaluate.py` asks both models 100 hand-written questions from [`evals/questions.json`](evals/questions.json) and
checks the answers automatically. None of the questions is in the training data (10 that were too close to an
Alpaca question were rephrased).

| Group | Questions | Checked by |
|---|---|---|
| facts | 40, e.g. “What is the capital of Japan?” | the answer contains the expected word (Tokyo) |
| instructions | 20, e.g. “List three fruits.”, “Answer yes or no: is the Earth round?” | the right form: a list with 3 items, a short answer with the right word |
| code | 40, e.g. “Write a Python function is_prime(n) …” | the function is run against unit tests in a separate process (5-second limit) |

| Model, decoding | Facts | Instructions | Code (tests pass) | Stops by itself | Repeats itself |
|---|---|---|---|---|---|
| base (`model.pt`), greedy | 2% | 5% | 0% | 3% | 97% |
| base, temperature 0.7 | 5% | 15% | 0% | 4% | 92% |
| **instruction-tuned (`sft.pt`), greedy** | **15%** | **50%** | **25%** | **92%** | **23%** |
| instruction-tuned, temperature 0.7 | 18% | 55% | 8% | 89% | 21% |

| Model | Answer loss | Stories | Web | Code |
|---|---|---|---|---|
| base | 2.856 | 1.459 | 3.618 | 1.847 |
| instruction-tuned | **2.181** | 1.674 | 3.843 | 2.096 |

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

Every question, answer and result is in [`logs/eval_34m.json`](logs/eval_34m.json). These numbers are the baseline
for the next, larger model.

## How we got here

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

## Files

| File | What it does |
|---|---|
| `data.py` | downloads the three sources and writes `data/train.txt` and the three validation files |
| `bpe.py` | byte-level BPE tokenizer; `python bpe.py` trains `bpe.json` on the first 50M characters of `data/train.txt` |
| `model.py` | the model: `Attention`, `FFN`, `Block` and `GPT`; attention can take a KV cache for fast generation |
| `train.py` | tokenizes the data (cached in `data/*.npy`), trains the model and saves `model.pt` |
| `sft.py` | downloads the instruction data into `data/sft/`, fine-tunes `model.pt` to answer questions and saves `sft.pt`; resumes from `sft_checkpoint.pt` |
| `generate.py` | generates text token by token (`stream`) with a KV cache, and temperature, top-k and top-p sampling; `answer` wraps a question in the instruction format; `python generate.py "question"` answers with `sft.pt` |
| `explore.py` | model report: settings, validation per source, fixed samples and next-token guesses |
| `evaluate.py` | asks both models the 100 questions in `evals/questions.json`, checks the answers (runs the code against unit tests) and saves `logs/eval_34m.json` |
| `server.py` | web server for the chat page; answers with `sft.pt` and streams each new piece of text with Server-Sent Events (SSE) |
| `frontend/` | the chat page (React) |

## Run

```bash
pip install -r requirements.txt
python data.py                       # downloads about 2.7 GB and writes the data files
python train.py                      # about 7 hours on an Apple-silicon Mac; resumes from checkpoint.pt
python sft.py                        # instruction tuning, about 1 hour; saves sft.pt
python generate.py "What is photosynthesis?"
python explore.py                    # model report, to compare models after training
python evaluate.py                   # 100 test questions for model.pt and sft.pt, about 10 minutes
```

The data files are not in the repository; `data.py` downloads them. `bpe.json` is in the repository, so
`bpe.py` is only needed to rebuild the tokenizer.

Chat in the browser:

```bash
cd frontend && npm install && npm run build && cd ..
python server.py
```

Then open http://localhost:8000.

![The chat page with example questions and sliders for temperature, top-k and top-p](images/chat_start.jpg)
