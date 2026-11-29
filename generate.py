import sys

import torch

from train import load_model


def stream(model, bpe, prompt, temperature=1.0, top_k=0, top_p=0.9, max_new_tokens=300):
    ids = bpe.encode(prompt)
    sent = bpe.decode(ids)
    cache, new = [], ids
    for _ in range(max_new_tokens):
        if not cache or len(ids) > model.context_len:
            cache, new = [{} for _ in model.blocks], ids[-model.context_len:]
        with torch.no_grad():
            logits = model(torch.tensor([new]), cache)[0, -1]

        if temperature == 0:
            next_id = logits.argmax().item()
        else:
            logits = logits / temperature
            if top_k > 0:
                kth_best = logits.topk(top_k).values[-1]
                logits[logits < kth_best] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            if top_p < 1.0:
                sorted_probs, order = probs.sort(descending=True)
                remove = sorted_probs.cumsum(0) - sorted_probs >= top_p
                probs[order[remove]] = 0
                probs = probs / probs.sum()
            next_id = torch.multinomial(probs, 1).item()

        if next_id == bpe.eos_id:
            break
        ids.append(next_id)
        new = [next_id]
        text = bpe.decode(ids)
        if not text.endswith("\ufffd"):
            yield text[len(sent):]
            sent = text


def template(question):
    return f"### Question:\n{question}\n### Answer:\n"


def answer(model, bpe, question, **settings):
    return stream(model, bpe, template(question), **settings)


def generate(model, bpe, prompt, **settings):
    return prompt + "".join(stream(model, bpe, prompt, **settings))


if __name__ == "__main__":
    model, bpe = load_model("sft.pt")
    questions = sys.argv[1:] or ["What is the capital of France?", "Give three tips for staying healthy.",
                                 "Write a Python function that adds two numbers."]
    for question in questions:
        print(f"Q: {question}\nA: ", end="", flush=True)
        for piece in answer(model, bpe, question, temperature=0.7):
            print(piece, end="", flush=True)
        print("\n")
