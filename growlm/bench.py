"""RepoBench v1.1 Python, in_file split: predict the next line of a file (Oct-Dec 2023 repos, after both models' data).

Both models run through the same greedy loop, prompt and context cut, so only the model differs.
The prompt ends *before* the last newline: StarCoder's tokenizer merges "\n" with the next line's indent, so a prompt
ending in "\n" forces an unusual token boundary (tiny_starcoder dropped from 17.5% to 2.5% exact match).

PYTHONPATH=. python -m growlm.bench --model /mnt/mimo/growlm/runs/m3/final.pt --ctx 2048
PYTHONPATH=. python -m growlm.bench --model /mnt/mimo/growlm/models/tiny_starcoder_py --ctx 2048
"""
import argparse
import difflib
import json
import os
import random

import pyarrow.parquet as pq
import torch

from growlm.data import load_tokenizer

REPOBENCH = "/mnt/mimo/growlm/data/raw/repobench/in_file-00000-of-00001-9721c68f6224a587.parquet"


def load_model(path, dev):
    if path.endswith(".pt"):
        from growlm.model import GrowLM
        d = torch.load(path, map_location="cpu")
        m = GrowLM.from_active(d, dev) if "blocks" in d else GrowLM.load(path, dev)  # snapshot or checkpoint
        return m.eval(), (lambda x: m(x)), m.c.ctx
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
    return m, (lambda x: m(x).logits), m.config.n_positions


def first_line(text):
    """First non-empty line after the prompt's own (unfinished) last line; None while it is not finished yet."""
    lines = text.split("\n")[1:]
    for i, l in enumerate(lines):
        if l.strip():
            return l.strip() if i + 1 < len(lines) else None
    return None


@torch.no_grad()
def complete(fwd, tok, ids, max_new=64):
    x = torch.tensor([ids], device="cuda")
    out = []
    for _ in range(max_new):
        with torch.autocast("cuda", torch.bfloat16):
            nxt = fwd(x)[0, -1].argmax().item()
        out.append(nxt)
        line = first_line(tok.decode(out))
        if line is not None:
            return line
        x = torch.cat([x, torch.tensor([[nxt]], device="cuda")], 1)
    lines = [l for l in tok.decode(out).split("\n")[1:] if l.strip()]
    return lines[0].strip() if lines else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=2048, help="prompt + answer tokens the model may see")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--out")
    a = ap.parse_args()
    tok = load_tokenizer()
    m, fwd, model_ctx = load_model(a.model, "cuda")
    ctx = min(a.ctx, model_ctx)
    rows = pq.read_table(REPOBENCH).to_pylist()
    rows = random.Random(0).sample(rows, min(a.n, len(rows)))  # same examples for every model
    em, es, per = 0, 0.0, []
    for i, r in enumerate(rows):
        prompt = f"# Path: {r['file_path']}\n{r['import_statement']}\n{r['cropped_code']}".rstrip("\n")
        ids = tok.encode(prompt).ids[-(ctx - a.max_new):]
        gen, gold = complete(fwd, tok, ids, a.max_new), r["next_line"].strip()
        hit, sim = gen == gold, difflib.SequenceMatcher(None, gen, gold).ratio()
        em += hit; es += sim
        per.append({"level": r["level"], "em": hit, "es": round(sim, 3), "gen": gen, "gold": gold})
        if (i + 1) % 100 == 0:
            print(f"{i + 1:5d}  EM {em / (i + 1) * 100:.1f}  ES {es / (i + 1) * 100:.1f}", flush=True)
    res = {"model": a.model, "ctx": ctx, "n": len(rows), "em": em / len(rows), "es": es / len(rows)}
    print(json.dumps(res))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({**res, "examples": per}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
