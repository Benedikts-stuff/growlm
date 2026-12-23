"""Train on the synthetic curriculum. M1: fixed architecture, no growth yet.

PYTHONPATH=. python -m growlm.train --out /mnt/mimo/growlm/runs/static_m1
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F

from growlm import data as D
from growlm.model import Config, GrowLM


def build_static(c, layers, heads, neurons):
    m = GrowLM(c)
    for pos in range(layers):
        m.add_layer(pos, step=0)
        for _ in range(heads):
            m.add_head(pos, step=0)
        for _ in range(neurons // c.group):
            m.add_neurons(pos, step=0)
    return m


def loss_and_hits(m, x, y):
    sel = y != -100
    logits = m.logits(m.hidden(x)[sel]).float()
    loss = F.cross_entropy(logits, y[sel])
    hit = torch.ones_like(y, dtype=torch.bool)
    hit[sel] = logits.argmax(-1) == y[sel]
    return loss, hit.all(1)  # teacher-forced exact match == greedy exact match


@torch.no_grad()
def evaluate(m, evalsets):
    m.eval()
    acc = {}
    for task, (x, y) in evalsets.items():
        with torch.autocast("cuda", torch.bfloat16):
            _, ok = loss_and_hits(m, x, y)
        acc[task] = ok.float().mean().item()
    m.train()
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--neurons", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=7e-4)  # 2e-3 was unstable: add-only 87% then collapse to 43%
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--stage-acc", type=float, default=0.95)
    ap.add_argument("--max-stage-steps", type=int, default=2000)
    ap.add_argument("--replay", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", help="comma-separated tasks as a single stage (for isolated experiments)")
    a = ap.parse_args()
    if a.only:
        D.STAGES[:] = [("only", {t: D.TASKS[t] for t in a.only.split(",")})]

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    r = random.Random(a.seed)
    dev = "cuda"
    tok = D.load_tokenizer()
    c = Config(d_model=a.d_model, max_layers=max(a.layers, 1), max_heads=a.heads, max_neurons=a.neurons)
    m = build_static(c, a.layers, a.heads, a.neurons).to(dev)
    decay = [p for p in m.parameters() if p.ndim >= 2]
    rest = [p for p in m.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    er = random.Random(1234)  # fixed eval sets, 256 per task
    evalsets = {t: D.batch(tok, [D.sample(t, er) for _ in range(256)], dev) for t in D.TASKS}

    log = open(os.path.join(a.out, "log.jsonl"), "w")
    print(f"active params {m.active_params() / 1e6:.1f}M  arch {m.arch()}")
    stage, stage_start, tokens, t0 = 0, 0, 0, time.time()
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / a.warmup)
        x, y = D.batch(tok, [D.sample(D.pick_task(stage, r, a.replay), r) for _ in range(a.bs)], dev)
        tokens += x.numel()
        with torch.autocast("cuda", torch.bfloat16):
            loss, _ = loss_and_hits(m, x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

        if step % a.eval_every == 0:
            acc = evaluate(m, evalsets)
            name, tasks = D.STAGES[stage]
            stage_acc = sum(acc[t] for t in tasks) / len(tasks)
            rec = {"step": step, "stage": name, "loss": round(loss.item(), 4), "stage_acc": round(stage_acc, 3),
                   "acc": {k: round(v, 3) for k, v in acc.items()}, "tokens": tokens,
                   "active_params": m.active_params(), "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"{step:6d} {name:7s} loss {loss.item():.3f} stage_acc {stage_acc:.3f} "
                  + " ".join(f"{k}={v:.2f}" for k, v in acc.items()) + f"  {time.time() - t0:.0f}s", flush=True)
            if stage_acc >= a.stage_acc or step - stage_start >= a.max_stage_steps:
                if stage + 1 == len(D.STAGES):
                    break
                stage, stage_start = stage + 1, step
                print(f"--> stage {D.STAGES[stage][0]}", flush=True)

    torch.save({"model": m.state_dict(), "arch": m.arch(), "order": m.order, "births": m.log, "config": vars(c)},
               os.path.join(a.out, "final.pt"))


if __name__ == "__main__":
    main()
