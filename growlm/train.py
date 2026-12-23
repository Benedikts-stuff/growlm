"""Train on the synthetic curriculum. M1: fixed architecture, no growth yet.

PYTHONPATH=. python -m growlm.train --out /mnt/mimo/growlm/runs/static_m1
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from growlm import data as D
from growlm import grow as GR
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


def make_opt(m, lr):
    decay = [p for p in m.parameters() if p.ndim >= 2]
    rest = [p for p in m.parameters() if p.ndim < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": rest, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95))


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
    acc, loss = {}, {}
    for task, (x, y) in evalsets.items():
        with torch.autocast("cuda", torch.bfloat16):
            l, ok = loss_and_hits(m, x, y)
        acc[task], loss[task] = ok.float().mean().item(), l.item()
    m.train()
    return acc, loss


@torch.no_grad()
def worst(m, tok, evalpairs, evalsets, tasks, k=5):
    """The k eval examples of the current stage with the highest loss, with the model's greedy answer."""
    rows = []
    for t in tasks:
        x, y = evalsets[t]
        sel = y != -100
        with torch.autocast("cuda", torch.bfloat16):
            logits = m.logits(m.hidden(x)[sel]).float()  # answer positions only: full logits need GBs
        tok_loss = torch.zeros_like(y, dtype=torch.float)
        tok_loss[sel] = F.cross_entropy(logits, y[sel], reduction="none")
        ex_loss = tok_loss.sum(1) / sel.sum(1)
        pred = torch.zeros_like(y)
        pred[sel] = logits.argmax(-1)
        for i in ex_loss.topk(k).indices.tolist():
            p, a = evalpairs[t][i]
            rows.append({"task": t, "loss": round(ex_loss[i].item(), 3), "code": p[:-len(D.MARK)], "answer": a,
                         "model": tok.decode(pred[i][sel[i]].tolist())})
    return sorted(rows, key=lambda r: -r["loss"])[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--grow", action="store_true", help="start from the seed and grow; caps = --layers/--heads/--neurons")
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
    ap.add_argument("--patience", type=int, default=2, help="evals without 1%% stage-loss improvement before growing")
    ap.add_argument("--trial-steps", type=int, default=300, help="training steps per growth trial")
    ap.add_argument("--lookahead", type=int, default=1, help="growth steps to look ahead in trials (1 = greedy)")
    ap.add_argument("--beam", type=int, default=2, help="branches kept per lookahead level")
    ap.add_argument("--margin", type=float, default=0.0, help="relative gain over 'none' needed to grow")
    ap.add_argument("--decide", choices=["trial", "tiny"], default="trial",
                    help="trial: train copies and compare; tiny: closed-form bottleneck score (TINY/SENN)")
    ap.add_argument("--kappa", type=float, default=3.0, help="tiny: depth must beat width by this factor")
    ap.add_argument("--shadow", action="store_true", help="tiny: also run trials, only to log agreement")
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
    if a.grow:
        m = GrowLM.seed(c, step=0, stage=D.STAGES[0][0], event=-1, decision="seed").to(dev)
    else:
        m = build_static(c, a.layers, a.heads, a.neurons).to(dev)
    opt = make_opt(m, a.lr)
    er = random.Random(1234)  # fixed eval sets, 256 per task
    evalpairs = {t: [D.sample(t, er) for _ in range(256)] for t in D.TASKS}
    evalsets = {t: D.batch(tok, ps, dev) for t, ps in evalpairs.items()}
    decider = GR.Decider(patience=a.patience)

    log = open(os.path.join(a.out, "log.jsonl"), "w")
    events = open(os.path.join(a.out, "events.jsonl"), "w")
    print(f"active params {m.active_params() / 1e6:.1f}M  arch {m.arch()}")
    stage, stage_start, tokens, compute, n_events, t0 = 0, 0, 0, 0, 0, time.time()
    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / a.warmup)
        x, y = D.batch(tok, [D.sample(D.pick_task(stage, r, a.replay), r) for _ in range(a.bs)], dev)
        tokens += x.numel()
        compute += x.numel() * m.active_params()  # param-tokens, for equal-compute comparisons
        with torch.autocast("cuda", torch.bfloat16):
            loss, _ = loss_and_hits(m, x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

        if step % a.eval_every == 0:
            acc, eloss = evaluate(m, evalsets)
            name, tasks = D.STAGES[stage]
            stage_acc = sum(acc[t] for t in tasks) / len(tasks)
            stage_loss = sum(eloss[t] for t in tasks) / len(tasks)
            rec = {"step": step, "stage": name, "loss": round(loss.item(), 4), "stage_loss": round(stage_loss, 4),
                   "stage_acc": round(stage_acc, 3), "acc": {k: round(v, 3) for k, v in acc.items()},
                   "tokens": tokens, "compute": compute, "active_params": m.active_params(), "arch": m.arch(),
                   "sec": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"{step:6d} {name:7s} loss {stage_loss:.3f} stage_acc {stage_acc:.3f} "
                  + " ".join(f"{k}={v:.2f}" for k, v in acc.items())
                  + f"  {m.active_params() / 1e6:.2f}M {len(m.order)}L  {time.time() - t0:.0f}s", flush=True)
            if stage_acc >= a.stage_acc or step - stage_start >= a.max_stage_steps:
                if stage + 1 == len(D.STAGES):
                    break
                stage, stage_start = stage + 1, step
                decider.reset()
                print(f"--> stage {D.STAGES[stage][0]}", flush=True)
                continue
            if a.grow and decider.update(step, stage_loss):
                px, py = D.batch(tok, [D.sample(r.choice(list(tasks)), r) for _ in range(a.bs)], dev)
                info = {"event": n_events, "step": step, "stage": name, "stage_loss": round(stage_loss, 4),
                        "stage_acc": round(stage_acc, 3)}
                score = lambda t: sum(evaluate(t, {k: evalsets[k] for k in tasks})[1].values()) / len(tasks)
                levels = lambda: [[D.batch(tok, [D.sample(D.pick_task(stage, r, a.replay), r) for _ in range(a.bs)], dev)
                                   for _ in range(a.trial_steps)] for _ in range(a.lookahead)]
                run_trials = lambda: GR.lookahead(m, opt, lambda t: make_opt(t, a.lr), lambda t: GR.pressure(t, px, py),
                                                  levels(), score, beam=a.beam, margin=a.margin)
                groups = None
                if a.decide == "tiny":
                    width, depth, _ = GR.tiny_scores(m, [(px, py)] + [D.batch(tok, [D.sample(r.choice(list(tasks)), r) for _ in range(a.bs)], dev)])
                    decision, _, sig = GR.tiny_decide(width, depth, a.kappa)
                    press = [u["score"] * (u["sig"] > 0) for u in (depth if decision == "depth" else width)]
                    groups = max(4, math.ceil(sig / m.c.group)) if decision == "width" else None
                    info["tiny"] = {"width": width, "depth": depth}
                    trials = {}
                    if a.shadow:
                        _, trials, info["paths"] = run_trials()
                else:
                    press = GR.pressure(m, px, py)
                    decision, trials, info["paths"] = run_trials()
                info["trials"] = {k: round(v, 4) for k, v in trials.items()}
                ids = GR.grow(m, decision, press, info, exact=True, groups=groups) if decision != "none" else []
                ev = {**info, "decision": decision, "units": ids, "pressure": [round(p, 6) for p in press],
                      "arch": m.arch(), "active_params": m.active_params(),
                      "worst": worst(m, tok, evalpairs, evalsets, tasks)}
                events.write(json.dumps(ev) + "\n"); events.flush()
                n_events += 1
                tiny = info.get("tiny")
                print(f"  ++ event #{ev['event']} "
                      + (f"tiny w={max(w['score'] for w in tiny['width']):.2e}/sig{max(w['sig'] for w in tiny['width'])} "
                         f"d={max(d['score'] for d in tiny['depth']):.2e}/sig{max(d['sig'] for d in tiny['depth'])} " if tiny else "")
                      + ("trials " + " ".join(f"{k}={v:.3f}" for k, v in trials.items()) if trials else "")
                      + f" -> {decision}: {len(ids)} units, {len(m.order)}L {m.active_params() / 1e6:.2f}M", flush=True)

    torch.save({"model": m.state_dict(), "arch": m.arch(), "order": m.order, "births": m.log, "config": vars(c)},
               os.path.join(a.out, "final.pt"))


if __name__ == "__main__":
    main()
