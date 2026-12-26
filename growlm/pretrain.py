"""M3: grow a Python LM on real code (python-edu tokens), next-token loss on every position.

Everything that shapes the run adapts from measurements instead of being fixed:
- where: TINY bottleneck scores for neurons (width), a new layer (depth) and a new head (attention), per layer
- which kind and when: Thompson sampling over the kinds on measured outcomes, TINY score per param as context; grow
  as soon as the predicted gain beats continuing (Staged-Training style); TINY gain per param the action really adds
- how much: the width step `frac`, tuned by outcome; events are judged over a window relative to the tokens so far
- context: doubles (up to --max-ctx) while the model still gains from the last doubling (ctx_gain)
- batch size: follows the gradient noise scale (McCandlish et al. 2018), estimated from the micro-batches for free
- LR per layer: output weights scale with 1/fan-in beyond a reference width (muP-style)
The schedule runs on tokens (batch size changes the steps). Stops cleanly after --hours and resumes with --resume.

PYTHONPATH=. python -m growlm.pretrain --out /mnt/mimo/growlm/runs/m3 --tokens 15e9 --hours 8
"""
import argparse
import json
import keyword
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from growlm import grow as GR
from growlm.data import load_tokenizer
from growlm.model import Config, GrowLM

DATA = "/mnt/mimo/growlm/data/python-edu"


class Windows:
    """Random contiguous windows from a flat uint16 token file (documents separated by EOS). Windows start anywhere in
    the stream, so a position in the window says only how much context precedes it, not where it is in a file.
    shortcut: attention crosses document boundaries inside a window (GPT-style packing); mask per doc if it matters."""

    def __init__(self, path):
        self.a = np.memmap(path, dtype=np.uint16, mode="r")

    def batch(self, n, T, rng, device):
        s = rng.integers(0, self.a.size - T - 1, n)
        w = torch.from_numpy(self.a[s[:, None] + np.arange(T + 1)].astype(np.int64)).to(device)
        return w[:, :-1], w[:, 1:]


def lm_loss(m, x, y):
    return F.cross_entropy(m(x).flatten(0, 1).float(), y.flatten())


KINDS = ("newline", "space", "comment", "string", "keyword", "name", "number", "op")


def token_kinds(tok):
    """Kind of every vocab entry, from its text alone.
    shortcut: a word inside a string or comment counts as "name"; use Python's tokenize on whole files if that matters."""
    def kind(t):
        s = t.strip()
        if not s:
            return "newline" if "\n" in t else "space"
        if s.startswith("#"):
            return "comment"
        if "'" in s or '"' in s:
            return "string"
        if s in keyword.kwlist:
            return "keyword"
        if s.isidentifier():
            return "name"
        if s[0].isdigit():
            return "number"
        return "op"
    return torch.tensor([KINDS.index(kind(tok.decode([i]))) for i in range(tok.get_vocab_size())])


@torch.no_grad()
def val_loss(m, val, ctx):
    """Per-token loss over the fixed val windows cut to `ctx`: (loss, inputs, targets), each (windows, ctx)."""
    m.eval()
    L, X, Y = [], [], []
    for x, y in val:
        x, y = x[:, :ctx], y[:, :ctx]
        with torch.autocast("cuda", torch.bfloat16):
            L.append(F.cross_entropy(m(x).flatten(0, 1).float(), y.flatten(), reduction="none").view(y.shape))
        X.append(x); Y.append(y)
    m.train()
    return torch.cat(L), torch.cat(X), torch.cat(Y)


def loss_by_kind(L, Y, kinds):
    k = kinds.to(Y.device)[Y]
    return {name: round(L[k == i].mean().item(), 4) for i, name in enumerate(KINDS) if (k == i).any()}


def hardest(L, X, Y, tok, kinds, n=8, skip=64, before=48):
    """The n val tokens with the highest loss (after `skip` positions of context), with the code before them: what the
    model found hardest at this moment. Goes into the event's birth certificate."""
    flat = L[:, skip:].flatten().topk(n).indices
    rows = []
    for i in flat.tolist():
        w, t = divmod(i, L.size(1) - skip)
        t += skip
        tgt = Y[w, t].item()
        ids = X[w, max(0, t + 1 - before):t + 1].tolist()
        cut = max((k for k, i in enumerate(ids) if i == 0), default=-1)  # EOS decodes to "": keep only the current file
        rows.append({"loss": round(L[w, t].item(), 3), "kind": KINDS[kinds[tgt]], "target": tok.decode([tgt]),
                     "context": tok.decode(ids[cut + 1:]), "bof": cut >= 0})
    return rows


def ctx_gain(curve):
    """How much the model gains from the last doubling of its context: relative loss drop from positions
    [ctx/4, ctx/2) to [ctx/2, ctx). Still large -> the next doubling likely helps too."""
    c = curve.numel()
    a, b = curve[c // 4:c // 2].mean(), curve[c // 2:].mean()
    return ((a - b) / curve.mean()).item()


def make_opt(m, lr, fused=False, kind="adamw"):
    """AdamW with its own group for each layer's output weights (w_down, wo), so their LR can follow the layer's width.
    kind="prodigy": LR-free Adam (Mishchenko & Defazio 2023) estimates the step size d from the run; lr is then a
    multiplier on d (1.0), and the schedule and per-layer scales still apply on top."""
    groups = [{"params": [m.emb] + [p for b in m.blocks for p in (b.qkv, b.w_gate, b.w_up)], "weight_decay": 0.1, "key": "base"}]
    for i, b in enumerate(m.blocks):
        groups += [{"params": [b.w_down], "weight_decay": 0.1, "key": f"down{i}"},
                   {"params": [b.wo], "weight_decay": 0.1, "key": f"wo{i}"}]
    groups.append({"params": [m.norm] + [p for b in m.blocks for p in (b.n1, b.n2)], "weight_decay": 0.0, "key": "norm"})
    if kind == "prodigy":
        from prodigyopt import Prodigy
        return Prodigy(groups, lr=lr, betas=(0.9, 0.95), weight_decay=0.1, decouple=True, use_bias_correction=True,
                       safeguard_warmup=True)
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=fused)


def depth_lr(lr, layers, ref_layers=16, power=0.4, cap=2e-3):
    """Peak LR for the current depth. Sweep (static models, 60M tokens, AdamW + per-layer scales): best LR 2e-3 at
    8 layers (34M params), 1.5e-3 at 16 layers (59M); 4e-3 fell apart at 16 layers (+10% loss) but not at 8 (+1%).
    So the optimum drops ~L^-0.4 with depth, which per-layer width scaling does not cover. Capped at the best value
    measured for shallow models. shortcut: fitted on 2 depths; extrapolates to 24 layers (~1.3e-3)."""
    return min(cap, lr * (ref_layers / max(layers, 1)) ** power)


def lr_scale(m, key, ref_neurons=256, ref_heads=2, cap=1.0):
    """muP-style: with Adam every weight moves ~lr, and a layer's output sums over its fan-in, so the same LR hits a
    2048-neuron layer 128x harder than a 16-neuron one. Output weights get LR ~ 1/fan-in beyond the reference width.
    A/B runs: boosting narrow layers (cap 4, ref 2048) was 1.5% worse; slowing wide ones (this) 3.5% better."""
    if key.startswith("down"):
        n = m.blocks[int(key[4:])].neurons
        return min(cap, ref_neurons / n) if n else 1.0
    if key.startswith("wo"):
        h = m.blocks[int(key[2:])].heads
        return min(cap, ref_heads / h) if h else 1.0
    return 1.0


class NoiseScale:
    """Gradient noise scale B = tr(Sigma) / |G|^2 from two batch sizes we already have: one micro-batch (|g_s|^2) and
    the accumulated batch (|g_b|^2), since E|g_B|^2 = |G|^2 + tr(Sigma)/B. Both parts are averaged (EMA) separately,
    as the single-step estimates are very noisy (McCandlish et al. 2018, appendix A)."""

    def __init__(self, beta=0.999):  # ~1000 steps: with 0.99 the estimate swung 10x (15k..280k) between evals
        self.beta, self.g2, self.s, self.n = beta, 0.0, 0.0, 0

    def add(self, gs2, bs, gb2, bb):
        g2 = (bb * gb2 - bs * gs2) / (bb - bs)
        s = (gs2 - gb2) / (1 / bs - 1 / bb)
        self.g2 = self.beta * self.g2 + (1 - self.beta) * g2
        self.s = self.beta * self.s + (1 - self.beta) * s
        self.n += 1

    def value(self):
        if self.n < 200 or self.g2 <= 0:
            return None
        k = 1 - self.beta ** self.n  # bias correction cancels in the ratio, kept for readability
        return (self.s / k) / (self.g2 / k)

    def state(self):
        return vars(self).copy()

    def load(self, s):
        for k, v in s.items():
            setattr(self, k, v)


def grad_sq(m):
    gs = [p.grad for p in m.parameters() if p.grad is not None]
    return sum(n.float() ** 2 for n in torch._foreach_norm(gs)).item()


def save(path, m, opt, state):
    tmp = path + ".tmp"
    torch.save({"model": m.state_dict(), "arch": m.arch(), "order": m.order, "births": m.log, "config": vars(m.c),
                "opt": opt.state_dict(), "state": state}, tmp)
    os.replace(tmp, path)  # never leave a half-written checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--tokens", type=float, default=15e9, help="token budget (sets the LR schedule)")
    ap.add_argument("--batch-tokens", type=int, default=32768,
                    help="start value (= the minimum: the batch only grows); follows the gradient noise scale")
    ap.add_argument("--batch-range", default="32768,1048576")
    ap.add_argument("--fixed-batch", action="store_true", help="ablation")
    ap.add_argument("--micro-tokens", type=int, default=16384, help="per forward; full-vocab logits need ~13 B/token")
    ap.add_argument("--ctx", type=int, default=512, help="start context; doubles while the model gains from it")
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--fixed-ctx", action="store_true", help="ablation")
    ap.add_argument("--layers", type=int, default=24, help="caps (24 x 8 heads x 2048 neurons = ~125M with embedding)")
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--neurons", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-3,
                    help="peak LR at 16 layers, scaled with depth (depth_lr); with --opt prodigy: multiplier (1.0)")
    ap.add_argument("--fixed-lr", action="store_true", help="same peak LR at every depth (ablation, LR sweeps)")
    ap.add_argument("--opt", choices=["adamw", "prodigy"], default="adamw")
    ap.add_argument("--warmup-tokens", type=float, default=3.3e7)
    ap.add_argument("--decay-frac", type=float, default=0.2,
                    help="WSD: constant LR, then cosine to 10%% over the last fraction of tokens; stable.pt is saved "
                         "where the decay starts, so a run can be extended from there")
    ap.add_argument("--grow-frac", type=float, default=0.5, help="start value; the Controller adapts it")
    ap.add_argument("--no-mup", action="store_true", help="same LR for every layer (ablation)")
    ap.add_argument("--eval-tokens", type=float, default=1.64e7, help="max eval interval")
    ap.add_argument("--eval-min", type=float, default=4e6, help="min eval interval; in between 2%% of the tokens so far")
    ap.add_argument("--judge-frac", type=float, default=0.1,
                    help="an event is judged after max(2 evals, this fraction of the tokens so far): young models "
                         "change fast, so they can grow often")
    ap.add_argument("--val-windows", type=int, default=64)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--min-rel", type=float, default=0.05,
                    help="start value (eager: early growth is cheap, the Controller makes it more cautious if growth does not pay)")
    ap.add_argument("--tiny-seqs", type=int, default=8, help="sequences per TINY batch (two batches)")
    ap.add_argument("--no-grow", action="store_true", help="keep the seed (ablation)")
    ap.add_argument("--static", help="layers,heads,neurons: fixed model, no growth (baseline / A/B)")
    ap.add_argument("--hours", type=float, default=3.0, help="stop cleanly (and checkpoint) after this long")
    ap.add_argument("--save-every", type=int, default=500, help="steps")
    ap.add_argument("--snapshot-tokens", type=float, default=5e8,
                    help="keep the active weights (bf16) every this many tokens: model family, unit histories")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if a.opt == "prodigy":
        a.no_mup = True  # Prodigy shares one step size d across groups: no per-layer LR scales
    dev = "cuda"
    bmin, bmax = map(int, a.batch_range.split(","))
    ck_path = os.path.join(a.out, "last.pt")
    train, valw = Windows(os.path.join(a.data, "train.bin")), Windows(os.path.join(a.data, "val.bin"))
    vr = np.random.default_rng(1234)  # fixed val windows at max ctx
    val = [valw.batch(8, a.max_ctx, vr, dev) for _ in range(a.val_windows // 8)]
    decay_start = a.tokens * (1 - a.decay_frac)
    tok = load_tokenizer()
    kinds = token_kinds(tok)
    os.makedirs(os.path.join(a.out, "snapshots"), exist_ok=True)

    gns = NoiseScale()
    if a.resume:
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        m = GrowLM.load(ck_path, dev)
        opt = make_opt(m, a.lr, fused=a.opt == "adamw", kind=a.opt)
        opt.load_state_dict(ck["opt"])
        st = ck["state"]
        ctrl = GR.Controller(); ctrl.load(st["ctrl"])
        gns.load(st["gns"])
        gns.beta = NoiseScale().beta  # runs started with a shorter average keep their sums, not their beta
        decider = GR.Decider(a.patience, ctrl.min_rel, warmup=0)
        decider.best, decider.stale = st["dec_best"], st["dec_stale"]
        rng = np.random.default_rng(); rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"].cpu()); torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        print(f"resumed at step {st['step']}, {st['tokens'] / 1e9:.3f}B tokens, arch {m.arch()}")
    else:
        torch.manual_seed(a.seed)
        rng = np.random.default_rng(a.seed)
        c = Config(max_layers=a.layers, max_heads=a.heads, max_neurons=a.neurons, ctx=a.max_ctx)
        if a.static:
            from growlm.train import build_static
            m = build_static(c, *map(int, a.static.split(","))).to(dev)
            a.no_grow = True
        else:
            m = GrowLM.seed(c, step=0, tokens=0, event=-1, decision="seed").to(dev)
        m.log.append({"id": len(m.log), "kind": "context", "ctx": a.ctx, "step": 0, "tokens": 0})
        opt = make_opt(m, a.lr, fused=a.opt == "adamw", kind=a.opt)
        decider = GR.Decider(a.patience, a.min_rel, warmup=0)
        ctrl = GR.Controller(frac=a.grow_frac, min_rel=a.min_rel)
        st = {"step": 0, "tokens": 0, "compute": 0, "events": 0, "ctx": a.ctx, "batch_tokens": a.batch_tokens,
              "micro_tokens": a.micro_tokens, "next_eval": a.eval_tokens, "next_snap": 0, "stable_saved": False,
              "sec": 0.0, "hist": []}
    mode = "a" if a.resume else "w"
    log, events = open(os.path.join(a.out, "log.jsonl"), mode), open(os.path.join(a.out, "events.jsonl"), mode)
    ev = lambda d: (events.write(json.dumps(d) + "\n"), events.flush())
    print(f"active params {m.active_params() / 1e6:.2f}M  arch {m.arch()}  {a.tokens / 1e9:.1f}B tokens", flush=True)

    t0, sec0 = time.time(), st["sec"]
    while st["tokens"] < a.tokens:
        step = st["step"] = st["step"] + 1
        ctx = st["ctx"]
        if not st["stable_saved"] and st["tokens"] >= decay_start:
            save(os.path.join(a.out, "stable.pt"), m, opt, st)
            st["stable_saved"] = True
        d = max(0.0, (st["tokens"] - decay_start) / (a.tokens - decay_start))
        peak = a.lr if a.fixed_lr or a.opt == "prodigy" else depth_lr(a.lr, len(m.order))
        lr = peak * min(1.0, (st["tokens"] + 1) / a.warmup_tokens) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * d)))
        for g in opt.param_groups:
            g["lr"] = lr * (1.0 if a.no_mup else lr_scale(m, g["key"]))
        while True:  # unattended runs: on OOM (the model grew) halve the micro-batch and redo the step
            try:
                opt.zero_grad(set_to_none=True)
                mt = min(st["micro_tokens"], st["batch_tokens"] // 2)  # >= 2 micro-batches for the noise scale
                micro = max(2, st["batch_tokens"] // mt)
                for i in range(micro):
                    x, y = train.batch(max(1, mt // ctx), ctx, rng, dev)
                    with torch.autocast("cuda", torch.bfloat16):
                        loss = lm_loss(m, x, y)
                    (loss / micro).backward()
                    if i == 0:
                        gs2 = grad_sq(m) * micro ** 2  # the first micro-batch's own gradient
                break
            except torch.OutOfMemoryError:
                opt.zero_grad(set_to_none=True); loss = x = y = None; torch.cuda.empty_cache()
                assert st["micro_tokens"] > ctx, "OOM with a single sequence per micro-batch"
                st["micro_tokens"] //= 2
                print(f"OOM: micro-batch now {st['micro_tokens']} tokens", flush=True)
        n_tok = micro * x.numel()
        gns.add(gs2, x.numel(), grad_sq(m), n_tok)
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0).item()
        opt.step()
        st["gn_sum"] = st.get("gn_sum", 0.0) + gn  # grad norm / clip rate per eval: is clipping quietly lowering the LR?
        st["gn_clip"] = st.get("gn_clip", 0) + (gn > 1.0)
        st["gn_n"] = st.get("gn_n", 0) + 1
        st["tokens"] += n_tok
        st["compute"] += n_tok * m.active_params()
        if st["tokens"] >= st["next_snap"]:
            torch.save({**m.active_state(), "tokens": st["tokens"], "step": step},
                       os.path.join(a.out, "snapshots", f"t{st['tokens'] / 1e6:07.0f}M.pt"))
            st["next_snap"] += a.snapshot_tokens

        if st["tokens"] >= st["next_eval"] or st["tokens"] >= a.tokens:
            interval = min(a.eval_tokens, max(a.eval_min, 0.02 * st["tokens"]))
            st["next_eval"] = st["tokens"] + interval
            window = max(2 * interval, a.judge_frac * st["tokens"])
            L, X, Y = val_loss(m, val, ctx)
            curve = L.mean(0)
            vl, gain, by_kind = curve.mean().item(), ctx_gain(curve), loss_by_kind(L, Y, kinds)
            bn = gns.value()
            st["sec"] = sec0 + time.time() - t0
            rec = {"step": step, "tokens": st["tokens"], "ctx": ctx, "lr": lr, "loss": round(loss.item(), 4),
                   "val": round(vl, 4), "val512": round(curve[:512].mean().item(), 4), "ctx_gain": round(gain, 4),
                   "by_kind": by_kind,
                   "batch": st["batch_tokens"], "noise_scale": bn,
                   "grad_norm": st["gn_sum"] / max(st["gn_n"], 1), "clip_frac": st["gn_clip"] / max(st["gn_n"], 1), "compute": st["compute"],
                   "active_params": m.active_params(), "arch": m.arch(), "ctrl": {k: v for k, v in ctrl.state().items() if k != "pending"},
                   "sec": round(st["sec"])}
            log.write(json.dumps(rec) + "\n"); log.flush()
            st["gn_sum"], st["gn_clip"], st["gn_n"] = 0.0, 0, 0
            print(f"{step:7d} {st['tokens'] / 1e9:6.3f}B ctx {ctx:4d} bs {st['batch_tokens'] // 1024:4d}k loss {loss.item():.3f}"
                  f" val {vl:.3f} gain {gain:.3f} B_noise {bn or 0:.0f} gn {rec['grad_norm']:.2f}/{rec['clip_frac']:.0%}"
                  f"  {m.active_params() / 1e6:.2f}M {len(m.order)}L"
                  f"  {st['sec'] / 60:.0f}min", flush=True)
            st["hist"] = (st["hist"] + [(step, vl, st["compute"])])[-5:]
            growing = st["tokens"] < decay_start  # no changes while the LR decays: new units would get no time

            # batch size follows the noise scale, in powers of two and only upward: the critical batch grows as the loss
            # falls (Kaplan et al. 2020), so a lower estimate is noise. Never while an event is being judged: a batch
            # change moves the loss curve and the bandit would credit it to the growth.
            if bn and not a.fixed_batch and not ctrl.pending and bn >= 2 * st["batch_tokens"]:
                target = 2 ** math.floor(math.log2(min(bn, bmax)))
                if target != st["batch_tokens"]:
                    ev({"event": "batch", "step": step, "tokens": st["tokens"], "from": st["batch_tokens"], "to": target,
                        "noise_scale": bn})
                    print(f"  >> batch {st['batch_tokens'] // 1024}k -> {target // 1024}k (noise scale {bn:.0f})", flush=True)
                    st["batch_tokens"] = target

            if ctrl.pending and st["tokens"] >= ctrl.pending["tokens"] + ctrl.pending["window"]:
                fb = ctrl.update(vl, st["compute"], ctx_gain=gain)
                decider.min_rel = ctrl.min_rel
                ev({"event": "feedback", "step": step, "tokens": st["tokens"], **fb})
                belief = " ".join(f"{k} {ctrl.mu[k]:+.2f}±{ctrl.prec[k] ** -0.5:.2f}" for k in GR.KINDS)
                print(f"  .. feedback {fb['kind']}: {'paid off' if fb['paid'] else 'did not pay off'}"
                      f" (y {fb.get('y', 0):+.2f}) -> {belief} frac {ctrl.frac:.3g} min_rel {ctrl.min_rel:.3g}"
                      f" ctx_gain {ctrl.ctx_gain:.3g}", flush=True)

            # context doubles while the last doubling still pays
            if growing and not a.fixed_ctx and not ctrl.pending and ctx < a.max_ctx and gain > ctrl.ctx_gain:
                st["ctx"] = ctx * 2
                m.log.append({"id": len(m.log), "kind": "context", "ctx": st["ctx"], "step": step, "tokens": st["tokens"],
                              "gain": gain})
                ev({"event": "context", "step": step, "tokens": st["tokens"], "ctx": st["ctx"], "gain": gain})
                ctrl.start("context", vl, st["compute"], 0.0)
                ctrl.pending.update(tokens=st["tokens"], window=window)
                decider.reset(); st["hist"] = []  # loss at a new length is not comparable
                print(f"--> context {st['ctx']} (gain from the last doubling {gain:.3f} > {ctrl.ctx_gain:.3f})", flush=True)

            if growing and not a.no_grow and not ctrl.pending:
                while True:  # TINY holds full-vocab logits for all its sequences: on OOM measure on fewer
                    try:
                        batches = [train.batch(a.tiny_seqs, ctx, rng, dev) for _ in range(2)]
                        width, depth, heads = GR.tiny_scores(m, batches)
                        break
                    except torch.OutOfMemoryError:
                        batches = None; torch.cuda.empty_cache()
                        assert a.tiny_seqs > 1, "OOM in TINY with a single sequence"
                        a.tiny_seqs //= 2
                        print(f"OOM in TINY: now {a.tiny_seqs} sequences per batch", flush=True)
                value = {k: GR.action_value(m, k, us, ctrl.frac) for k, us in
                         (("width", width), ("depth", depth), ("head", heads))}
                decision, pred = ctrl.choose(value, rng)
                staged = decision is not None and len(st["hist"]) >= 3 and pred > 0
                if staged:
                    decision = decision or "none"
                    # birth certificate: when, where, why (scores), and what the model got wrong at that moment
                    info = {"event": st["events"], "step": step, "tokens": st["tokens"], "val": round(vl, 4), "ctx": ctx,
                            "by_kind": by_kind, "trigger": "predicted gain",
                            "predicted_log_gain": pred, "value_per_param": value}
                    ids = []
                    if decision == "depth":
                        press = [u["score"] * (u["sig"] > 0) for u in depth]
                        ids = GR.grow(m, "depth", press, info, exact=True, like_neighbor=True)
                    elif decision == "width":  # every layer with a significant bottleneck and room grows
                        for p, u in enumerate(width):
                            if u["sig"] and m.blocks[m.order[p]].neurons < m.c.max_neurons:
                                press = [float(q == p) for q in range(len(width))]
                                ids += GR.grow(m, "width", press, info, exact=True, frac=ctrl.frac, head_rule=False)
                    elif decision == "head":  # one head in every layer with a significant head score and room
                        for p, u in enumerate(heads):
                            if u["sig"] and m.blocks[m.order[p]].heads < m.c.max_heads:
                                ids.append(m.add_head(p, **info, decision="head", pressure=u["score"]))
                    if ids:
                        ctrl.start(decision, vl, st["compute"], GR.Controller.expected_slope(st["hist"]))
                        ctrl.pending.update(tokens=st["tokens"], window=window)
                    ev({**info, "decision": decision, "units": ids, "hardest": hardest(L, X, Y, tok, kinds),
                        "ctrl": {k: v for k, v in ctrl.state().items() if k != "pending"},
                        "tiny": {"width": width, "depth": depth, "heads": heads}, "arch": m.arch(),
                        "active_params": m.active_params()})
                    st["events"] += 1
                    top = lambda us: f"{max(u['score'] for u in us):.2e}/sig{max(u['sig'] for u in us)}"
                    print(f"  ++ event #{info['event']} ({info['trigger']}, pred {pred:+.2f}) w={top(width)} d={top(depth)}"
                          f" h={top(heads)} -> {decision}:"
                          f" {len(ids)} units, {len(m.order)}L {m.active_params() / 1e6:.2f}M", flush=True)
        out_of_time = time.time() - t0 > a.hours * 3600
        if step % a.save_every == 0 or st["tokens"] >= a.tokens or out_of_time:
            st.update(sec=sec0 + time.time() - t0, dec_best=decider.best, dec_stale=decider.stale, ctrl=ctrl.state(),
                      gns=gns.state(), rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                      cuda_rng=torch.cuda.get_rng_state())
            save(ck_path, m, opt, st)
        if out_of_time:
            print(f"time limit reached at step {step}; continue with --resume", flush=True)
            return
    save(os.path.join(a.out, "final.pt"), m, opt, st)


if __name__ == "__main__":
    main()
