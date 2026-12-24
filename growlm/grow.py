"""When and where the model grows.

When: the current stage's eval loss stops improving (plateau).
What: a trial ("test drilling"): three copies train a few steps each with no growth, wider, or one layer deeper;
the best stage eval loss wins. (A width-vs-depth rule of thumb picked width forever: a 1-layer model can't copy
repeated words, which needs a second layer, but every small widening helped a little.)
Where: the layer with the highest GradMax pressure, the top singular value of (grad at block output)^T (MLP input),
i.e. how much a new neuron there could cut the loss at first order.
"""
import copy
import math

import torch
import torch.nn.functional as F


def pressure(m, x, y):
    """GradMax score per layer (forward order) on one batch."""
    probe = []
    with torch.autocast(x.device.type, torch.bfloat16, enabled=x.is_cuda):
        h = m.hidden(x, probe)
        sel = y != -100
        loss = F.cross_entropy(m.logits(h[sel]).float(), y[sel])
    grads = torch.autograd.grad(loss, [p[1] for p in probe])
    n = x.numel()
    return [torch.linalg.matrix_norm(g.flatten(0, 1).float().T @ p[0].flatten(0, 1).float(), ord=2).item() / n
            for p, g in zip(probe, grads)]


def _bottleneck(B, V, A=None, eps=1e-4, seed=0, shuffles=20, q=0.95):
    """TINY (Verbockhaven et al. 2024) for one MLP slot.
    B: (n, d) inputs of the new neurons, V: (n, d) desired output change (-grad at block output),
    A: (n, k) activations of existing neurons, whose best output-weight update is projected out first.
    Returns singular values lambda (neuron k cuts the bottleneck by lambda_k^2) and a noise floor: the q-quantile of the
    top lambda over `shuffles` shufflings of V's rows against B, i.e. what pure chance gives (p < 1-q per slot).
    One shuffle was too weak: its top lambda is itself noisy, so most slots showed a "significant" direction."""
    B, V = B.double(), V.double()
    n = B.size(0)
    if A is not None and A.size(1):
        A = A.double()
        V = V - A @ torch.linalg.lstsq(A, V).solution  # what retraining the existing W_down can already fix
    S = B.T @ B / n
    w, Q = torch.linalg.eigh(S + eps * S.diagonal().mean() * torch.eye(S.size(0), dtype=S.dtype, device=S.device))
    S_isqrt = Q @ torch.diag(w.clamp_min(1e-12).rsqrt()) @ Q.T
    sv = lambda M: torch.linalg.eigvalsh(M.mT @ M).flip(-1).clamp_min(0).sqrt()  # singular values, descending
    lam = sv(S_isqrt @ (B.T @ V) / n)
    # shuffles in fp32, batched: fp64 SVDs on a 3090 cost ~0.3 s each (6.5 of 7.7 s per call at d=512)
    gen = torch.Generator().manual_seed(seed)
    Bf, Vf, Sf = B.float(), V.float(), S_isqrt.float()
    Ms = torch.stack([Sf @ (Bf.T @ Vf[torch.randperm(n, generator=gen).to(V.device)]) / n for _ in range(shuffles)])
    tops = sv(Ms)[:, 0].double()
    return lam, torch.quantile(tops, q)


def tiny_scores(m, batches, group=None):
    """Per layer: TINY width score (projected bottleneck of its MLP); per gap above a layer: depth score of an empty
    new layer there (no existing neurons to project out); per layer: head score. A new head's q,k start random and
    small, so its attention is ~uniform over the past: first-order it can add W_o W_v (causal mean of the attention
    input). Head score = TINY with that causal mean as input and the gradient after attention as target, minus what the
    existing heads' wo could already fix. So it asks: does the loss want information *from other positions* that the
    layer's heads don't deliver yet? Score = cut of the first group of new neurons, sum of lambda^2
    over the top `group`; sig = how many lambdas clear the shuffle noise floor on *every* batch (independent batches
    must agree, so one lucky batch can't trigger growth); score/lam1/null are averaged over batches.
    TINY assumes new neurons are linear near zero; SwiGLU is quadratic there, so this scores the missing *linear*
    direction and new neurons still get random input weights (shortcut: use the TINY directions as init if the score
    proves useful).
    Shortcut: the head score only sees what a uniform-attention head could add; sharp patterns (e.g. induction heads)
    show up only through their first-order uniform part."""
    group = group or m.c.group
    runs = [_tiny_one(m, x, y, group) for x, y in batches]
    merge = lambda us: {"score": sum(u["score"] for u in us) / len(us), "sig": min(u["sig"] for u in us),
                        "lam1": sum(u["lam1"] for u in us) / len(us), "null": sum(u["null"] for u in us) / len(us)}
    return tuple([merge([r[k][p] for r in runs]) for p in range(len(runs[0][k]))] for k in (0, 1, 2))


def _tiny_one(m, x, y, group):
    probe = []
    with torch.autocast(x.device.type, torch.bfloat16, enabled=x.is_cuda):
        h = m.hidden(x, probe)
        sel = y != -100
        loss = F.cross_entropy(m.logits(h[sel]).float(), y[sel])
    outs = [p[1] for p in probe] + [p[3] for p in probe]
    grads = torch.autograd.grad(loss, outs)
    L = len(probe)
    T = x.size(1)
    cos, sin = m.cos[:T], m.sin[:T]
    keep = torch.ones(x.shape, dtype=torch.bool, device=x.device)
    keep[:, 1:] = x[:, 1:] != 0  # drop right padding (EOS id 0 repeated); the first EOS stays via y
    keep |= sel
    width, depth, heads = [], [], []
    stat = lambda lam, null: {"score": (lam[:group] ** 2).sum().item(), "sig": int((lam > null).sum()),
                              "lam1": lam[0].item(), "null": null.item()}
    with torch.no_grad():
        for pos, ((hin, out, h1, mid), g, gm) in enumerate(zip(probe, grads[:L], grads[L:])):
            blk = m.blocks[m.order[pos]]
            B, V = hin[keep].float(), -g[keep].float()
            n_act = blk.neurons
            A = None
            if n_act:
                A = (F.silu(B @ blk.w_gate[:n_act].T.float()) * (B @ blk.w_up[:n_act].T.float()))
            lam, null = _bottleneck(B, V, A)
            width.append({"score": (lam[:group] ** 2).sum().item(), "sig": int((lam > null).sum()),
                          "lam1": lam[0].item(), "null": null.item()})
            Bd = F.rms_norm(out[keep].float(), (out.size(-1),))  # a new layer's MLP input (norm weight 1)
            lam, null = _bottleneck(Bd, V)
            depth.append({"score": (lam[:group] ** 2).sum().item(), "sig": int((lam > null).sum()),
                          "lam1": lam[0].item(), "null": null.item()})
            h1 = h1.float()
            cm = h1.cumsum(1) / torch.arange(1, T + 1, device=h1.device, dtype=h1.dtype)[None, :, None]
            Ah = blk.attn_heads(h1, cos, sin)[keep].float() if blk.heads else None
            lam, null = _bottleneck(cm[keep], -gm[keep].float(), Ah)
            D = m.c.head_dim  # a head writes a head_dim subspace: its score sums that many directions
            heads.append({**stat(lam, null), "score": (lam[:D] ** 2).sum().item()})
    return width, depth, heads


def tiny_decide(width, depth, kappa=3.0, heads=None, kappa_head=1.0):
    """'none' if no layer has a significant direction; 'depth' if the best new-layer score beats the best width score
    by kappa (SENN adds a layer at ~3x its width threshold); 'head' if the best head score beats the best width score by
    kappa_head; else 'width'. Returns (decision, position, sig)."""
    best = lambda us: max(range(len(us)), key=lambda p: us[p]["score"] if us[p]["sig"] else -1)
    wp, dp = best(width), best(depth)
    hp = best(heads) if heads else None
    w = width[wp]["score"] if width[wp]["sig"] else 0.0
    if not width[wp]["sig"] and not depth[dp]["sig"] and not (heads and heads[hp]["sig"]):
        return "none", None, 0
    if depth[dp]["sig"] and depth[dp]["score"] > kappa * w:
        return "depth", dp, 0
    if heads and heads[hp]["sig"] and heads[hp]["score"] > kappa_head * w:
        return "head", hp, heads[hp]["sig"]
    return "width", wp, width[wp]["sig"]


class Decider:
    """Says *when* to grow: the stage eval loss has not improved by `min_rel` for `patience` evals."""

    def __init__(self, patience=2, min_rel=0.01, warmup=500):
        self.patience, self.min_rel, self.warmup = patience, min_rel, warmup
        self.reset()

    def reset(self):  # new curriculum stage
        self.best, self.stale = math.inf, 0

    def update(self, step, loss):
        if loss < self.best * (1 - self.min_rel):
            self.best, self.stale = loss, 0
        else:
            self.stale += 1
        if step < self.warmup or self.stale < self.patience:
            return False
        self.stale = 0
        return True


DECISIONS = ("none", "width", "depth")


def branch(m, opt, make_opt, decision, press, batches):
    """A copy of `m` (and its optimizer) after growing (`decision`) and training on `batches`; None if impossible.
    The copy continues from `opt`'s state: a fresh optimizer jolts the trained net, and then "none" always won."""
    t = copy.deepcopy(m)
    if decision != "none" and not grow(t, decision, press, {}, exact=True):
        return None
    opt_t = make_opt(t)
    opt_t.load_state_dict(copy.deepcopy(opt.state_dict()))  # deepcopy: load may share tensors with the original
    for x, y in batches:
        with torch.autocast(x.device.type, torch.bfloat16, enabled=x.is_cuda):
            sel = y != -100
            loss = F.cross_entropy(t.logits(t.hidden(x)[sel]).float(), y[sel])
        opt_t.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(t.parameters(), 1.0)
        opt_t.step()
    return t, opt_t


def trial(m, opt, make_opt, decision, press, batches, score):
    """Stage loss after one branch (greedy, one step ahead)."""
    b = branch(m, opt, make_opt, decision, press, batches)
    return math.inf if b is None else score(b[0])


def lookahead(m, opt, make_opt, press_of, batches_per_level, score, beam=2, margin=0.0):
    """Look len(batches_per_level) growth steps ahead; keep the `beam` best branches per level.
    Returns (first decision, value per first decision, all scored paths). A first decision's value is the best score
    reachable through it, so a step that costs now but enables a better next step can still win.
    margin: growing must beat "none" by this relative amount, so noise (0.342 vs 0.343) doesn't trigger growth."""
    frontier, paths = [((), m, opt)], []
    for level, batches in enumerate(batches_per_level):
        scored = []
        for path, pm, popt in frontier:
            press = press_of(pm)
            for d in DECISIONS:
                b = branch(pm, popt, make_opt, d, press, batches)
                if b is not None:
                    s = score(b[0])
                    paths.append({"path": list(path + (d,)), "score": round(s, 4)})
                    scored.append((s, path + (d,), *b))
        scored.sort(key=lambda r: r[0])
        frontier = [(p, t, o) for _, p, t, o in scored[:beam]] if level + 1 < len(batches_per_level) else []
    value = {}
    for p in paths:
        value[p["path"][0]] = min(value.get(p["path"][0], math.inf), p["score"])
    best = min(value, key=value.get)
    if best != "none" and value.get("none", math.inf) - value[best] < margin * value.get("none", math.inf):
        best = "none"
    return best, value, paths


def grow(m, decision, press, info, neurons_per_head=128, min_groups=4, exact=False, groups=None, frac=0.25,
         like_neighbor=False, head_rule=True):
    """Apply one growth event; every new unit gets a birth certificate carrying `info`. Returns the new unit ids.
    exact=True: do exactly `decision` or nothing (no fallback), so trials compare what they claim to.
    press: per-layer score, the argmax picks the layer (width) or the gap above it (depth).
    groups: neuron groups for width (default: +frac of the layer, at least min_groups).
    like_neighbor: a new layer starts as wide as the layer below it (still the identity: zero output weights), so a
    deeper model need not regrow its width from 4 groups over many events."""
    c, ids = m.c, []
    order = list(range(len(m.order)))
    room = [p for p in order if m.blocks[m.order[p]].neurons < c.max_neurons]
    if decision == "width" and not room:
        decision = None if exact else "depth"
    if decision == "depth" and len(m.order) >= c.max_layers:
        decision = "width" if room and not exact else None
    if decision is None:
        return ids
    if decision == "depth":
        at = max(order, key=lambda p: press[p]) + 1  # right above the layer under most pressure
        info = {**info, "decision": "depth", "pressure": press[at - 1]}
        below = m.blocks[m.order[at - 1]]
        n_heads = below.heads if like_neighbor else 1
        n_groups = max(min_groups, below.neurons // c.group) if like_neighbor else min_groups
        ids.append(m.add_layer(at, **info))
        ids += [m.add_head(at, **info) for _ in range(max(1, n_heads))]
        ids += [m.add_neurons(at, **info) for _ in range(n_groups)]
        return ids
    pos = max(room, key=lambda p: press[p])
    b = m.blocks[m.order[pos]]
    info = {**info, "decision": "width", "pressure": press[pos]}
    groups = groups or max(min_groups, int(b.neurons * frac) // c.group)
    groups = min(groups, (c.max_neurons - b.neurons) // c.group)
    ids += [m.add_neurons(pos, **info) for _ in range(groups)]
    if head_rule and b.heads * neurons_per_head < b.neurons and b.heads < c.max_heads:
        # shortcut: heads follow a fixed neurons-per-head ratio, not their own pressure; measure head pressure later
        ids.append(m.add_head(pos, **info))
    return ids


KINDS = ("width", "depth", "head")


def action_value(m, kind, units, frac, min_groups=4):
    """First-order gain per added param of the growth action as pretrain applies it. `units`: that kind's TINY scores
    per layer (depth: per gap). Priced by what the action really adds: a depth event copies the layer below (hundreds
    of neurons and its heads), not the `group` neurons its score is about; pricing it per group made depth look ~50x
    cheaper than it is, and the run kept adding layers that did not pay."""
    c, d, D, g = m.c, m.c.d_model, m.c.head_dim, m.c.group
    blocks = [m.blocks[i] for i in m.order]
    gain = cost = 0.0
    if kind == "depth":
        sig = [p for p, u in enumerate(units) if u["sig"]]
        if sig and len(m.order) < c.max_layers:
            p = max(sig, key=lambda q: units[q]["score"])
            b = blocks[p]
            gain = units[p]["score"]
            cost = max(min_groups, b.neurons // g) * g * 3 * d + max(1, b.heads) * 4 * D * d
    else:
        for u, b in zip(units, blocks):
            if not u["sig"]:
                continue
            if kind == "width" and b.neurons < c.max_neurons:
                n = min(max(min_groups, int(b.neurons * frac) // g), (c.max_neurons - b.neurons) // g) * g
                gain, cost = gain + u["score"], cost + n * 3 * d
            elif kind == "head" and b.heads < c.max_heads:
                gain, cost = gain + u["score"], cost + 4 * D * d
    return gain / cost if cost else 0.0


class Controller:
    """Decides *when*, *which kind* and *how much* to grow from measured outcomes, instead of fixed thresholds.

    Outcome of an event: val-loss drop per compute in the window after it vs. what the trend predicts without growth
    (LM loss always decelerates, so "slower than before" alone would make every event look bad; seen in an A/B run).
    y = log(slope_after / expected): > 0 growth sped up learning per FLOP.

    Which kind: Thompson sampling (Thompson 1933), a contextual bandit. Per kind a Gaussian belief theta_k over y;
    predicted log gain of kind k now = theta_k (sampled) + log(TINY score per param of k / best kind's). TINY says where
    the loss wants capacity right now, the bandit learns how far each kind's first-order promise holds. A greedy rule
    with fixed thresholds (the previous version) never tried depth, so it never learned that depth pays: untried
    kinds keep a wide belief here and get sampled. Beliefs are discounted toward the prior, as the best kind changes
    while the model grows.

    When: like Staged Training (Shen et al. 2022) grow as soon as the predicted slope with growth beats the slope
    without, i.e. the sampled best predicted log gain > 0; there the larger model's slope comes from a scaling law,
    here from the measured outcomes. No plateau fallback: it forced growth even when every kind was predicted to hurt
    (its adapted min_rel reached 13-20%, so nearly every eval counted as a plateau). min_rel is still tuned and logged
    but no longer triggers anything.

    How much (width): frac x1.5 if a width step paid, x0.5 if not, like a step-size control.
    shortcut: one noisy window per event; the bandit averages over events, frac reacts to each."""

    def __init__(self, frac=0.5, min_rel=0.01, ctx_gain=0.01, prior_sd=1.0, noise_sd=1.0, discount=0.8,
                 frac_range=(0.125, 2.0), min_rel_range=(0.002, 0.2), ctx_gain_range=(0.002, 0.2)):
        self.frac, self.min_rel, self.ctx_gain = frac, min_rel, ctx_gain
        self.prior_prec, self.noise_prec, self.discount = prior_sd ** -2, noise_sd ** -2, discount
        self.mu = {k: 0.0 for k in KINDS}
        self.prec = {k: self.prior_prec for k in KINDS}
        self.frac_range, self.min_rel_range, self.ctx_gain_range = frac_range, min_rel_range, ctx_gain_range
        self.pending = None

    def start(self, kind, val, compute, expected):
        self.pending = {"kind": kind, "val": val, "compute": compute, "expected": expected}

    @staticmethod
    def expected_slope(hist):
        """hist: [(step, val, compute), ...] of recent evals, oldest first (5 evals = two windows of 2)."""
        slope = lambda a, b: (a[1] - b[1]) / max(b[2] - a[2], 1.0)
        s2 = slope(hist[-3], hist[-1]) if len(hist) >= 3 else slope(hist[0], hist[-1]) if len(hist) > 1 else 0.0
        if len(hist) < 5:
            return s2
        s1 = slope(hist[-5], hist[-3])
        return s2 * min(max(s2 / s1, 0.0), 1.0) if s1 > 0 else s2

    def choose(self, value, rng):
        """value: kind -> TINY score per param (0 = nothing significant). Returns (kind or None, predicted log gain)."""
        cand = [k for k in KINDS if value.get(k, 0) > 0]
        if not cand:
            return None, -math.inf
        top = max(value[k] for k in cand)
        pred = {k: rng.normal(self.mu[k], self.prec[k] ** -0.5) + math.log(value[k] / top) for k in cand}
        best = max(cand, key=pred.get)
        return best, pred[best]

    def update(self, val, compute, ctx_gain=None):
        """Call at the eval that closes the window after an event; returns what changed (for the log).
        For a context extension, `ctx_gain` is the measured use of the new positions (see pretrain.ctx_gain): it paid
        off if the model now gains at least half the threshold from them; then extend earlier next time."""
        p, self.pending = self.pending, None
        clip = lambda v, r: min(max(v, r[0]), r[1])
        if p["kind"] == "context":
            paid = ctx_gain > self.ctx_gain / 2
            self.ctx_gain = clip(self.ctx_gain * (2 / 3 if paid else 1.5), self.ctx_gain_range)
            return {"kind": "context", "paid": paid, "gain": ctx_gain, "ctx_gain": self.ctx_gain}
        slope_after = (p["val"] - val) / max(compute - p["compute"], 1.0)
        e = p["expected"]
        if e > 0:
            y = clip(math.log(max(slope_after, 0.1 * e) / e), (-2.3, 2.3))  # floor: a loss rise counts as 10x worse
        else:  # trend says no progress: any drop is a gain
            y = 1.0 if slope_after > max(e, 0.0) else -1.0
        paid = y > 0
        for k in KINDS:  # forget toward the prior: the best kind drifts as the model grows
            self.prec[k] = self.prior_prec + self.discount * (self.prec[k] - self.prior_prec)
        k = p["kind"]
        self.mu[k] = (self.mu[k] * self.prec[k] + y * self.noise_prec) / (self.prec[k] + self.noise_prec)
        self.prec[k] += self.noise_prec
        if k == "width":
            self.frac = clip(self.frac * (1.5 if paid else 0.5), self.frac_range)
        self.min_rel = clip(self.min_rel * (1.5 if paid else 2 / 3), self.min_rel_range)
        return {"kind": k, "paid": paid, "y": y, "expected": e, "slope_after": slope_after, "frac": self.frac,
                "min_rel": self.min_rel, "mu": dict(self.mu), "sd": {q: v ** -0.5 for q, v in self.prec.items()}}

    def state(self):
        return {"frac": self.frac, "min_rel": self.min_rel, "ctx_gain": self.ctx_gain, "mu": dict(self.mu),
                "prec": dict(self.prec), "pending": self.pending}

    def load(self, s):
        for k, v in s.items():
            setattr(self, k, v)
