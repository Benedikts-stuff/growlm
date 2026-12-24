import math

import torch
import torch.nn.functional as F

from growlm.grow import Decider, grow, lookahead, pressure, trial
from growlm import grow as GR
from tests.test_model import tiny


def test_decider_plateau():
    d = Decider(patience=2, min_rel=0.01, warmup=0)
    assert [d.update(s, l) for s, l in enumerate([5, 4, 3])] == [False] * 3   # improving
    assert [d.update(3, 3.0), d.update(4, 3.0)] == [False, True]             # plateau
    assert [d.update(5, 2.99), d.update(6, 3.0)] == [False, True]            # <1% better is still a plateau
    assert [d.update(7, 2.0), d.update(8, 2.0)] == [False, False]


def test_decider_warmup_and_reset():
    d = Decider(patience=1, warmup=100)
    assert not d.update(10, 1.0) and not d.update(20, 1.0)  # inside warmup
    d.reset()
    assert d.best == float("inf")


def test_trial_scores_without_touching_model():
    m, x = tiny()
    y = x.clone(); y[:, :8] = -100
    with torch.no_grad():
        y0 = m(x)
    press = pressure(m, x, y)
    score = lambda t: F.cross_entropy(t(x).flatten(0, 1), y.flatten(), ignore_index=-100).item()
    make = lambda t: torch.optim.AdamW(t.parameters(), lr=1e-2)
    opt = make(m)
    s = {d: trial(m, opt, make, d, press, [(x, y)] * 3, score) for d in ("none", "width", "depth")}
    assert all(math.isfinite(v) for v in s.values())
    with torch.no_grad():
        assert torch.equal(y0, m(x)) and len(m.order) == 1
    assert opt.state == {}  # original optimizer untouched


def test_pressure_and_growth_keep_function():
    m, x = tiny()
    y = x.clone(); y[:, :8] = -100
    m.add_layer(1)  # empty layer must still get a pressure value
    press = pressure(m, x, y)
    assert len(press) == 2 and all(p > 0 for p in press)
    with torch.no_grad():
        y0 = m(x)
    ids = grow(m, "width", press, {"event": 0, "step": 7})
    ids += grow(m, "depth", press, {"event": 1, "step": 8})
    with torch.no_grad():
        assert torch.allclose(y0, m(x), atol=1e-6)
    assert len(m.order) == 3
    assert {m.log[i]["event"] for i in ids} == {0, 1}
    assert all(m.log[i]["decision"] in ("width", "depth") and "pressure" in m.log[i] for i in ids)


def test_growth_respects_caps():
    m, _ = tiny()  # caps: 4 layers, 64 neurons, 4 heads
    for e in range(40):
        grow(m, "depth" if e % 3 == 0 else "width", [1.0] * len(m.order), {"event": e})
    assert len(m.order) <= 4
    assert all(l["neurons"] <= 64 and l["heads"] <= 4 for l in m.arch())
    assert grow(m, "width", [1.0] * len(m.order), {}) == []  # everything full: no-op



def test_lookahead_two_levels():
    m, x = tiny()
    y = x.clone(); y[:, :8] = -100
    make = lambda t: torch.optim.AdamW(t.parameters(), lr=1e-2)
    score = lambda t: F.cross_entropy(t(x).flatten(0, 1), y.flatten(), ignore_index=-100).item()
    best, value, paths = lookahead(m, make(m), make, lambda t: pressure(t, x, y), [[(x, y)] * 2] * 2, score, beam=2)
    assert best in value and set(value) == {"none", "width", "depth"}
    assert len([p for p in paths if len(p["path"]) == 1]) == 3
    assert len([p for p in paths if len(p["path"]) == 2]) == 6        # beam 2 x 3 decisions
    assert value[best] == min(p["score"] for p in paths)
    assert len(m.order) == 1                                          # original untouched
    best_m, *_ = lookahead(m, make(m), make, lambda t: pressure(t, x, y), [[(x, y)] * 2], score, margin=10.0)
    assert best_m == "none"                                           # huge margin: never grow


def test_bottleneck_finds_signal_not_noise():
    g = torch.Generator().manual_seed(0)
    B = torch.randn(2000, 16, generator=g)
    lam, null = GR._bottleneck(B, B @ torch.randn(16, 16, generator=g) * 0.1)
    assert lam[0] > 5 * null
    lam, null = GR._bottleneck(B, torch.randn(2000, 16, generator=g))
    assert lam[0] < 2 * null
    # what the existing neurons' output weights can already fix is not a bottleneck
    A = torch.randn(2000, 4, generator=g)
    lam, null = GR._bottleneck(B, A @ torch.randn(4, 16, generator=g), A)
    assert lam[0] < 1e-6


def test_tiny_scores_and_grow():
    m, x = tiny()
    m.add_layer(1); m.add_head(1); m.add_neurons(1)
    y = torch.randint(0, m.c.vocab, x.shape)
    width, depth, heads = GR.tiny_scores(m, [(x, y), (x.flip(0), y.flip(0))])
    assert len(heads) == 2 and all(u["score"] >= 0 for u in heads)
    assert len(width) == len(depth) == 2 and all(u["score"] >= 0 for u in width + depth)
    decision, pos, groups = GR.tiny_decide(width, depth)
    assert decision in GR.DECISIONS
    before = m(x).detach()
    press = [u["score"] for u in (depth if decision == "depth" else width)]
    if decision != "none":
        GR.grow(m, decision, press, {}, exact=True, groups=groups or None)
    assert torch.allclose(m(x), before, atol=1e-5)


def test_depth_like_neighbor_and_frac():
    m, x = tiny()
    for _ in range(3):
        m.add_neurons(0)
    before = m(x).detach()
    below = m.blocks[m.order[0]]
    grow(m, "depth", [1.0], {}, exact=True, like_neighbor=True, min_groups=1)
    new = m.blocks[m.order[1]]
    assert (new.heads, new.neurons) == (below.heads, below.neurons)
    n = below.neurons
    grow(m, "width", [1.0, 0.0], {}, exact=True, frac=0.5, min_groups=1)
    assert below.neurons == n + (n // 2) // 8 * 8  # whole groups of 8
    assert torch.allclose(m(x), before, atol=1e-5)


def test_controller_adapts():
    c = GR.Controller(frac=0.5)
    c.start("width", val=3.0, compute=100.0, expected=1e-3)
    out = c.update(val=2.5, compute=200.0)  # 5e-3 per compute > 1e-3: paid off
    assert out["paid"] and c.frac == 0.75 and c.pending is None and c.mu["width"] > 0
    c.start("width", val=2.5, compute=200.0, expected=1e-3)
    c.update(val=2.5, compute=300.0)  # no improvement
    assert c.frac == 0.375
    for _ in range(20):
        c.start("width", val=2.0, compute=0.0, expected=1.0); c.update(val=2.0, compute=1.0)
    assert c.frac == 0.125 and c.min_rel == 0.002  # stays in range
    assert c.mu["width"] < -1.5 and c.prec["width"] > c.prec["depth"]  # learned: width doesn't pay; depth untried


def test_bandit_explores_untried_and_follows_evidence():
    import numpy as np
    rng = np.random.default_rng(0)
    c = GR.Controller()
    value = {"width": 1.0, "depth": 0.5, "head": 0.0}  # TINY prefers width, head not significant
    picks = [c.choose(value, rng)[0] for _ in range(400)]
    assert "head" not in picks and 0.1 < picks.count("depth") / 400 < 0.5  # explores depth, mostly width
    for _ in range(6):  # depth keeps paying 3x over trend, width doesn't
        c.start("depth", 3.0, 0.0, 1.0); c.update(3.0 - 3.0, 1.0)
        c.start("width", 3.0, 0.0, 1.0); c.update(3.0 - 0.3, 1.0)
    picks = [c.choose(value, rng)[0] for _ in range(400)]
    assert picks.count("depth") / 400 > 0.9
    assert c.choose({"width": 0.0}, rng) == (None, -math.inf)


def test_expected_slope_continues_deceleration():
    hist = [(0, 5.0, 0.0), (1, 4.0, 1.0), (2, 3.5, 2.0), (3, 3.25, 3.0), (4, 3.125, 4.0)]
    # slopes per window of 2 evals: 0.75 then 0.1875 -> ratio 0.25 -> expected 0.046875
    assert abs(GR.Controller.expected_slope(hist) - 0.046875) < 1e-9


def test_action_value_prices_real_cost():
    m, x = tiny()
    m.blocks[m.order[0]].neurons = 640
    u = [{"score": 1.0, "sig": 1}]
    d, D = m.c.d_model, m.c.head_dim
    assert GR.action_value(m, "head", u, 0.5) == 1.0 / (4 * D * d)
    depth = GR.action_value(m, "depth", [{"score": 1.0, "sig": 1}], 0.5)
    b = m.blocks[m.order[0]]
    assert depth == 1.0 / (640 * 3 * d + max(1, b.heads) * 4 * D * d)  # copies the whole layer below
    assert GR.action_value(m, "width", [{"score": 1.0, "sig": 0}], 0.5) == 0.0
