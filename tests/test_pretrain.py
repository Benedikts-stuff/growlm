import numpy as np
import torch

from growlm.bench import first_line
from growlm.model import GrowLM
from growlm.pretrain import NoiseScale, Windows, ctx_gain, depth_lr, lr_scale, make_opt, save
from tests.test_model import tiny


def test_windows_shift(tmp_path):
    p = tmp_path / "t.bin"
    np.arange(1000, dtype=np.uint16).tofile(p)
    x, y = Windows(str(p)).batch(4, 16, np.random.default_rng(0), "cpu")
    assert x.shape == y.shape == (4, 16)
    assert torch.equal(y, x + 1) and int(y.max()) < 1000


def test_ctx_gain():
    flat = torch.full((512,), 3.0)
    assert abs(ctx_gain(flat)) < 1e-6  # context beyond ctx/4 doesn't help
    curve = torch.cat([torch.full((256,), 3.0), torch.full((256,), 2.7)])
    assert ctx_gain(curve) > 0.05  # the last doubling still pays


def test_noise_scale_recovers_known_value():
    # E|g_B|^2 = |G|^2 + tr(Sigma)/B with |G|^2 = 1, tr(Sigma) = 4000 -> B_noise = 4000
    ns = NoiseScale(beta=0.9)
    rng = np.random.default_rng(0)
    for _ in range(500):
        bs, bb = 1000, 4000
        gs2 = 1 + 4000 / bs + rng.normal(0, 0.5)
        gb2 = 1 + 4000 / bb + rng.normal(0, 0.2)
        ns.add(gs2, bs, gb2, bb)
    assert 3000 < ns.value() < 5000


def test_head_growth_keeps_output():
    m, x = tiny()
    before = m(x).detach()
    m.add_head(0)
    assert torch.allclose(m(x), before, atol=1e-5)


def test_first_line():
    assert first_line("\n    return x") is None          # line not finished yet
    assert first_line("\n\n    return x\n") == "return x"  # blank lines are skipped, like RepoBench's gold
    assert first_line("") is None


def test_checkpoint_roundtrip(tmp_path):
    m, x = tiny()
    m.add_layer(1); m.add_head(1); m.add_neurons(1)
    path = str(tmp_path / "last.pt")
    save(path, m, make_opt(m, 1e-3), {"step": 3})
    m2 = GrowLM.load(path)
    assert m2.arch() == m.arch() and m2.log == m.log
    assert torch.allclose(m2(x), m(x))


def test_opt_groups_and_lr_scale():
    m, _ = tiny()  # max_neurons=64, max_heads=4
    opt = make_opt(m, 1e-3)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert sorted(ids) == sorted(id(p) for p in m.parameters())  # every param exactly once
    lid = m.order[0]
    n = m.blocks[lid].neurons
    assert lr_scale(m, f"down{lid}", ref_neurons=n // 2) == 0.5
    assert lr_scale(m, f"down{lid}", ref_neurons=n) == 1.0
    assert lr_scale(m, "down3") == 1.0  # inactive layer
    assert lr_scale(m, "base") == 1.0


def test_hardest_and_kinds():
    from growlm.data import load_tokenizer
    from growlm.pretrain import KINDS, hardest, loss_by_kind, token_kinds
    tok = load_tokenizer()
    kinds = token_kinds(tok)
    ids = tok.encode("def f(x):\n    return x + 42\n" * 8).ids
    X = torch.tensor([ids[:-1]]); Y = torch.tensor([ids[1:]])
    L = torch.zeros(Y.shape); L[0, 70] = 9.0
    rows = hardest(L, X, Y, tok, kinds, n=1, skip=64)
    assert rows[0]["loss"] == 9.0 and rows[0]["target"] == tok.decode([ids[71]])
    assert rows[0]["context"].endswith(tok.decode(ids[60:71])[-5:])
    by = loss_by_kind(L, Y, kinds)
    assert set(by) <= set(KINDS) and "keyword" in by


def test_depth_lr_matches_sweep():
    assert depth_lr(1.5e-3, 16) == 1.5e-3
    assert abs(depth_lr(1.5e-3, 8) - 1.98e-3) < 1e-5  # sweep optimum at 8 layers: 2e-3
    assert depth_lr(1.5e-3, 1) == 2e-3  # capped for shallow models
    assert 1.2e-3 < depth_lr(1.5e-3, 24) < 1.4e-3
