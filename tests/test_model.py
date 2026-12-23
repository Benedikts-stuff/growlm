import torch
import torch.nn.functional as F

from growlm.model import Config, GrowLM


def tiny():
    torch.manual_seed(0)
    c = Config(vocab=101, d_model=32, head_dim=8, max_layers=4, max_heads=4, max_neurons=64, ctx=16)
    m = GrowLM.seed(c, step=0)
    x = torch.randint(0, c.vocab, (4, 16))
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    for _ in range(20):  # make existing weights non-trivial before growing
        loss = F.cross_entropy(m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    return m, x


def test_growth_preserves_output():
    m, x = tiny()
    with torch.no_grad():
        y0 = m(x)
    m.add_neurons(0); m.add_head(0)
    m.add_layer(1); m.add_neurons(1); m.add_head(1)
    m.add_layer(0); m.add_neurons(0)  # insert below everything
    with torch.no_grad():
        y1 = m(x)
    assert torch.allclose(y0, y1, atol=1e-6), (y0 - y1).abs().max()
    assert [l["heads"] for l in m.arch()] == [0, 2, 1]
    assert [l["neurons"] for l in m.arch()] == [8, 24, 8]


def test_new_units_can_learn():
    m, x = tiny()
    m.add_neurons(0); m.add_head(0)
    loss = F.cross_entropy(m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
    loss.backward()
    b = m.blocks[m.order[0]]
    assert b.w_down.grad[:, 16:24].abs().sum() > 0   # newest neuron group
    assert b.wo.grad[:, 8:16].abs().sum() > 0        # newest head
    assert b.w_down.grad[:, 24:].abs().sum() == 0    # unborn slots stay untouched


def test_birth_log():
    m, _ = tiny()
    m.add_layer(1, step=5, stage="copy")
    u = m.add_neurons(1, step=6, stage="copy")
    assert [e["id"] for e in m.log] == list(range(len(m.log)))
    assert m.log[u] == {"id": u, "kind": "neurons", "layer": 1, "pos": 1, "slot": 0, "step": 6, "stage": "copy"}
    assert m.slots[(1, "neurons")] == [u]
    # emb+norm 3264, layer 0 (1 head, 16 neurons) 2624, layer 1 (8 neurons) 832
    assert m.active_params() == 6720


def test_save_load_roundtrip(tmp_path):
    m, x = tiny()
    m.add_layer(1); m.add_neurons(1)
    p = tmp_path / "m.pt"
    torch.save({"model": m.state_dict(), "arch": m.arch(), "order": m.order, "births": m.log,
                "config": vars(m.c)}, p)
    m2 = GrowLM.load(p)
    with torch.no_grad():
        assert torch.equal(m(x), m2(x))
    assert m2.arch() == m.arch() and m2.log == m.log


if __name__ == "__main__":
    for f in (test_growth_preserves_output, test_new_units_can_learn, test_birth_log):
        f(); print("ok", f.__name__)


def test_active_snapshot_roundtrip():
    m, x = tiny()
    m.add_layer(1); m.add_head(1); m.add_neurons(1)
    m2 = GrowLM.from_active(m.active_state(dtype=torch.float32))
    assert m2.arch() == m.arch() and m2.log == m.log
    assert torch.allclose(m2(x), m(x), atol=1e-6)
    m3 = GrowLM.from_active(m.active_state())  # bf16: close, not equal
    assert (m3(x) - m(x)).abs().max() < 0.05
