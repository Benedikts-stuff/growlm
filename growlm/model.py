"""A decoder-only transformer whose MLP neurons, attention heads and layers can grow during training.

Weights are allocated at max size; forward only touches the active slice, so a small model trains at small cost.
New units start with zero output weights, so growing never changes the model's output at the moment of birth.
Every grown unit gets a birth certificate in `model.log`.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 49152      # StarCoder tokenizer
    d_model: int = 512      # fixed width; only heads/neurons/layers grow
    head_dim: int = 64
    max_layers: int = 12
    max_heads: int = 8
    max_neurons: int = 2048  # SwiGLU hidden units per layer
    group: int = 8           # neurons per growth unit
    ctx: int = 512
    init_std: float = 0.02


def rms(x, w):
    return F.rms_norm(x, (x.size(-1),), w, 1e-6)


def rope(x, cos, sin):
    h = x.size(-1) // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        HD, d, N = c.max_heads * c.head_dim, c.d_model, c.max_neurons
        self.n1 = nn.Parameter(torch.ones(d))
        self.n2 = nn.Parameter(torch.ones(d))
        self.qkv = nn.Parameter(torch.zeros(3, HD, d))
        self.wo = nn.Parameter(torch.zeros(d, HD))
        self.w_gate = nn.Parameter(torch.zeros(N, d))
        self.w_up = nn.Parameter(torch.zeros(N, d))
        self.w_down = nn.Parameter(torch.zeros(d, N))
        self.heads = 0    # active counts; a block with 0/0 is exactly the identity
        self.neurons = 0

    def attn_heads(self, h1, cos, sin):
        """Per-head attention outputs before wo, (B, T, heads*head_dim)."""
        B, T, _ = h1.shape
        k, D = self.heads * self.c.head_dim, self.c.head_dim
        q, kk, v = (F.linear(h1, self.qkv[i, :k]).view(B, T, self.heads, D).transpose(1, 2) for i in range(3))
        a = F.scaled_dot_product_attention(rope(q, cos, sin), rope(kk, cos, sin), v, is_causal=True)
        return a.transpose(1, 2).reshape(B, T, k)

    def forward(self, x, cos, sin, probe=None):
        h1 = rms(x, self.n1) if self.heads or probe is not None else None
        if self.heads:
            x = x + F.linear(self.attn_heads(h1, cos, sin), self.wo[:, :self.heads * self.c.head_dim])
        mid = x
        h = rms(x, self.n2)
        if self.neurons:
            n = self.neurons
            x = x + F.linear(F.silu(F.linear(h, self.w_gate[:n])) * F.linear(h, self.w_up[:n]), self.w_down[:, :n])
        if probe is not None:
            # MLP input, block output, attention input, residual after attention: for growth scores
            probe.append((h, x, h1, mid))
        return x

    @torch.no_grad()
    def grow_neurons(self):
        a, b = self.neurons, self.neurons + self.c.group
        assert b <= self.c.max_neurons, "neuron cap reached"
        self.w_gate[a:b].normal_(0, self.c.init_std)
        self.w_up[a:b].normal_(0, self.c.init_std)
        self.w_down[:, a:b].zero_()
        self.neurons = b
        return a

    @torch.no_grad()
    def grow_head(self):
        D = self.c.head_dim
        a, b = self.heads * D, (self.heads + 1) * D
        assert self.heads < self.c.max_heads, "head cap reached"
        self.qkv[:, a:b].normal_(0, self.c.init_std)
        self.wo[:, a:b].zero_()
        self.heads += 1
        return self.heads - 1


class GrowLM(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.emb = nn.Parameter(torch.randn(c.vocab, c.d_model) * c.init_std)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.max_layers))
        self.norm = nn.Parameter(torch.ones(c.d_model))
        inv = 1.0 / 10000 ** (torch.arange(0, c.head_dim, 2).float() / c.head_dim)
        ang = torch.outer(torch.arange(c.ctx).float(), inv)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)
        self.order = []   # physical block indices in forward order; physical index = stable layer id
        self.log = []     # birth certificates
        # shortcut: pruning (reordering slots, death certificates) comes in M3
        self.slots = {}   # (layer_id, kind) -> list of unit ids by slot

    @classmethod
    def seed(cls, c: Config, **info):
        """The starting germ: 1 layer, 1 head, 2 neuron groups."""
        m = cls(c)
        m.add_layer(0, **info)
        m.add_head(0, **info)
        m.add_neurons(0, **info)
        m.add_neurons(0, **info)
        return m

    def hidden(self, idx, probe=None):
        T = idx.size(1)
        x = F.embedding(idx, self.emb)
        for i in self.order:
            x = self.blocks[i](x, self.cos[:T], self.sin[:T], probe)
        return rms(x, self.norm)

    def logits(self, h):
        return F.linear(h, self.emb)

    def forward(self, idx):
        return self.logits(self.hidden(idx))

    def _birth(self, kind, layer_id, slot, info):
        uid = len(self.log)
        self.slots.setdefault((layer_id, kind), []).append(uid)
        self.log.append({"id": uid, "kind": kind, "layer": layer_id, "pos": self.order.index(layer_id),
                         "slot": slot, **info})
        return uid

    def add_layer(self, pos, **info):
        """Insert an empty (identity) layer at forward position `pos`."""
        free = [i for i in range(self.c.max_layers) if i not in self.order]
        assert free, "layer cap reached"
        self.order.insert(pos, free[0])
        return self._birth("layer", free[0], None, info)

    def add_neurons(self, pos, **info):
        lid = self.order[pos]
        return self._birth("neurons", lid, self.blocks[lid].grow_neurons(), info)

    def add_head(self, pos, **info):
        lid = self.order[pos]
        return self._birth("head", lid, self.blocks[lid].grow_head(), info)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device)
        m = cls(Config(**ck["config"]))
        m.order, m.log = ck["order"], ck["births"]
        for a in ck["arch"]:
            m.blocks[a["layer"]].heads, m.blocks[a["layer"]].neurons = a["heads"], a["neurons"]
        m.load_state_dict(ck["model"])
        return m.to(device)

    @torch.no_grad()
    def active_state(self, dtype=torch.bfloat16):
        """Only the active slices, for compact snapshots (~2 bytes per active param)."""
        D = self.c.head_dim
        blocks = {}
        for i in self.order:
            b = self.blocks[i]
            k, n = b.heads * D, b.neurons
            blocks[i] = {"n1": b.n1, "n2": b.n2, "qkv": b.qkv[:, :k], "wo": b.wo[:, :k], "w_gate": b.w_gate[:n],
                         "w_up": b.w_up[:n], "w_down": b.w_down[:, :n]}
            blocks[i] = {key: v.detach().to("cpu", dtype).clone() for key, v in blocks[i].items()}
        return {"config": vars(self.c), "order": self.order, "arch": self.arch(), "births": self.log,
                "emb": self.emb.detach().to("cpu", dtype).clone(), "norm": self.norm.detach().cpu().clone(),
                "blocks": blocks}

    @classmethod
    @torch.no_grad()
    def from_active(cls, d, device="cpu"):
        m = cls(Config(**d["config"]))
        m.order, m.log = list(d["order"]), d["births"]
        m.emb.copy_(d["emb"].float()); m.norm.copy_(d["norm"].float())
        D = m.c.head_dim
        for a in d["arch"]:
            b, w = m.blocks[a["layer"]], d["blocks"][a["layer"]]
            b.heads, b.neurons = a["heads"], a["neurons"]
            k, n = b.heads * D, b.neurons
            b.n1.copy_(w["n1"].float()); b.n2.copy_(w["n2"].float())
            b.qkv[:, :k].copy_(w["qkv"].float()); b.wo[:, :k].copy_(w["wo"].float())
            b.w_gate[:n].copy_(w["w_gate"].float()); b.w_up[:n].copy_(w["w_up"].float())
            b.w_down[:, :n].copy_(w["w_down"].float())
        return m.to(device)

    def arch(self):
        return [{"layer": i, "heads": self.blocks[i].heads, "neurons": self.blocks[i].neurons} for i in self.order]

    def active_params(self):
        c = self.c
        n = c.vocab * c.d_model + c.d_model  # tied embedding + final norm
        for i in self.order:
            b = self.blocks[i]
            n += 2 * c.d_model + 4 * b.heads * c.head_dim * c.d_model + 3 * b.neurons * c.d_model
        return n
