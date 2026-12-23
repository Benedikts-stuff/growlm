"""Synthetic curriculum: every task is "predict what this Python snippet prints".

A sample is (code + "\\n# output:\\n", printed output). Outputs come from actually running the generated code.
"""
import contextlib
import io
import random
import string

import torch
from tokenizers import Tokenizer

TOKENIZER = "/mnt/mimo/growlm/tok/tokenizer.json"  # bigcode/tiny_starcoder_py, same as the comparison model
EOS = 0
MARK = "\n# output:\n"


def load_tokenizer(path=TOKENIZER):
    t = Tokenizer.from_file(path)
    return t.compile() if hasattr(t, "compile") else t  # tokenizers>=1.0 compiles; transformers pins 0.x


def run(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})  # only our own generated code
    return buf.getvalue()


def word(r, lo=1, hi=8):
    return "".join(r.choices(string.ascii_lowercase, k=r.randint(lo, hi)))


def num(r, digits):
    return r.randint(0, 10 ** digits - 1)


def expr(r, depth):
    if depth == 0 or r.random() < 0.3:
        return str(r.randint(0, 20))
    op = r.choice("+-*")
    return f"({expr(r, depth - 1)} {op} {expr(r, depth - 1)})"


VARS = list("abcdxyz")


# common words tokenize the same inside quotes and at line start; random letters don't (BPE splits differ)
WORDS = ("data value list item name file line text user code test time key node path size type count index "
         "result error token model word block state point group table field image order input output start end "
         "left right first last next open close read write load save send find sort print parse build run").split()


def t_copy(r):
    return f'print("{" ".join(r.choices(WORDS, k=r.randint(1, 5)))}")'


def t_reverse(r):
    return f"print({[r.randint(0, 9) for _ in range(r.randint(1, 6))]}[::-1])"


def t_add(r):
    return f"print({num(r, r.randint(1, 3))} + {num(r, r.randint(1, 3))})"


def t_mul(r):
    return f"print({num(r, r.randint(1, 2))} * {num(r, r.randint(1, 2))})"


def t_expr(r):
    return f"print({expr(r, 2)})"


def _assigns(r, n):
    names, lines = [], []
    for _ in range(n):
        v = r.choice(VARS)
        rhs = str(r.randint(0, 9)) if not names else f"{r.choice(names)} {r.choice('+-*')} {r.randint(0, 9)}"
        lines.append(f"{v} = {rhs}")
        if v not in names:
            names.append(v)
    return names, lines


def t_vars(r):
    names, lines = _assigns(r, r.randint(2, 4))
    return "\n".join(lines + [f"print({r.choice(names)})"])


def t_if(r):
    names, lines = _assigns(r, r.randint(1, 3))
    a, b = r.choice(names), r.randint(0, 20)
    v = r.choice(names)
    lines += [f"if {a} {r.choice(['<', '>', '==', '!='])} {b}:", f"    {v} = {v} + {r.randint(1, 9)}",
              "else:", f"    {v} = {v} - {r.randint(1, 9)}", f"print({v})"]
    return "\n".join(lines)


def t_loop(r):
    acc, i = r.choice("sxt"), r.choice("ijk")
    body = r.choice([f"{acc} = {acc} + {i}", f"{acc} = {acc} + {r.randint(1, 5)}", f"{acc} = {acc} * 2"])
    return "\n".join([f"{acc} = {r.randint(0, 5)}", f"for {i} in range({r.randint(1, 6)}):", f"    {body}",
                      f"print({acc})"])


def t_func(r):
    f, x = r.choice(["f", "g", "h"]), r.choice("xyn")
    body = r.choice([[f"    return {x} {r.choice('+-*')} {r.randint(1, 9)}"],
                     [f"    if {x} > {r.randint(0, 9)}:", f"        return {x} - {r.randint(1, 9)}",
                      f"    return {x} + {r.randint(1, 9)}"]])
    return "\n".join([f"def {f}({x}):", *body, f"print({f}({r.randint(0, 20)}))"])


STAGES = [
    ("basics", {"copy": t_copy, "reverse": t_reverse}),
    ("arith", {"add": t_add, "mul": t_mul, "expr": t_expr}),
    ("python", {"vars": t_vars, "if": t_if, "loop": t_loop, "func": t_func}),
]
TASKS = {name: fn for _, tasks in STAGES for name, fn in tasks.items()}


def sample(task, r):
    code = TASKS[task](r)
    return code + MARK, run(code)


def pick_task(stage, r, replay=0.2):
    """A task of the current stage, or with prob `replay` one from an earlier stage."""
    s = r.randrange(stage) if stage and r.random() < replay else stage
    return r.choice(list(STAGES[s][1]))


def encode(tok, prompt, answer):
    p, a = tok.encode(prompt).ids, tok.encode(answer).ids + [EOS]
    return p, a


def batch(tok, pairs, device="cpu"):
    """Pad to the longest; targets are -100 except on answer tokens (incl. EOS)."""
    seqs = [encode(tok, p, a) for p, a in pairs]
    T = max(len(p) + len(a) for p, a in seqs)
    x = torch.full((len(seqs), T), EOS, dtype=torch.long)
    y = torch.full((len(seqs), T), -100, dtype=torch.long)
    for i, (p, a) in enumerate(seqs):
        s = p + a
        x[i, :len(s)] = torch.tensor(s)
        y[i, len(p) - 1:len(s) - 1] = torch.tensor(a)  # position t predicts token t+1
    return x.to(device), y.to(device)
