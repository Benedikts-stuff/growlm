"""Export a grown run (and optionally a static baseline) into site/data.json for the showcase page.

PYTHONPATH=. python scripts/export_site.py --grown /mnt/mimo/growlm/runs/m3_main --static /mnt/mimo/growlm/runs/m3_static
Resumed runs write log lines and events twice (after the checkpoint): the last occurrence per step wins.
"""
import argparse
import glob
import json
import os
import re

import torch

BENCH = "/mnt/mimo/growlm/runs/bench"


def rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def curve(run):
    by_step = {r["step"]: r for r in rows(f"{run}/log.jsonl")}
    out = []
    for r in sorted(by_step.values(), key=lambda r: r["step"]):
        out.append({"t": r["tokens"], "c": 6 * r["compute"], "val": r["val"], "kinds": r["by_kind"], "bs": r["batch"],
                    "ctx": r["ctx"], "p": r["active_params"], "lr": r["lr"],
                    "arch": [[a["layer"], a["heads"], a["neurons"]] for a in r["arch"]]})
    return out


def bench(name):
    p = f"{BENCH}/{name}.json"
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return {"em": d["em"], "es": d["es"], "examples": d["examples"]}


def snap_benches(prefix, run):
    """Bench results of a run's snapshots, keyed by tokens; compute from the log row nearest that token count."""
    log = curve(run)
    out = []
    for p in sorted(glob.glob(f"{BENCH}/{prefix}*M.json")):
        t = int(re.search(r"(\d+)M", p).group(1)) * 10 ** 6
        d = json.load(open(p))
        near = min(log, key=lambda r: abs(r["t"] - t))
        out.append({"t": t, "c": near["c"], "val": near["val"], "em": d["em"], "es": d["es"]})
    return out


def fix_contexts(events, data_dir="/mnt/mimo/growlm/data/python-edu", max_ctx=2048, n_windows=64, before=48):
    """The logged contexts were decoded without special tokens, so a file boundary (EOS) vanished and two files ran
    together. Rebuild the fixed val windows exactly as pretrain does, find each hardest token in them, and keep only
    the context after the last EOS (bof = it starts at the top of a file)."""
    import numpy as np
    from growlm.data import load_tokenizer
    from growlm.pretrain import Windows
    tok = load_tokenizer()
    vr = np.random.default_rng(1234)  # same seed and draws as pretrain's fixed val windows
    vw = Windows(os.path.join(data_dir, "val.bin"))
    X, Y = zip(*[vw.batch(8, max_ctx, vr, "cpu") for _ in range(n_windows // 8)])
    X, Y = torch.cat(X), torch.cat(Y)
    dec = [tok.decode([i]) for i in range(tok.get_vocab_size())]
    found = 0
    for e in events:
        for h in e["hardest"]:
            cand = zip(*np.nonzero(np.isin(Y.numpy(), [i for i, s in enumerate(dec) if s == h["target"]])))
            for w, t in cand:
                ids = X[w, max(0, t + 1 - before):t + 1].tolist()
                if tok.decode(ids)[-160:] != h["context"]:
                    continue
                cut = max((k for k, i in enumerate(ids) if i == 0), default=-1)
                h["context"], h["bof"] = tok.decode(ids[cut + 1:]), cut >= 0
                found += 1
                break
    print("contexts rebuilt", found, "of", sum(len(e["hardest"]) for e in events))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grown", required=True)
    ap.add_argument("--static")
    ap.add_argument("--out", default="site/data.json")
    a = ap.parse_args()

    ck = torch.load(f"{a.grown}/last.pt", map_location="cpu", weights_only=False)
    births = ck["births"]
    final_events = {b.get("event") for b in births}

    ev = rows(f"{a.grown}/events.jsonl")
    growth, feedback = {}, {}
    for e in ev:
        if "decision" in e and e["event"] in final_events:
            growth[e["event"]] = e
        elif e.get("event") == "feedback":
            feedback[e["step"]] = e
    fbs = sorted(feedback.values(), key=lambda e: e["step"])
    events = []
    for n, e in sorted(growth.items()):
        fb = next((f for f in fbs if f["step"] > e["step"] and f["kind"] == e["decision"]), None)
        top = lambda us: max(us, key=lambda u: u["score"]) if us else {"score": 0, "sig": 0}
        events.append({
            "n": n, "t": e["tokens"], "val": e["val"], "kind": e["decision"], "trigger": e["trigger"],
            "pred": e["predicted_log_gain"], "value": e["value_per_param"], "kinds": e["by_kind"],
            "tiny": {k: {"score": top(us)["score"], "sig": max((u["sig"] for u in us), default=0),
                         "per": [round(u["score"], 15) for u in us]} for k, us in e["tiny"].items()},
            "hardest": [{"loss": h["loss"], "kind": h["kind"], "target": h["target"], "context": h["context"][-160:]}
                        for h in e["hardest"][:4]],
            "units": len(e["units"]), "p": e["active_params"],
            "arch": [[x["layer"], x["heads"], x["neurons"]] for x in e["arch"]],
            "paid": fb["paid"] if fb else None, "y": fb["y"] if fb else None,
            "belief": ({k: [fb["mu"][k], fb["sd"][k]] for k in fb["mu"]} if fb else None),
        })
    fix_contexts(events)
    other = [{"type": e["event"], "t": e["tokens"], **{k: e[k] for k in ("from", "to") if k in e}}
             for e in {(e["event"], e["step"]): e for e in ev if e.get("event") in ("batch", "context")}.values()]

    last = curve(a.grown)[-1]
    b = [{"k": x["kind"][0], "l": x["layer"], "s": x["slot"], "t": x["tokens"], "e": x["event"]} for x in births if "layer" in x]
    data = {
        "grown": {"curve": curve(a.grown), "events": events, "other": sorted(other, key=lambda e: e["t"]),
                  "births": b, "order": ck["order"],
                  "final": [[x["layer"], x["heads"], x["neurons"]] for x in ck["arch"]],
                  "bench": snap_benches("snap_", a.grown) + [
                      {"t": last["t"], "c": last["c"], "val": last["val"],
                       **{k: v for k, v in (bench("m3_main_4.8B") or {}).items() if k != "examples"}}]},
        "tiny_starcoder": {**{k: v for k, v in (bench("tiny_starcoder") or {}).items() if k != "examples"},
                           "params": 164e6, "tokens": 100e9, "c": 6 * 164e6 * 100e9},
    }
    ours, theirs = bench("m3_main_4.8B"), bench("tiny_starcoder")
    if ours and theirs:  # a few readable next-line predictions, both right / only ours / only theirs
        pick = {"both": [], "ours": [], "theirs": []}
        for x, y in zip(ours["examples"], theirs["examples"]):
            k = "both" if x["em"] and y["em"] else "ours" if x["em"] else "theirs" if y["em"] else None
            if k and len(pick[k]) < 6 and 12 < len(x["gold"]) < 70:
                pick[k].append({"gold": x["gold"], "ours": x["gen"], "theirs": y["gen"]})
        data["samples"] = pick
    if a.static and os.path.exists(f"{a.static}/log.jsonl"):
        data["static"] = {"curve": curve(a.static), "bench": snap_benches("static_", a.static)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(data, open(a.out, "w"), separators=(",", ":"))
    print(a.out, os.path.getsize(a.out) // 1024, "KB", len(events), "events", len(b), "births")


if __name__ == "__main__":
    main()
