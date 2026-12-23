"""Tokenize python-edu parquet shards into flat uint16 token files (StarCoder vocab 49152 < 65536).

Every file ends with EOS. Whole repos go to val (crc32(repo_name) % 1000 < val_permille), so near-duplicate files of
one repo never sit on both sides.

    python -m growlm.prep --raw /mnt/mimo/growlm/data/raw/python-edu --out /mnt/mimo/growlm/data/python-edu
"""
import argparse
import glob
import json
import os
import time
import zlib

import numpy as np
import pyarrow.parquet as pq

from growlm.data import EOS, load_tokenizer


def is_val(repo, permille):
    return zlib.crc32(repo.encode()) % 1000 < permille


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-permille", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = load_tokenizer()
    assert tok.get_vocab_size() <= 65536
    files = {s: open(os.path.join(a.out, f"{s}.bin"), "wb") for s in ("train", "val")}
    stats = {s: {"docs": 0, "tokens": 0, "bytes": 0} for s in files}
    t0 = time.time()
    for shard in sorted(glob.glob(os.path.join(a.raw, "*.parquet"))):
        for b in pq.ParquetFile(shard).iter_batches(batch_size=4096, columns=["repo_name", "text"]):
            repos, texts = b.column("repo_name").to_pylist(), b.column("text").to_pylist()
            for split in files:
                sel = [t for r, t in zip(repos, texts) if is_val(r, a.val_permille) == (split == "val")]
                if not sel:
                    continue
                ids = [e.ids + [EOS] for e in tok.encode_batch(sel)]
                arr = np.fromiter((i for d in ids for i in d), dtype=np.uint16)
                arr.tofile(files[split])
                st = stats[split]
                st["docs"] += len(sel); st["tokens"] += arr.size; st["bytes"] += sum(len(t.encode()) for t in sel)
        print(f"{os.path.basename(shard)}  train {stats['train']['tokens'] / 1e9:.3f}B  val {stats['val']['tokens'] / 1e6:.1f}M"
              f"  {time.time() - t0:.0f}s", flush=True)
    for f in files.values():
        f.close()
    json.dump({**stats, "val_permille": a.val_permille, "source": "Avelina/python-edu-cleaned", "shards": len(glob.glob(os.path.join(a.raw, "*.parquet")))},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
