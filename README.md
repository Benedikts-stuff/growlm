# growlm

A small transformer that grows itself. It starts as one layer with one attention head and 16 neurons, decides
during training when and where to add neurons, heads or layers, and writes a birth certificate for every unit it adds.
Trained on Python ([python-edu](https://huggingface.co/datasets/Avelina/python-edu-cleaned)) on one RTX 3090.

**Interactive page:** [growlm.vercel.app](https://growlm.vercel.app/)

![The model growing from 1 to 22 layers](post/img/growth.gif)

## Result

Growth did not pay off here. A fixed-shape baseline of the same size (18 layers × 8 heads × 1536 neurons, 86.5M
parameters), trained with the same data, code and rules, reached the grown model's final validation loss (1.418) with
about a sixth of the compute. At equal compute (2×10¹⁸ FLOPs): val loss 1.28 vs 1.45, RepoBench next-line exact match
15.6% vs 13.1%. The record of *why* it grew is the interesting part; the page lets you read all of it.

## Layout

| Path | What |
|---|---|
| `growlm/model.py`, `grow.py` | growable transformer (function-preserving growth, pre-allocated caps) |
| `growlm/pretrain.py` | training: TINY bottleneck scores, bandit growth control, adaptive batch and context |
| `growlm/bench.py` | RepoBench next-line completion (exact match, edit similarity) |
| `growlm/prep.py` | tokenize python-edu parquet shards |
| `scripts/export_site.py` | build `site/data.json` from run logs and bench results |
| `site/` | the static showcase page (no build step) |
| `post/` | write-up and images |

## Run

Needs Python 3.12 with `torch`, `tokenizers`, `numpy`, `pyarrow`. Paths below are examples.

```bash
python -m growlm.prep --raw data/raw/python-edu --out data/python-edu
python -m growlm.pretrain --data data/python-edu --out runs/grown --tokens 15e9 --hours 22
python -m growlm.pretrain --data data/python-edu --out runs/static --static 18,8,1536 --tokens 15e9 --hours 22
python -m growlm.bench --model runs/grown/last.pt --out runs/bench/grown.json
PYTHONPATH=. python scripts/export_site.py --grown runs/grown --static runs/static
python -m pytest tests
```

Some paths are hard-coded to the original machine (`/mnt/mimo/growlm/...`): the RepoBench parquet in `bench.py`, and
the bench folder and data folder in `export_site.py`. Change them to yours. The export picks up bench files named
`snap_<tokens>M.json` (grown) and `static_<tokens>M.json` (baseline) from the bench folder.
