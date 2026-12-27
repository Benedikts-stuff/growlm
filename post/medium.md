# I let a language model design itself. It kept a birth certificate for every neuron.

*One layer, one attention head, 16 neurons. That's where it started. Everything after that, it decided on its own.*

![The model growing from 1 to 22 layers over 4.8 billion tokens](img/growth.gif)

Most neural networks are designed the way buildings are: someone picks the number of floors and rooms up front, and then training fills them in. Every transformer you have used was sized by a person before it saw a single token: 12 layers here, 16 heads there, an MLP four times the model width because that's what worked last time.

I wanted to try the opposite. Start with almost nothing, and let the model add capacity only when it can show that it needs it. Then log every decision, so the result isn't a black box that happens to work, but a record you can read.

This is that experiment: **growlm**, a small Python code model trained on one RTX 3090. It grew from 25M to 87M parameters and from 1 to 22 layers over 4.8 billion tokens, and it wrote **4,079 birth certificates** along the way.

**Interactive version, with every certificate clickable:** [growlm.vercel.app](https://growlm.vercel.app/)

---

## How a network decides to grow

Every few million tokens the model stops and asks: *where is my loss stuck?*

To answer it, it uses a method called TINY (Verbockhaven et al., 2024). For each layer it computes the best possible new neuron, the input direction that would cut the loss the most if a neuron were added there. It does the same for a brand-new attention head and for a whole new layer between two existing ones. Each candidate is tested against a noise floor (the same calculation on shuffled data), and it only counts if it beats that floor on two independent batches.

This gives three kinds of possible growth: **wider** (more neurons in a layer), **more heads**, or **deeper** (a new layer). Which one should it pick, and is growing worth it at all right now?

That decision goes to a small **Thompson-sampling bandit**. It keeps a belief about how much each kind of growth has actually sped up learning in the past. It samples from those beliefs, combines them with the bottleneck scores, priced by how many parameters each option really adds, and grows only if the predicted speed-up beats the current trend without growth. This is the trigger idea from Staged Training (Shen et al., 2022), except that the payoff is measured during the run instead of taken from a scaling law.

After each growth event it waits, measures whether learning actually got faster, and updates its belief.

New units are born **function-preserving**: their output weights start at zero, so adding a neuron never changes what the model computes at that moment. It only opens a new direction for gradient descent to use.

![Beliefs and choices over the run](img/decide.png)

Two things surprised me here:

- **Early on, width wins.** The first seven events are mostly neurons and heads, which is cheap capacity for a tiny model.
- **Later, it's almost all depth.** After 500M tokens, 17 of the 20 growth events are new layers. About half of those bets paid off, which is exactly the kind of coin-flip a bandit is built to keep testing.

## Every unit has a birth certificate

Each of the 4,079 units carries a record: when it was born, which growth event created it, the bottleneck scores at that moment, what the bandit predicted, whether the event paid off, the loss by token type, and the eight tokens the model was getting most wrong right then.

![The explorer: architecture at 4.8B tokens with the certificate of event #41](img/explorer.png)

That makes questions answerable that are usually hand-waving:

- *Why do four layers near the output have 2,048 neurons and only 3 heads?* One of them (layer 18) grew wide between 0.39B and 0.47B tokens, while width was still paying off. The other three were born at 0.53B to 0.65B tokens as new layers, and a new layer starts with the size of the layer below it. They inherited its shape.
- *What was the model struggling with when it added its 14th layer?* Identifiers, mostly. Names are the hardest token type all the way through.

## The shape it found

![Topology: the residual stream with attention heads above and MLP neurons below every layer, growing](img/topology.gif)

Nobody would design this model by hand. The first 14 layers settled at 1,184 neurons and 4 to 6 heads each. Layers 15 to 21 are MLP-heavy, with about 2,000 to 2,048 neurons and only 3 to 5 heads. The very last layer went the other way: 8 heads, the maximum, and only 808 neurons.

![Final shape vs. a hand-designed baseline](img/compare.png)

## Does growing actually help?

Here I want to be careful, because it's easy to make this sound better than it is.

**Against a strong reference model, it is not there yet.** On RepoBench (predict the next line of real Python files from late-2023 repos), `tiny_starcoder_py` gets **23.1%** exact match. Ours gets **13.1%**. It used roughly **2% of the compute** for that, about 2×10¹⁸ FLOPs against roughly 10²⁰, which sounds impressive until you remember two things. Early points on any scaling curve are cheap. And my training data (python-edu) is cleaner than raw GitHub code. So that comparison mostly says *the setup is efficient*, not *growth works*.

**The comparison that isolates growth** is a model of the same final size with a classic fixed shape (18 layers × 8 heads × 1,536 neurons), trained with the same data, code and adaptive batch and context rules, on the same compute axis.

**The fixed shape won, clearly.** It reached the grown model's final validation loss (1.418) with about **a sixth of the compute**. At equal compute, about 2×10¹⁸ FLOPs, the fixed shape sits at **1.28** and the grown model at **1.45**. On RepoBench the fixed shape completes **15.6%** of lines exactly, the grown model **13.1%**. The fixed shape beat the grown model's final score after its first billion tokens.

So in this setup, growing cost more than it saved. My best guess at why: the grown model spent its first billion tokens much smaller than the baseline, and every new unit starts at zero and has to catch up. This one run can't separate those causes, and a different growth rule or different caps could change the result. What it does show is that "the model decides its own shape" is not free, and that the record of *why* it grew is the more interesting output here, not the score.

## What I'd do differently

- **No per-dimension caps.** I pre-allocated weights up to 24 layers × 8 heads × 2,048 neurons for speed. From about 300M tokens on, the measurements kept asking for more heads in a layer that was already full, so the controller grew depth instead. Part of the shape you see is the cap, not the model's preference. Next time: a single parameter budget, and nothing else fixed.
- **The width of the residual stream (d_model = 512) never grew.** That's the next frontier for a growing model, and the hardest one to do without breaking normalization.
- **Adaptive growth is not new.** Staged Training, AutoProg (CVPR 2022), MSG (ICLR 2024), LAG, GradMax and TINY all decide when or where to grow. What I think is worth sharing is the *inspectable* version: a full record of a network building itself, and an honest measurement of what it buys.

## Try it

The interactive page lets you scrub through the whole run, hover any neuron to read its birth certificate, and compare against the fixed-shape baseline at equal compute: [growlm.vercel.app](https://growlm.vercel.app/)

Everything ran on a single RTX 3090 in about 20 hours.

---

*References: Verbockhaven et al., "Growing Tiny Networks: Spotting Expressivity Bottlenecks and Fixing Them Optimally" (2024); Shen et al., "Staged Training for Transformer Language Models" (ICML 2022); Li et al., "Automated Progressive Learning for Efficient Training of Vision Transformers" (CVPR 2022); Yao et al., "Masked Structural Growth for 2x Faster Language Model Pre-training" (ICLR 2024); Evci et al., "GradMax" (ICLR 2022); McCandlish et al., "An Empirical Model of Large-Batch Training" (2018); Liu et al., "RepoBench" (2023).*
