# byte-latent-transformer-from-scratch

[![CI](https://github.com/kishorhange111/byte-latent-transformer-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/kishorhange111/byte-latent-transformer-from-scratch/actions/workflows/ci.yml)

A **Byte Latent Transformer** (Pagnoni et al. 2024), built from scratch: a language model with no tokenizer that groups raw bytes into *dynamic patches* and spends most of its compute on a transformer over patches, not bytes. It is compared against a byte-level GPT at matched FLOPs per byte.

## Architecture

```
bytes ──► local encoder (1 layer, d=128) + hashed 3/4/5-gram embeddings
            │  mean-pool the bytes of each patch
            ▼
          global latent transformer over patches (3 layers, d=256)   ← most parameters, runs once per patch
            │  byte t reads the output for patch p(t+1) − 1
            ▼
          local decoder (2 layers, d=128) ──► next-byte logits
```

**Patching** (`blt/patching.py`) decides where patches start:
- `fixed k`: every k bytes.
- `space`: at the first byte of each identifier-like run.
- `entropy`: where a small byte LM is uncertain about the next byte. A patch starts when the entropy of its next-byte prediction exceeds θ, BLT's global-threshold rule. θ is calibrated so that patches average a target length.

Here is how entropy patching cuts a validation snippet, using the stronger entropy model below (`|` = patch start):

```
m|a|y| |raise |O|SError |in |this |case.⏎⏎    |IO|B|ase| |(|a|nd |its |s|ub|classes) |s|upport |the |iterator |pro|tocol, |mean|ing⏎    |that |a|n |I
```

Boundaries fall where the next byte is hard to guess, at word starts and inside rare identifiers. Predictable continuations ("raise ", "subclasses) ", "iterator ") ride inside one patch.

**The causality constraint is the subtle part.** The logits at byte t predict byte t+1, which sits in patch p(t+1). That patch can contain bytes *after* t, so the decoder may read only the global output for patch p(t+1) − 1, the last patch that ended at or before t. A learned vector stands in before the first patch. Every patcher decides whether a patch starts at t+1 from bytes ≤ t only, so p(t+1) is known in time. The tests check this end to end: changing byte s and everything after it must leave every logit before s unchanged, for every patcher. A mutation check confirms the tests have teeth. Letting the decoder read the *current* patch makes 4 of them fail.

(BLT proper uses cross-attention between bytes and patches in both directions. Mean pooling plus an added context vector keeps the code short, with the same information flow and the same causality constraints.)

## Experiment

The data is the CPython 3.13 standard library source: 10.3 MB train and 0.45 MB validation, split by file, with no download. Each run trains on 256-byte windows, 16 per step, for 2,500 steps (10.2M bytes), using AdamW (lr 2e-3, cosine). Every run uses the same seed and data order. The metric is validation **bits per byte** on 64 fixed windows.

Compute is matched: the byte-GPT has 6 layers at d = 128, **2.42 MFLOP per byte**. BLT has a 1-layer encoder, a 2-layer decoder and a 3-layer d = 256 global model; at 4-byte patches it costs **2.46 MFLOP per byte**, with 3.7× the parameters. FLOPs count matmul weights; attention scores, embedding lookups and the entropy model are excluded, as in the paper's comparisons.

```
python -m blt.train --steps 2500 --out results/stdlib \
    --runs gpt blt-fixed4 blt-entropy4 blt-space blt-entropy4-nohash blt-fixed8 blt-entropy8
```

## Results

| model | patching | avg patch | MFLOP/byte | params | val bits/byte |
|---|---|---|---|---|---|
| **byte GPT** | — | 1 | 2.42 | 1.29M | **1.513** |
| BLT | space (identifier starts) | 2.34 | 3.32 | 4.77M | 1.569 |
| BLT | entropy, target 4, strong entropy LM | 4.00 | 2.46 | 4.77M | 1.604 |
| BLT | fixed 4 | 4.00 | 2.46 | 4.77M | 1.607 |
| BLT | fixed 8 | 8.00 | **1.85** | 4.77M | 1.617 |
| BLT | entropy, target 4, weak entropy LM | 3.81 | 2.52 | 4.77M | 1.625 |
| BLT | entropy, target 8, weak entropy LM | 6.94 | 1.94 | 4.77M | 1.631 |
| BLT, **no hash n-grams** | entropy, target 4, weak entropy LM | 3.81 | 2.52 | 3.20M | 1.843 |

The weak entropy LM has 2 layers at d = 64, trained 1,500 steps, and reaches 2.68 bits/byte. The strong one has 4 layers at d = 128, trained 3,000 steps, and reaches 1.55 bits/byte (`results/stdlib-strong-entropy/`).

Learning curves (bits/byte):

| step | 250 | 500 | 1000 | 1500 | 1750 | 2000 | 2500 |
|---|---|---|---|---|---|---|---|
| byte GPT | 3.203 | 2.688 | 2.087 | 1.740 | 1.644 | 1.578 | 1.513 |
| BLT fixed 4 | 2.570 | 2.161 | 1.865 | 1.725 | 1.670 | 1.643 | 1.607 |
| BLT space | 2.548 | 2.147 | 1.850 | 1.701 | 1.638 | 1.606 | 1.569 |

**What the measurements show**

- **At this scale, the byte GPT wins at equal compute.** At 2,500 steps it reaches 1.513 against 1.607 for the BLT with the same FLOPs. BLT learns much faster early (2.57 vs 3.20 at step 250) and stays ahead until step 1,500. The GPT overtakes between steps 1,500 and 1,750. The paper's advantage appears at 1B+ parameters and trillions of bytes, where a large global model pays off. A 3-layer, d = 256 global model on 10M bytes is far from that regime. This run reproduces the mechanics, not the scaling claim.
- **Hashed n-gram embeddings are essential.** Removing them costs 0.22 bits/byte (1.625 → 1.843), the largest effect in the table. With a one-layer encoder, they are what lets a patch "see" multi-byte context cheaply. The paper reports the same direction.
- **Longer patches are nearly free.** Going from 4-byte to 8-byte fixed patches cuts compute by 25% (2.46 → 1.85 MFLOP/byte) and costs only 0.010 bits/byte. That trade-off is the point of BLT: the global model's cost falls with patch length.
- **Entropy patching is only as good as its entropy model.** With the weak entropy LM, which is worse at bytes than every model it serves, entropy patches lose to fixed ones (1.625 vs 1.607). A stronger entropy LM moves them to 1.604, level with fixed patches. That gap is within noise; single checkpoints move by about ±0.01 on this validation set. The paper's entropy model is a 100M-parameter LM.
- **Space patching scores best among BLTs (1.569) but is not compute-matched.** Source code is dense in punctuation, so identifier-start patches average only 2.34 bytes, which costs 3.32 MFLOP/byte, 35% above the others.

**Limits.** Each configuration ran once with one seed, with BLT global models up to 3.4M parameters, on 10M training bytes of Python source, on CPU. FLOPs are counted analytically, not measured. The hyperparameters (lr, widths, the 16-byte cap) are shared and untuned per variant.

## Tests

`pytest -q` runs 14 CPU tests:
- **BLT logits are causal across patch boundaries for fixed, space and entropy patching.** Perturbing byte s and everything after leaves every logit before s unchanged, and changes the ones after.
- the decoder reads the *previous* patch: with fixed-4 patches, the first three predictions ignore the global model entirely;
- every patcher's starts at t depend only on bytes before t;
- the patch-length cap holds; θ calibration hits the target start rate; patch ids are right;
- hashed n-grams change only at the n positions whose window contains the edited byte;
- the GPT and BLT configs are FLOP-matched within 5%, and longer patches cost fewer FLOPs;
- an end-to-end run trains the entropy LM, calibrates θ and writes results.

```
pip install -e ".[dev]" && pytest -q
```
