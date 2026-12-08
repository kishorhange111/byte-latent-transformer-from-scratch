"""Train the byte-GPT baseline and BLT variants at matched compute per byte.

    python -m blt.train --out results/stdlib --runs gpt blt-fixed4 blt-space blt-entropy4

Run names:

* ``gpt``: byte-level GPT (6 layers, d = 128), about 2.4 MFLOP per byte.
* ``blt-fixed<k>``: BLT with a patch every k bytes.
* ``blt-space``: BLT with a patch at the start of each identifier-like run.
* ``blt-entropy<k>``: BLT with entropy patches; θ is calibrated so that patches
  average k bytes.
* suffix ``-nohash``: BLT without the hashed n-gram embeddings.

Entropy patching needs the small byte LM first. It is trained once (``entropy_lm.pt``)
and frozen. Its cost is reported but not counted in the per-byte FLOPs, as in the paper's
main comparisons. Every finished run is written to ``<out>/<name>.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from . import data, patching
from .model import BLT, ByteGPT, flops_per_byte


def chunks(arr: np.ndarray, bs: int, n: int, gen: torch.Generator) -> torch.Tensor:
    ix = torch.randint(0, len(arr) - n, (bs,), generator=gen).tolist()
    return torch.stack([torch.from_numpy(arr[i : i + n].astype(np.int64)) for i in ix])


def lr_at(step, steps, lr, warmup):
    if step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def train_entropy_lm(a, train, val, path):
    if os.path.exists(path):
        lm = ByteGPT(d=a.entropy_d, layers=a.entropy_layers, heads=4, ctx=a.T + 1)
        lm.load_state_dict(torch.load(path))
        return lm.eval(), json.load(open(path + ".json"))
    torch.manual_seed(a.seed)
    lm = ByteGPT(d=a.entropy_d, layers=a.entropy_layers, heads=4, ctx=a.T + 1)
    opt = torch.optim.AdamW(lm.parameters(), lr=3e-3, weight_decay=0.1)
    g = torch.Generator().manual_seed(a.seed + 7)
    t0 = time.time()
    for s in range(a.entropy_steps):
        c = chunks(train, a.bs, a.T + 1, g)
        loss = lm(c[:, :-1], c[:, 1:])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        for gr in opt.param_groups:
            gr["lr"] = lr_at(s, a.entropy_steps, 3e-3, 50)
        opt.step()
    lm.eval()
    bpb = evaluate(lambda c: lm(c[:, :-1], c[:, 1:]), val, a) / math.log(2)
    info = {"bpb": bpb, "seconds": time.time() - t0, "flops_per_byte": flops_per_byte(lm)}
    torch.save(lm.state_dict(), path)
    json.dump(info, open(path + ".json", "w"), indent=1)
    print(f"[entropy-lm] val bpb {bpb:.3f}", flush=True)
    return lm, info


@torch.no_grad()
def evaluate(loss_fn, val, a, n=64):
    g = torch.Generator().manual_seed(4321)
    tot = 0.0
    for _ in range(n // 16):
        tot += loss_fn(chunks(val, 16, a.T + 1, g)).item()
    return tot / (n // 16)


def make_patcher(name: str, lm, train, a):
    if "fixed" in name:
        k = int(name.split("fixed")[1].split("-")[0])
        return lambda c: patching.fixed(c, k), {"k": k}
    if "space" in name:
        return lambda c: patching.space(c, a.max_patch), {}
    if "entropy" in name:
        k = float(name.split("entropy")[1].split("-")[0])
        g = torch.Generator().manual_seed(99)
        theta = patching.calibrate_theta(lm, chunks(train, 64, a.T + 1, g), k)
        return lambda c: patching.entropy(c, lm, theta, a.max_patch), {"theta": theta}
    raise ValueError(name)


def run(name, a, train, val, lm, out):
    torch.manual_seed(a.seed)
    if name == "gpt":
        model = ByteGPT(d=128, layers=6, heads=4, ctx=a.T + 1)
        fwd = lambda c: model(c[:, :-1], c[:, 1:])
        extra, patcher = {}, None
    else:
        model = BLT(d_global=256, global_layers=3, ctx=a.T + 1,
                    ngrams=() if name.endswith("-nohash") else (3, 4, 5))  # fmt: skip
        patcher, extra = make_patcher(name, lm, train, a)
        fwd = lambda c: model(c[:, :-1], patcher(c), c[:, 1:])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator().manual_seed(a.seed + 1)
    curve, t0 = [], time.time()
    for s in range(a.steps):
        loss = fwd(chunks(train, a.bs, a.T + 1, g))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for gr in opt.param_groups:
            gr["lr"] = lr_at(s, a.steps, a.lr, a.warmup)
        opt.step()
        if (s + 1) % a.eval_every == 0 or s + 1 == a.steps:
            model.eval()
            bpb = evaluate(fwd, val, a) / math.log(2)
            model.train()
            curve.append({"step": s + 1, "bpb": bpb})
            print(f"[{name}] step {s + 1} bpb {bpb:.4f} ({time.time() - t0:.0f}s)", flush=True)
    avg_patch = 1.0
    if patcher is not None:
        gv = torch.Generator().manual_seed(4321)
        st = patcher(chunks(val, 64, a.T + 1, gv))[:, :-1]
        avg_patch = st.numel() / st.sum().item()
    res = {
        "run": name,
        "final_bpb": curve[-1]["bpb"],
        "curve": curve,
        "params": sum(p.numel() for p in model.parameters()),
        "avg_patch_bytes": avg_patch,
        "flops_per_byte": flops_per_byte(model, avg_patch),
        "seconds": time.time() - t0,
        **extra,
        "config": vars(a),
    }
    with open(os.path.join(out, f"{name}.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["gpt", "blt-fixed4", "blt-entropy4"])
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--entropy-steps", type=int, default=1000)
    ap.add_argument("--entropy-d", type=int, default=64)
    ap.add_argument("--entropy-layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--max-patch", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-bytes", type=int, default=12_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/stdlib")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    train, val, info = data.load(a.max_bytes)
    lm = None
    if any("entropy" in r for r in a.runs):
        lm, _ = train_entropy_lm(a, train, val, os.path.join(a.out, "entropy_lm.pt"))
    for name in a.runs:
        if os.path.exists(os.path.join(a.out, f"{name}.json")):
            continue
        run(name, a, train, val, lm, a.out)


if __name__ == "__main__":
    main()
