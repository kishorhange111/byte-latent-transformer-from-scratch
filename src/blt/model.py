"""A byte-level GPT baseline and a Byte Latent Transformer (Pagnoni et al. 2024).

BLT has three parts:

1. **Local encoder.** Byte embeddings, plus hashed n-gram embeddings: for n = 3…5,
   each position looks up the hash of its last n bytes in an extra table (BLT §3.2.1).
   Then a few causal transformer layers over bytes at width ``d_local``.
2. **Global latent transformer.** Each patch is the mean of its bytes' encoder states,
   projected to ``d_global``. A causal transformer runs over the *patch* sequence, which
   is several times shorter than the byte sequence. This is where most parameters live,
   and it runs once per patch, not once per byte.
3. **Local decoder.** Causal transformer layers over bytes again. Each byte position
   adds the global output of the *last completed patch* it may see, then an LM head
   predicts the next byte.

The causality rule for (3): the logits at byte t predict byte t+1, which sits in patch
p(t+1). Patch p(t+1) may contain bytes after t, so the decoder may use only the global
output for patch p(t+1) − 1. That patch ended at or before byte t, and the causal global
transformer has mixed in nothing later. A learned vector stands in before the first
patch. The patchers in :mod:`blt.patching` decide starts[t+1] from bytes ≤ t, so p(t+1)
itself is known at byte t. ``tests/test_blt.py`` perturbs a byte and checks that no
earlier logit moves, for every patcher.

(BLT itself uses cross-attention between byte and patch states in both directions.
Here mean pooling and an added context vector keep the code short. The information flow
and the causality constraints are the same.)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).unbind(2)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class ByteGPT(nn.Module):
    """Plain byte-level causal LM; also the entropy model that drives patching."""

    def __init__(self, d=128, layers=4, heads=4, ctx=512):
        super().__init__()
        self.tok = nn.Embedding(256, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256, bias=False)

    def forward(self, x, targets=None):
        T = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device))
        for b in self.blocks:
            h = b(h)
        logits = self.head(self.ln(h))
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))


HASH_PRIMES = (1000003, 999983, 1000033, 998244353)


def ngram_hashes(x: torch.Tensor, n: int, buckets: int) -> torch.Tensor:
    """Rolling polynomial hash of the n bytes ending at each position (positions with
    fewer than n bytes of history hash the bytes they have, zero-padded on the left)."""
    pad = F.pad(x.long(), (n - 1, 0))
    h = torch.zeros_like(x, dtype=torch.long)
    for i in range(n):
        h = (h * HASH_PRIMES[i % 4] + pad[:, i : i + x.shape[1]] + 1) % (2**31 - 1)
    return h % buckets


class BLT(nn.Module):
    def __init__(
        self,
        d_local=128,
        enc_layers=1,
        dec_layers=2,
        d_global=256,
        global_layers=4,
        heads=4,
        ctx=512,
        ngrams=(3, 4, 5),
        buckets=4096,
    ):
        super().__init__()
        self.tok = nn.Embedding(256, d_local)
        self.pos = nn.Embedding(ctx, d_local)
        self.ngrams = ngrams
        self.buckets = buckets
        self.hash = nn.ModuleList(nn.Embedding(buckets, d_local) for _ in ngrams)
        self.enc = nn.ModuleList(Block(d_local, heads) for _ in range(enc_layers))
        self.up = nn.Linear(d_local, d_global)
        self.gpos = nn.Embedding(ctx, d_global)
        self.glob = nn.ModuleList(Block(d_global, heads) for _ in range(global_layers))
        self.gln = nn.LayerNorm(d_global)
        self.down = nn.Linear(d_global, d_local)
        self.bos = nn.Parameter(torch.zeros(d_local))
        self.dec = nn.ModuleList(Block(d_local, heads) for _ in range(dec_layers))
        self.ln = nn.LayerNorm(d_local)
        self.head = nn.Linear(d_local, 256, bias=False)

    def forward(self, x, starts, targets=None):
        """x: bytes (B, T). starts: patch starts for bytes 0..T (B, T+1), where
        starts[:, T] belongs to the byte after the window, which is needed to know
        which patch the last prediction targets. Returns logits for bytes 1..T."""
        B, T = x.shape
        pid = starts.long().cumsum(1) - 1  # (B, T+1)
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device))
        for n, emb in zip(self.ngrams, self.hash, strict=True):
            h = h + emb(ngram_hashes(x, n, self.buckets))
        for b in self.enc:
            h = b(h)
        # mean-pool bytes into patches (only patches of bytes 0..T-1)
        P = int(pid[:, :T].max()) + 1
        idx = pid[:, :T]
        pool = h.new_zeros(B, P, h.shape[-1]).scatter_add_(1, idx.unsqueeze(-1).expand_as(h), h)
        cnt = h.new_zeros(B, P).scatter_add_(1, idx, torch.ones_like(idx, dtype=h.dtype))
        g = self.up(pool / cnt.clamp(min=1).unsqueeze(-1))
        g = g + self.gpos(torch.arange(P, device=x.device))
        for b in self.glob:
            g = b(g)
        g = self.down(self.gln(g))  # (B, P, d_local)
        # byte t predicts byte t+1 and may read patch p(t+1) - 1
        src = pid[:, 1:] - 1  # (B, T), -1 means "before the first patch"
        ctx = torch.gather(g, 1, src.clamp(min=0).unsqueeze(-1).expand(-1, -1, g.shape[-1]))
        ctx = torch.where((src >= 0).unsqueeze(-1), ctx, self.bos.expand_as(ctx))
        z = h + ctx
        for b in self.dec:
            z = b(z)
        logits = self.head(self.ln(z))
        if targets is None:
            return logits
        return F.cross_entropy(logits.reshape(-1, 256), targets.reshape(-1))


def flops_per_byte(model: nn.Module, avg_patch: float = 1.0) -> float:
    """Forward matmul FLOPs per byte, 2 × weights touched (attention scores and
    embeddings excluded; at these context lengths they are a small share). For BLT,
    global-transformer weights are amortised over the average patch length."""

    def blocks(mods):
        return sum(p.numel() for m in mods for p in m.parameters() if p.dim() == 2)

    if isinstance(model, ByteGPT):
        return 2 * (blocks(model.blocks) + model.head.weight.numel())
    local = blocks(model.enc) + blocks(model.dec) + model.head.weight.numel()
    glob = blocks(model.glob) + model.up.weight.numel() + model.down.weight.numel()
    return 2 * (local + glob / avg_patch)
