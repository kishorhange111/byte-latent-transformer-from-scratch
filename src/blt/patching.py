"""Where patches start. Each patcher maps bytes x of shape (B, T) to a boolean
``starts`` of the same shape, where starts[:, t] means a new patch begins at byte t.
starts[:, 0] is always True.

**Causality rule.** starts[:, t] may depend only on bytes *before* t, so the model can
know where the patch holding byte t begins before it sees byte t. All three patchers
obey it:

* ``fixed``: every k bytes, which depends on position only.
* ``space``: a patch starts at the first byte of an identifier-like run, i.e. when
  x[t−1] is not [A-Za-z0-9_] (BLT's "space patching" adapted to source code). That
  looks at x[t−1] only.
* ``entropy``: a patch starts where a small byte LM is uncertain about the next byte.
  H(t) is the entropy of its prediction for byte t from bytes < t, and a patch starts
  when H(t) > θ (BLT's global-threshold rule). θ is calibrated so that patches
  average a target size.

``max_len`` forces a start once a patch reaches that many bytes. The cap depends only on
earlier starts, so it keeps the rule causal.
"""

from __future__ import annotations

import torch

_WORD = torch.zeros(256, dtype=torch.bool)
for _c in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_":
    _WORD[_c] = True


def cap(starts: torch.Tensor, max_len: int) -> torch.Tensor:
    """Force a patch start whenever the current patch would exceed max_len bytes."""
    s = starts.clone()
    s[:, 0] = True
    run = torch.zeros(s.shape[0], dtype=torch.long, device=s.device)
    for t in range(s.shape[1]):
        run = torch.where(s[:, t], torch.ones_like(run), run + 1)
        over = run > max_len
        s[:, t] |= over
        run = torch.where(over, torch.ones_like(run), run)
    return s


def fixed(x: torch.Tensor, k: int) -> torch.Tensor:
    t = torch.arange(x.shape[1], device=x.device)
    return (t % k == 0).expand(x.shape[0], -1).clone()


def space(x: torch.Tensor, max_len: int = 16) -> torch.Tensor:
    s = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
    word = _WORD.to(x.device)[x.long()]
    s[:, 1:] = ~word[:, :-1]
    return cap(s, max_len)


@torch.no_grad()
def next_byte_entropy(lm, x: torch.Tensor) -> torch.Tensor:
    """H[:, t] = entropy (nats) of lm's distribution for byte t given bytes < t.
    H[:, 0] = +inf, since byte 0 always starts a patch."""
    logits = lm(x[:, :-1].long())
    logp = logits.log_softmax(-1)
    h = -(logp.exp() * logp).sum(-1)
    inf = torch.full((x.shape[0], 1), float("inf"), device=x.device)
    return torch.cat([inf, h], 1)


def entropy(x: torch.Tensor, lm, theta: float, max_len: int = 16) -> torch.Tensor:
    return cap(next_byte_entropy(lm, x) > theta, max_len)


def calibrate_theta(lm, xs: torch.Tensor, target_len: float) -> float:
    """θ such that a fraction 1/target_len of bytes start a patch (before the cap)."""
    h = next_byte_entropy(lm, xs)[:, 1:].reshape(-1)
    return float(torch.quantile(h.float(), 1 - 1 / target_len))


def patch_ids(starts: torch.Tensor) -> torch.Tensor:
    """Index of the patch that holds each byte (0-based)."""
    return starts.long().cumsum(1) - 1
