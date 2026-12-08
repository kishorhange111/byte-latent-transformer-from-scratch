import json
import os

import pytest
import torch

from blt import patching
from blt.model import BLT, ByteGPT, flops_per_byte, ngram_hashes
from blt.train import main

torch.manual_seed(0)
LM = ByteGPT(d=32, layers=1, heads=2, ctx=64).eval()


def rand_bytes(B=3, T=41, seed=0):
    g = torch.Generator().manual_seed(seed)
    # mix of identifier bytes and punctuation so every patcher fires
    alphabet = torch.tensor(list(b"abcdefgh_01 ()=:.\n"))
    return alphabet[torch.randint(0, len(alphabet), (B, T), generator=g)]


PATCHERS = {
    "fixed3": lambda c: patching.fixed(c, 3),
    "space": lambda c: patching.space(c, 6),
    "entropy": lambda c: patching.entropy(c, LM, 5.3, 6),
}


def test_fixed_and_patch_ids():
    s = patching.fixed(rand_bytes(), 4)
    assert s[0, :9].tolist() == [True, False, False, False, True, False, False, False, True]
    assert patching.patch_ids(s)[0, :9].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 2]


def test_space_starts_after_non_identifier_bytes():
    x = torch.tensor([list(b"ab cd(ef")])
    assert patching.space(x, 16)[0].tolist() == [
        True,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
    ]


def test_cap_bounds_patch_length():
    s = patching.cap(torch.zeros(2, 50, dtype=torch.bool), 7)
    ids = patching.patch_ids(s)
    assert torch.bincount(ids[0]).max() == 7 and s[:, 0].all()


def test_entropy_threshold_calibration_hits_target_rate():
    x = rand_bytes(8, 60)
    theta = patching.calibrate_theta(LM, x, 4.0)
    s = patching.next_byte_entropy(LM, x)[:, 1:] > theta
    assert abs(s.float().mean().item() - 0.25) < 0.02


@pytest.mark.parametrize("name", list(PATCHERS))
def test_patch_starts_depend_only_on_earlier_bytes(name):
    x = rand_bytes()
    base = PATCHERS[name](x)
    for s in (5, 17, 30):
        y = x.clone()
        y[:, s:] = torch.tensor(list(b"zzzz"))[torch.arange(x.shape[1] - s) % 4]
        # starts at positions <= s may only look at bytes < s
        assert torch.equal(PATCHERS[name](y)[:, : s + 1], base[:, : s + 1])


@pytest.mark.parametrize("name", list(PATCHERS))
def test_blt_logits_are_causal_across_patch_boundaries(name):
    """Changing byte s (and everything after) must not move any logit at positions
    < s: those predict bytes <= s, so their inputs may only be bytes < s... and the
    patch structure up to s."""
    torch.manual_seed(1)
    model = BLT(d_local=32, enc_layers=1, dec_layers=1, d_global=48, global_layers=2,
                heads=2, ctx=64, buckets=97).eval()  # fmt: skip
    x = rand_bytes(2, 33)
    with torch.no_grad():
        base = model(x[:, :-1], PATCHERS[name](x))
        for s in (1, 7, 16, 25):
            y = x.clone()
            y[:, s:] = torch.flip(x[:, s:], [1])
            y[:, s] = (x[:, s] + 1) % 256
            out = model(y[:, :-1], PATCHERS[name](y))
            assert torch.allclose(out[:, :s], base[:, :s], atol=1e-5), (name, s)
            assert not torch.allclose(out[:, s:], base[:, s:])  # the change is visible


def test_decoder_reads_the_previous_patch_not_the_current_one():
    """With fixed patches of 4, the first 3 predictions (bytes 1-3, in patch 0) see only
    the BOS context. Changing the global model's weights must not move them, but it must
    move predictions inside patch 1."""
    torch.manual_seed(2)
    m = BLT(d_local=32, enc_layers=1, dec_layers=1, d_global=48, global_layers=1, heads=2,
            ctx=64, buckets=97).eval()  # fmt: skip
    x = rand_bytes(1, 17)
    st = patching.fixed(x, 4)
    with torch.no_grad():
        a = m(x[:, :-1], st)
        for p in m.glob.parameters():
            p.add_(torch.randn_like(p))
        b = m(x[:, :-1], st)
    assert torch.allclose(a[:, :3], b[:, :3])
    assert not torch.allclose(a[:, 3:7], b[:, 3:7])


def test_ngram_hashes_see_only_the_last_n_bytes():
    x = rand_bytes(1, 20)
    h = ngram_hashes(x, 3, 1000)
    y = x.clone()
    y[0, 5] = (y[0, 5] + 1) % 256
    hy = ngram_hashes(y, 3, 1000)
    changed = (h != hy)[0].nonzero().view(-1).tolist()
    assert set(changed) <= {5, 6, 7} and 5 in changed
    assert int(h.max()) < 1000


def test_flops_matched_configs():
    gpt = ByteGPT(d=128, layers=6, heads=4)
    blt = BLT(d_global=256, global_layers=3)
    r = flops_per_byte(blt, 4.0) / flops_per_byte(gpt)
    assert 0.95 < r < 1.05
    assert flops_per_byte(blt, 8.0) < flops_per_byte(blt, 4.0)


def test_end_to_end_training_writes_results(tmp_path):
    args = "--steps 3 --entropy-steps 3 --eval-every 3 --max-bytes 300000 --T 32 --threads 2"
    main([*args.split(), "--runs", "blt-entropy4", "gpt", "--out", str(tmp_path)])
    r = json.load(open(os.path.join(tmp_path, "blt-entropy4.json")))
    assert r["avg_patch_bytes"] > 1 and "theta" in r and len(r["curve"]) == 1
    assert os.path.exists(os.path.join(tmp_path, "gpt.json"))
