"""Smoke test for classifier-free guidance on the group's LSTM.

Checks shapes, the interface shared with `protgen.models.rnn`, and the guidance
arithmetic on an UNTRAINED model, so it says nothing about sequence quality.

    uv run python eval/smoke_test_cfg.py
"""

import tempfile
from pathlib import Path

import torch
from torch import nn

from protgen.data import FAMILIES
from protgen.models.cfg import (
    NULL_FAMILY,
    ConditionalRNNEncoder,
    drop_condition,
    from_unconditional,
    load_cfg,
    sample_cfg,
)
from protgen.models.classifier import ProteinFamilyClassifier
from protgen.models.rnn import BOS, PAD, RNNEncoder, sample

VOCAB, EMB, HIDDEN = 23, 16, 32


def check(label, condition):
    if not condition:
        raise AssertionError(label)
    print(f"  ok   {label}")


def guidance(head, lam, target=2):  # copied from 03_classifier.ipynb
    @torch.no_grad()
    def logit_fn(logits, state, i, hist):
        B, V = logits.shape
        cand = hist.repeat_interleave(V, dim=0)                         # (B*V, T)
        cand[:, i + 1] = torch.arange(V, device=hist.device).repeat(B)  # candidate after the prefix
        logp_y = torch.log_softmax(head(cand), dim=-1)[:, target].view(B, V)
        out = logits + lam * logp_y
        out[:, [PAD, BOS]] = float("-inf")
        return out
    return logit_fn


def main():
    torch.manual_seed(42)
    base = RNNEncoder(vocab_size=VOCAB, emb_dim=EMB, hidden=HIDDEN).eval()  # their default: 2 layers
    tmp = Path(tempfile.mkdtemp())
    torch.save({"config": base.config, "state_dict": base.state_dict()}, tmp / "rnn.pt")  # as 02_RNN does

    print("starting from the group's checkpoint")
    model = from_unconditional(tmp / "rnn.pt").eval()
    x = torch.randint(3, 23, (4, 10))
    with torch.no_grad():
        base_logits, base_h = base(x)
        logits, h_all = model(x)
        fam_logits, _ = model(x, y=torch.zeros(4, dtype=torch.long))
    check("forward returns (logits [B,T,V], h_all [B,T,H]) like rnn.RNNEncoder",
          logits.shape == (4, 10, VOCAB) and h_all.shape == (4, 10, HIDDEN))
    check("before fine-tuning, the null branch equals the group's LSTM",
          torch.allclose(logits, base_logits, atol=1e-6) and torch.allclose(h_all, base_h, atol=1e-6))
    check("before fine-tuning, a family condition changes nothing either",
          torch.allclose(fam_logits, base_logits, atol=1e-6))

    # give the family table some weight, as training would
    with torch.no_grad():
        model.family_embed.weight.normal_()

    print("\nstep agrees with forward")
    with torch.no_grad():
        logits, h_all = model(x)
        state = None
        for i in range(x.shape[1]):
            li, h_ti, state = model.step(x[:, i], state)
    check("rolled-out step logits match forward's last position",
          torch.allclose(li, logits[:, -1], atol=1e-5))
    check("h_t is the prefix feature the classifier head reads",
          torch.allclose(h_ti, h_all[:, -1], atol=1e-5))
    check("state is the LSTM (h, c) tuple", isinstance(state, tuple) and len(state) == 2)

    print("\nconditioning")
    with torch.no_grad():
        cond = model(x, y=torch.zeros(4, dtype=torch.long))[0]
        explicit_null = model(x, y=torch.full((4,), NULL_FAMILY))[0]
    check("no family == the null family", torch.allclose(logits, explicit_null, atol=1e-6))
    check("a family changes the logits", not torch.allclose(cond, logits, atol=1e-4))
    dropped = drop_condition(torch.zeros(10_000, dtype=torch.long), 0.1)
    check("drop_condition nulls about 10% of the labels",
          0.08 < (dropped == NULL_FAMILY).float().mean().item() < 0.12)

    print("\nthe group's sampler and classifier-guidance hook run on this model")
    HOOK_LENGTH = 22   # the max_length the hook is exercised at below
    head = ProteinFamilyClassifier(num_features=HOOK_LENGTH, vocab_size=VOCAB,
                                   embedding_dim=8, num_hidden=16, num_output=len(FAMILIES))

    check("rnn.sample() with the logit_fn hook", len(sample(model, n=4, max_length=22, logit_fn=guidance(head, 3.0))) == 4)

    print("\nclassifier-free guidance arithmetic")
    with torch.no_grad():
        token = torch.full((8,), 5, dtype=torch.long)
        y = torch.cat([torch.zeros(4, dtype=torch.long), torch.full((4,), NULL_FAMILY)])
        both = model.step(token, None, y)[0]
        lc, lu = both[:4], both[4:]
        only_cond = model.step(token[:4], None, torch.zeros(4, dtype=torch.long))[0]
        only_uncond = model.step(token[:4])[0]
    check("the batched conditional half equals the conditional model alone", torch.allclose(lc, only_cond, atol=1e-6))
    check("the batched null half equals the unconditional model alone", torch.allclose(lu, only_uncond, atol=1e-6))

    print("\nsampling")
    for w in (0.0, 1.0, 3.0):
        seqs = sample_cfg(model, n=8, family_id=1, guidance_scale=w, max_length=32)
        check(f"w={w:g}: 8 sequences, residues only",
              len(seqs) == 8 and set("".join(seqs)) <= set("ACDEFGHIKLMNPQRSTVWY"))

    print("\ncheckpoint")
    torch.save({"config": model.config, "state_dict": model.state_dict()}, tmp / "cfg_rnn.pt")
    reloaded = load_cfg(tmp / "cfg_rnn.pt").eval()
    with torch.no_grad():
        check("save/load round-trips the weights and the config",
              torch.allclose(reloaded(x, y=torch.ones(4, dtype=torch.long))[0],
                             model(x, y=torch.ones(4, dtype=torch.long))[0], atol=1e-6)
              and reloaded.config == model.config)

    print("\nSMOKE TEST PASSED (model is UNTRAINED)")


if __name__ == "__main__":
    main()
