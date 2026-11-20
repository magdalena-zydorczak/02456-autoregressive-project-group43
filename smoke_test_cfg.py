"""Smoke test for the conditional GRU and classifier-free guidance.

Mirrors `notebooks/Phase1_GRU_Prototype_Code/phase2_smoke_test.py`: it checks
shapes, interfaces and the guidance arithmetic on an UNTRAINED model, so it
says nothing about sequence quality. Run it with the project environment:

    uv run python smoke_test_cfg.py
"""

import torch
from torch import nn

from protgen.data import FAMILIES
from protgen.models.cfg_gru import (
    EOS,
    NULL_FAMILY,
    RNNEncoder,
    load_checkpoint,
    sample,
    sample_cfg,
    save_checkpoint,
)

VOCAB, HIDDEN = 23, 64
torch.manual_seed(42)


def check(label: str, condition: bool) -> None:
    if not condition:
        raise AssertionError(label)
    print(f"  ok   {label}")


model = RNNEncoder(vocab_size=VOCAB, embedding_dim=32, hidden_dim=HIDDEN, num_layers=1)
model.eval()

print("shapes")
x = torch.randint(3, 23, (4, 10))
logits, h_all = model(x)
check("forward returns (logits [B,T,V], h_all [B,T,H])",
      logits.shape == (4, 10, VOCAB) and h_all.shape == (4, 10, HIDDEN))

step_logits, h_t, h_new = model.step(x[:, 0], None)
check("step returns (logits [N,V], h_t [N,H], h_new [L,N,H])",
      step_logits.shape == (4, VOCAB) and h_t.shape == (4, HIDDEN)
      and h_new.shape == (1, 4, HIDDEN))

print("\nstep agrees with forward")
with torch.no_grad():
    h = None
    for i in range(x.shape[1]):
        li, h_ti, h = model.step(x[:, i], h)
    check("rolled-out step logits match forward's last position",
          torch.allclose(li, logits[:, -1, :], atol=1e-5))
    check("h_t is the prefix feature the classifier head was trained on",
          torch.allclose(h_ti, h_all[:, -1, :], atol=1e-5))

print("\nconditioning")
with torch.no_grad():
    cond = model(x, torch.zeros(4, dtype=torch.long))[0]
    null = model(x, None)[0]
    explicit_null = model(x, torch.full((4,), NULL_FAMILY))[0]
check("no condition == the null condition (so 03_classifier.ipynb is unaffected)",
      torch.allclose(null, explicit_null, atol=1e-6))
check("a family changes the logits", not torch.allclose(cond, null, atol=1e-4))

print("\nthe classifier-guidance hook still works")
head = nn.Linear(HIDDEN, len(FAMILIES))


def guidance(lam, target=2):
    @torch.no_grad()
    def logit_fn(logits, h, i):
        B, V = logits.shape
        cand = torch.arange(V, device=logits.device).repeat(B)
        _, h_next, _ = model.step(cand, h.repeat_interleave(V, dim=1))
        logp_y = torch.log_softmax(head(h_next), -1)[:, target].view(B, V)
        return logits + lam * logp_y
    return logit_fn


guided = sample(model, n=4, logit_fn=guidance(3.0), max_residues=20)
check("sample() accepts the logit_fn hook", len(guided) == 4)

print("\nclassifier-free guidance arithmetic")
with torch.no_grad():
    token = torch.full((8,), 5, dtype=torch.long)
    y = torch.cat([torch.zeros(4, dtype=torch.long), torch.full((4,), NULL_FAMILY)])
    both, _, _ = model.step(token, None, y)
    lc, lu = both[:4], both[4:]
    only_cond = model.step(token[:4], None, torch.zeros(4, dtype=torch.long))[0]
    only_uncond = model.step(token[:4], None, None)[0]
check("the batched conditional half equals the conditional model alone",
      torch.allclose(lc, only_cond, atol=1e-6))
check("the batched null half equals the unconditional model alone",
      torch.allclose(lu, only_uncond, atol=1e-6))
check("w=0 recovers the unconditional logits",
      torch.allclose(lu + 0.0 * (lc - lu), lu, atol=1e-6))
check("w=1 recovers the conditional logits",
      torch.allclose(lu + 1.0 * (lc - lu), lc, atol=1e-6))

print("\nsampling")
for w in (0.0, 1.0, 3.0):
    seqs = sample_cfg(model, n=8, family_id=1, guidance_scale=w, max_residues=30)
    residues = set("".join(seqs))
    check(f"w={w:g}: {len(seqs)} sequences, residues only",
          len(seqs) == 8 and residues <= set("ACDEFGHIKLMNPQRSTVWY"))
check("an unconditional sample runs too", len(sample(model, n=4, max_residues=20)) == 4)

print("\ncheckpoint")
save_checkpoint(model, "/tmp/rnn_smoke.pt")
reloaded = load_checkpoint("/tmp/rnn_smoke.pt")
with torch.no_grad():
    check("save/load round-trips the weights and the config",
          torch.allclose(reloaded(x)[0], logits, atol=1e-6)
          and reloaded.config == model.config)

print("\nSMOKE TEST PASSED (model is UNTRAINED)")
