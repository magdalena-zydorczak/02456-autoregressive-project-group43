"""End-to-end run of the classifier-free guidance pipeline on FAKE data.

Nothing here is a result. The point is to exercise our part of the project -
condition dropout, the two branches, the guidance sweep, the scoring - without
waiting for the group's trained LSTM (`02_RNN.ipynb`) or the classifier head from
`03_classifier.ipynb`. The data is synthetic, so the numbers say whether the
*plumbing* works, not whether the model is any good at proteins.

Fake families are separable by construction: each one draws most of its
residues from its own four-letter signature. That gives a ground-truth family
for every generated sequence, so guidance can be checked without trusting a
learned classifier at all.

    uv run python eval/demo_cfg_fake_data.py

Writes to data/fake/ and results/fake/, both gitignored.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from protgen.data import AA, FAMILIES, IGNORE_INDEX, ProteinDataset
from protgen.models.cfg import ConditionalRNNEncoder, drop_condition, sample_cfg

ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
DATA_DIR, OUT_DIR = ROOT / "data/fake", ROOT / "results/fake"
SIGNATURES = {"AcyP": "ACDE", "HPr": "KLMN", "HU": "STVW"}
SIGNATURE_SHARE = 0.7   # fraction of residues drawn from the family's own letters
N_TRAIN, N_VAL = 3000, 600
SCALES = [0.0, 1.0, 2.0, 3.0, 5.0, 10.0]
N_SAMPLES = 200


def make_fake_data(n, seed):
    """One row per sequence, `sequence,family`, like the real split."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        family = FAMILIES[rng.integers(len(FAMILIES))]
        signature = list(SIGNATURES[family])
        length = int(rng.integers(68, 128))     # the real split's range
        residues = [
            rng.choice(signature) if rng.random() < SIGNATURE_SHARE else rng.choice(list(AA))
            for _ in range(length)
        ]
        rows.append({"sequence": "".join(residues), "family": family})
    return pd.DataFrame(rows)


def ground_truth_family(sequence):
    """Which signature does this sequence use most? No learned model involved."""
    counts = [sum(c in SIGNATURES[f] for c in sequence) for f in FAMILIES]
    return int(np.argmax(counts))


def epoch_loss(model, loader, criterion, p, optimizer=None):
    """Mean per-token loss over one pass; trains when an optimizer is given."""
    train = optimizer is not None
    model.train() if train else model.eval()
    total, n = 0.0, 0
    for x, x_shifted, y, _ in loader:
        x, x_shifted, y = x.to(DEVICE), x_shifted.to(DEVICE), y.to(DEVICE)
        with torch.set_grad_enabled(train):
            logits, _ = model(x, y=drop_condition(y, p))
            loss = criterion(logits.reshape(-1, logits.shape[-1]), x_shifted.reshape(-1))
        if train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        counted = int((x_shifted != IGNORE_INDEX).sum())
        total += loss.item() * counted
        n += counted
    return total / n


@torch.no_grad()
def encode_all(frozen, X, bs=256):
    return torch.cat([frozen(X[i:i + bs].to(DEVICE))[1].cpu() for i in range(0, len(X), bs)])


def prefix_mask(data):
    pos = torch.arange(data.max_length)
    lengths = torch.tensor(data.lengths)
    return (pos >= 1) & (pos <= lengths[:, None] + 1)


def masked_loss(m, H, Y, M):
    loss = nn.functional.cross_entropy(
        m(H).reshape(-1, len(FAMILIES)), Y.reshape(-1), reduction="none")
    return (loss * M.reshape(-1)).sum() / M.sum()


@torch.no_grad()
def predict_family(frozen, eval_head, data, seqs):
    X = torch.stack([data.encode(s) for s in seqs]).to(DEVICE)
    _, h = frozen(X)
    last = torch.tensor([len(s) + 1 for s in seqs], device=DEVICE)
    return eval_head(h[torch.arange(len(seqs), device=DEVICE), last]).argmax(-1).cpu()


def main():
    (OUT_DIR / "sequences").mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    make_fake_data(N_TRAIN, seed=0).to_csv(DATA_DIR / "train.csv", index=False)
    make_fake_data(N_VAL, seed=1).to_csv(DATA_DIR / "val.csv", index=False)

    data_train = ProteinDataset(path_to_data=str(DATA_DIR / "train.csv"))
    data_val = ProteinDataset(path_to_data=str(DATA_DIR / "val.csv"))
    print(f"fake data: {repr(data_train)}")
    print(f"signatures: {SIGNATURES}, {SIGNATURE_SHARE:.0%} of residues from the family's own\n")

    train_loader = DataLoader(data_train, batch_size=64, shuffle=True)
    val_loader = DataLoader(data_val, batch_size=64)

    # the conditional generator: the group's LSTM (protgen.models.rnn) plus a family embedding;
    # on real data notebook 04 starts this from results/rnn.pt instead of from scratch
    torch.manual_seed(0)
    model = ConditionalRNNEncoder(
        vocab_size=data_train.vocab_size, emb_dim=32, hidden=128, num_classes=len(FAMILIES),
    ).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    p_uncond = 0.1

    print("training the conditional generator with condition dropout")
    for epoch in range(8):
        train_loss = epoch_loss(model, train_loader, criterion, p_uncond, optimizer)
        with torch.no_grad():
            val_loss = epoch_loss(model, val_loader, criterion, 0.0)
        print(f"  epoch {epoch}  train {train_loss:.4f}  val {val_loss:.4f}  ppl {np.exp(val_loss):.2f}")

    with torch.no_grad():
        nll_cond = epoch_loss(model, val_loader, criterion, 0.0)
        nll_uncond = epoch_loss(model, val_loader, criterion, 1.0)
    print(f"\n  val NLL conditional {nll_cond:.4f} (ppl {np.exp(nll_cond):.2f})")
    print(f"  val NLL null branch {nll_uncond:.4f} (ppl {np.exp(nll_uncond):.2f})")
    print("  the gap is the conditioning doing something\n")

    # the held-out head, as in 03_classifier: two heads on frozen null-branch features, disjoint
    # parameters. `eval_head` never guides anything, so it can score.
    print("training the scoring head on frozen null-branch features")
    frozen = model.eval().requires_grad_(False)
    H_train, H_val = encode_all(frozen, data_train.tokens), encode_all(frozen, data_val.tokens)
    mask_train, mask_val = prefix_mask(data_train), prefix_mask(data_val)
    Y_train = data_train.labels[:, None].expand(-1, data_train.max_length)
    Y_val = data_val.labels[:, None].expand(-1, data_val.max_length)

    torch.manual_seed(0)
    head = nn.Linear(H_train.shape[-1], len(FAMILIES)).to(DEVICE)
    torch.manual_seed(1)
    eval_head = nn.Linear(H_train.shape[-1], len(FAMILIES)).to(DEVICE)
    head_opt = torch.optim.Adam([*head.parameters(), *eval_head.parameters()], lr=1e-3)

    for epoch in range(5):
        perm = torch.randperm(len(H_train))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            H, Y, M = H_train[b].to(DEVICE), Y_train[b].to(DEVICE), mask_train[b].to(DEVICE)
            loss = masked_loss(head, H, Y, M) + masked_loss(eval_head, H, Y, M)
            head_opt.zero_grad()
            loss.backward()
            head_opt.step()

    with torch.no_grad():
        pred = eval_head(H_val.to(DEVICE)).argmax(-1).cpu()
        acc = ((pred == Y_val) & mask_val).sum() / mask_val.sum()
    print(f"  eval_head val accuracy over all prefixes {acc:.3f} (chance {1/len(FAMILIES):.3f})\n")

    torch.save({"head": head.state_dict(), "eval_head": eval_head.state_dict(),
                "hidden": H_train.shape[-1]}, OUT_DIR / "classifier_head.pt")

    # the guidance sweep
    target = data_train.fam_to_idx["HU"]
    print(f"classifier-free guidance towards {FAMILIES[target]} "
          f"(signature {SIGNATURES[FAMILIES[target]]})\n")

    rows = []
    torch.manual_seed(0)
    for w in SCALES:
        seqs = sample_cfg(model, n=N_SAMPLES, family_id=target, guidance_scale=w)
        pd.DataFrame({"sequence": seqs}).to_csv(
            OUT_DIR / "sequences" / f"cfg_w{w:g}.csv", index=False)
        kept = [s for s in seqs if s]
        signature_share = np.mean([
            sum(c in SIGNATURES[FAMILIES[target]] for c in s) / len(s) for s in kept])
        rows.append({
            "w": w,
            "mean length": np.mean([len(s) for s in kept]),
            "unique": f"{len(set(kept))}/{len(kept)}",
            "signature share": signature_share,
            "ground truth": np.mean([ground_truth_family(s) == target for s in kept]),
            "eval_head": (predict_family(frozen, eval_head, data_train, kept) == target)
                         .float().mean().item(),
        })

    table = pd.DataFrame(rows).set_index("w")
    print(table.round(3).to_string())
    table.to_csv(OUT_DIR / "guidance_sweep.csv")

    print(f"""
Reading the table
  signature share  fraction of residues from {FAMILIES[target]}'s own four letters.
                   {SIGNATURE_SHARE:.0%} is what the training data has; w=0 should sit near
                   the 3-family average, and rise with w.
  ground truth     fraction whose dominant signature is {FAMILIES[target]}'s. No learned
                   model in the loop - this is the fake data's own rule.
  eval_head        the same fraction as judged by the held-out head, the metric the real
                   runs will use. It should track the ground-truth column.
""")
    print("DEMO COMPLETE (fake data - not a result)")


if __name__ == "__main__":
    main()
