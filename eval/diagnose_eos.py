"""Does classifier guidance stop sequences from ending?

Guided samples at large lambda often run to the 127-residue cap. This script tests one
explanation: the guidance term lambda * log p(HU | prefix + token) is added to every candidate,
<EOS> included, and if the classifier scores "stop here" lower than "add a residue", a large
lambda pushes p(<EOS>) towards zero.

It reuses the sampler from protgen.models.rnn and the guidance hook from 03_classifier.ipynb, and
records, at every step where the unguided model would stop with some probability (> 0.05):

- p_eos_base:   p(<EOS>) from the LSTM alone
- p_eos_guided: p(<EOS>) after guidance
- eos_gap:      log p(HU | +<EOS>) - mean over residues of log p(HU | +residue)
                (negative means the classifier penalises stopping)

It runs two variants of the hook: `notebook` (as in 03_classifier.ipynb) and `eos_neutral`,
where <EOS> gets the expected guidance term under the base distribution, so guidance can no
longer push it up or down. If `eos_neutral` brings lengths back to normal at the same lambda,
<EOS> suppression is the cause.

    uv run python eval/diagnose_eos.py            # needs results/rnn.pt and classifier_head.pt
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from protgen.data import ProteinDataset
from protgen.models.rnn import BOS, EOS, PAD, RNNEncoder, decode

ROOT = Path(__file__).resolve().parents[1]
RESIDUES = slice(3, None)   # PAD, BOS, EOS come first in total_tokens


def load(device):
    ckpt = torch.load(ROOT / "results/rnn.pt", map_location=device)
    encoder = RNNEncoder(**ckpt["config"]).to(device)
    encoder.load_state_dict(ckpt["state_dict"])
    encoder.eval().requires_grad_(False)

    heads = torch.load(ROOT / "results/classifier_head.pt", map_location=device)
    num_classes = heads["head"]["weight"].shape[0]
    head, eval_head = nn.Linear(heads["hidden"], num_classes), nn.Linear(heads["hidden"], num_classes)
    head.load_state_dict(heads["head"]); eval_head.load_state_dict(heads["eval_head"])
    return encoder, head.to(device).eval(), eval_head.to(device).eval()


@torch.no_grad()
def sample(encoder, head, target, lam, variant, n, max_length, device):
    """rnn.sample with the 03_classifier guidance hook inlined, plus the <EOS> bookkeeping."""
    token = torch.full((n,), BOS, dtype=torch.long, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    state, out, stats = None, [], []

    for _ in range(max_length - 2):
        logits, _, state = encoder.step(token, state)
        B, V = logits.shape
        cand = torch.arange(V, device=device).repeat(B)
        wide = tuple(s.repeat_interleave(V, dim=1) for s in state)
        _, h_next, _ = encoder.step(cand, wide)
        logp_y = F.log_softmax(head(h_next), -1)[:, target].view(B, V)

        base = logits.softmax(-1)
        if variant == "eos_neutral":
            logp_y = logp_y.clone()
            logp_y[:, EOS] = (base * logp_y).sum(-1)
        guided = logits + lam * logp_y
        p_guided = guided.softmax(-1)

        active = ~done & (base[:, EOS] > 0.05)
        if active.any():
            gap = logp_y[:, EOS] - logp_y[:, RESIDUES].mean(-1)
            stats.append(torch.stack([base[active, EOS], p_guided[active, EOS], gap[active]], 1).cpu())

        token = torch.multinomial(p_guided, 1).squeeze(1)
        token = token.masked_fill(done, PAD)
        done |= token == EOS
        out.append(token)
        if done.all():
            break

    seqs = [decode(s) for s in torch.stack(out, 1)]
    stats = torch.cat(stats) if stats else torch.zeros(0, 3)
    return seqs, stats


@torch.no_grad()
def predict_family(encoder, eval_head, data, seqs, device):
    X = torch.stack([data.encode(s) for s in seqs]).to(device)
    _, h = encoder(X)
    last = torch.tensor([len(s) + 1 for s in seqs], device=device)
    return eval_head(h[torch.arange(len(seqs), device=device), last]).argmax(-1).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0, 1, 3, 10, 50, 100])
    parser.add_argument("--family", default="HU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(ROOT / "results/eos_diagnosis.csv"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = ProteinDataset(path_to_data=str(ROOT / "data/train.csv"))
    target = data.fam_to_idx[args.family]
    cap = data.max_length - 2
    encoder, head, eval_head = load(device)

    real = pd.read_csv(ROOT / "data/val.csv")
    real_len = real.sequence[real.family == args.family].str.len()
    print(f"device {device}; real {args.family} lengths: mean {real_len.mean():.1f}, "
          f"max {real_len.max()}, cap {cap}\n")

    rows = []
    for variant in ["notebook", "eos_neutral"]:
        for lam in args.lambdas:
            torch.manual_seed(args.seed)
            seqs, st = sample(encoder, head, target, lam, variant, args.n, data.max_length, device)
            L = pd.Series([len(s) for s in seqs])
            member = (predict_family(encoder, eval_head, data, seqs, device) == target).float().mean()
            rows.append({
                "variant": variant, "lambda": lam,
                "mean_len": L.mean(), "frac_at_cap": (L >= cap).mean(), "frac_empty": (L == 0).mean(),
                "frac_target": member.item(),
                "p_eos_base": st[:, 0].mean().item() if len(st) else float("nan"),
                "p_eos_guided": st[:, 1].mean().item() if len(st) else float("nan"),
                "eos_gap": st[:, 2].mean().item() if len(st) else float("nan"),
                "n_stop_steps": len(st),
            })
            print(pd.DataFrame(rows[-1:]).to_string(index=False, header=len(rows) == 1,
                                                     float_format=lambda v: f"{v:.3f}"), flush=True)

    table = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
