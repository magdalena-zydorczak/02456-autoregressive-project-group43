"""Classifier-free guidance on top of the group's LSTM (`protgen.models.rnn`).

`ConditionalRNNEncoder` is `rnn.RNNEncoder` plus one table: a family embedding
added to every token embedding. Everything else - `embed`, `lstm`, `l_out`, the
constructor arguments, the `(h, c)` state, the `forward` / `step` outputs - is
inherited unchanged, so:

- `rnn.sample(model, ...)` and the classifier-guidance hook in
  `03_classifier.ipynb` run on this model as they are. A call without a family
  gets the null condition, which makes it the unconditional generator.
- `from_unconditional("results/rnn.pt")` starts from the weights
  `02_RNN.ipynb` trains. The family table is initialised to zero, so before any
  fine-tuning every condition gives exactly the group's unconditional model.

Family ids are AcyP=0, HPr=1, HU=2; id 3 (`NULL_FAMILY`) is the learned null
condition used for the unconditional branch.
"""

import torch
from torch import nn

from ..data import FAMILIES
from .rnn import BOS, EOS, PAD, RNNEncoder, decode

NULL_FAMILY = len(FAMILIES)  # 3


class ConditionalRNNEncoder(RNNEncoder):
    """The group's LSTM, conditioned on the protein family."""

    def __init__(self, *args, num_classes=len(FAMILIES), **kwargs):
        super().__init__(*args, **kwargs)
        self.config["num_classes"] = num_classes
        emb_dim = self.embed.embedding_dim
        # one row per family plus the null row; zero means "no effect yet"
        self.family_embed = nn.Embedding(num_classes + 1, emb_dim)
        nn.init.zeros_(self.family_embed.weight)

    def _family(self, y, batch_size, device):
        """Condition as a [B] long tensor; None -> the null id."""
        if y is None:
            y = NULL_FAMILY
        if isinstance(y, int):
            return torch.full((batch_size,), y, dtype=torch.long, device=device)
        y = y.to(device=device, dtype=torch.long)
        return y.expand(batch_size) if y.ndim == 0 else y

    # same signature as RNNEncoder.forward, with the family as an extra keyword
    def forward(self, x, state=None, y=None):
        emb = self.embed(x) + self.family_embed(self._family(y, x.shape[0], x.device))[:, None]
        h_all, _ = self.lstm(emb, state)
        return self.l_out(h_all), h_all

    # same signature as RNNEncoder.step, so rnn.sample and the guidance hook work
    def step(self, token, state=None, y=None):
        emb = self.embed(token) + self.family_embed(self._family(y, token.shape[0], token.device))
        h_all, new_state = self.lstm(emb.unsqueeze(1), state)
        return self.l_out(h_all[:, 0]), h_all[:, 0], new_state


def from_unconditional(path, device="cpu", num_classes=len(FAMILIES)):
    """Start from a checkpoint written by `02_RNN.ipynb` (`results/rnn.pt`)."""
    ckpt = torch.load(path, map_location=device)
    model = ConditionalRNNEncoder(**ckpt["config"], num_classes=num_classes)
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    if unexpected or set(missing) != {"family_embed.weight"}:
        raise ValueError(f"not an rnn.RNNEncoder checkpoint: missing {missing}, unexpected {unexpected}")
    return model.to(device)


def load_cfg(path, device="cpu"):
    """Load a checkpoint saved as {"config", "state_dict", ...}, like 02_RNN.ipynb does."""
    ckpt = torch.load(path, map_location=device)
    model = ConditionalRNNEncoder(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device)


def drop_condition(y, p):
    """Replace a fraction `p` of the family ids with the null id (condition dropout)."""
    drop = torch.rand(y.shape, device=y.device) < p
    return torch.where(drop, torch.full_like(y, NULL_FAMILY), y)


@torch.no_grad()
def sample_cfg(model, n=100, family_id=0, guidance_scale=1.0, max_length=129, temperature=1.0):
    """Classifier-free guided sampling, written like `rnn.sample`.

        logits = logits_uncond + w * (logits_cond - logits_uncond)

    `w=0` is the unconditional model, `w=1` the conditional one, `w>1` sharpens
    towards the family. Both branches run as one batch of 2n (conditional half
    first) and receive the same sampled token.
    """
    if family_id not in range(len(FAMILIES)):
        raise ValueError(f"family_id must be one of {list(range(len(FAMILIES)))}")
    model.eval()
    device = next(model.parameters()).device
    y = torch.cat([torch.full((n,), family_id, dtype=torch.long, device=device),
                   torch.full((n,), NULL_FAMILY, dtype=torch.long, device=device)])
    token = torch.full((n,), BOS, dtype=torch.long, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    state, out = None, []

    for _ in range(max_length - 2):                     # no BOS and EOS tokens
        logits, _, state = model.step(token.repeat(2), state, y)
        cond, uncond = logits[:n], logits[n:]
        guided = uncond + guidance_scale * (cond - uncond)
        token = torch.multinomial((guided / temperature).softmax(-1), 1).squeeze(1)
        token = token.masked_fill(done, PAD)            # fill with PAD once EOS is reached
        done |= token == EOS
        out.append(token)
        if done.all():
            break

    return [decode(seq) for seq in torch.stack(out, dim=1)]
