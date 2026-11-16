"""Conditional autoregressive GRU over protein sequences.

This is the Phase-1 interface prototype (`notebooks/Phase1_GRU_Prototype_Code/
phase1_gru_stub.py`) with one addition: the generator can be conditioned on the
protein family, which is what classifier-free guidance needs. Everything else -
the embedding with `padding_idx=0`, the unidirectional GRU, the linear language
model head - is unchanged.

The names and tensor shapes are the ones `notebooks/03_classifier.ipynb`
already imports, so classifier guidance keeps working against this module:

    RNNEncoder(**config)   forward(x) -> (logits, h_all)        h_all: (B, T, hidden)
                           step(token, h) -> (logits, h_t, h_new)
    sample(model, n, ...)  sampler accepting a `logit_fn` hook

Token ids are the fixed course vocabulary (`protgen.data`): PAD=0, BOS=1,
EOS=2, the twenty residues 3..22. Family ids are AcyP=0, HPr=1, HU=2, and id 3
is a learned *null* condition - feeding it turns the same network into the
unconditional model that guidance compares against. Calls that pass no family
get the null condition, which is why `03_classifier.ipynb` needs no changes.
"""

import torch
from torch import nn

from protgen.data import AA, FAMILIES, special_tokens

PAD, BOS, EOS = 0, 1, 2
NULL_FAMILY = len(FAMILIES)  # 3: the learned "no condition" embedding
FIRST_AA, LAST_AA = len(special_tokens), len(special_tokens) + len(AA) - 1  # 3, 22
MAX_RESIDUES = 127  # the longest sequence in the frozen split


class RNNEncoder(nn.Module):
    """Unidirectional GRU language model, optionally conditioned on the family."""

    def __init__(
        self,
        vocab_size: int = 23,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        num_layers: int = 1,
        num_classes: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        # One row per family plus one for the null condition.
        self.family_embedding = nn.Embedding(num_classes + 1, embedding_dim)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.lm_head = nn.Linear(hidden_dim, vocab_size)
        self.config = {
            "vocab_size": vocab_size,
            "embedding_dim": embedding_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "num_classes": num_classes,
            "dropout": dropout,
        }

    def _family_ids(self, y, batch_size: int, device) -> torch.Tensor:
        """Normalise the condition to a `[B]` long tensor; `None` -> the null id."""
        if y is None:
            return torch.full((batch_size,), NULL_FAMILY, dtype=torch.long, device=device)
        if isinstance(y, int):
            return torch.full((batch_size,), y, dtype=torch.long, device=device)
        y = y.to(device=device, dtype=torch.long)
        if y.ndim == 0:
            y = y.expand(batch_size)
        if y.shape[0] != batch_size:
            raise ValueError(f"condition has batch {y.shape[0]}, expected {batch_size}")
        return y

    def forward(self, x: torch.Tensor, y=None) -> tuple[torch.Tensor, torch.Tensor]:
        """`x` [B, T] -> logits [B, T, vocab], hidden states [B, T, hidden].

        The family embedding is added to every token embedding, so each position
        sees the condition and the prefix features stay `[B, T, hidden]` - the
        shape the classifier head in `03_classifier.ipynb` was trained on.
        """
        if x.ndim != 2 or x.dtype != torch.long:
            raise ValueError("x must be a torch.long tensor of shape [B, T]")
        family = self._family_ids(y, x.shape[0], x.device)
        embedded = self.embedding(x) + self.family_embedding(family)[:, None, :]
        h_all, _ = self.gru(embedded)
        return self.lm_head(h_all), h_all

    def step(self, token: torch.Tensor, h=None, y=None):
        """One token on from state `h`.

        `token` [N] long, `h` [layers, N, hidden] or None -> logits [N, vocab],
        `h_t` [N, hidden] (the top-layer state after consuming `token`, i.e. the
        prefix feature the classifier head reads) and `h_new` [layers, N, hidden]
        to carry on the recurrence with.
        """
        if token.ndim != 1 or token.dtype != torch.long:
            raise ValueError("token must be a torch.long tensor of shape [N]")
        family = self._family_ids(y, token.shape[0], token.device)
        embedded = self.embedding(token) + self.family_embedding(family)
        out, h_new = self.gru(embedded[:, None, :], h)
        h_t = out[:, 0, :]
        return self.lm_head(h_t), h_t, h_new

    def next_token_logits(self, prefix_ids: torch.Tensor, y=None) -> torch.Tensor:
        """Unpadded `[B, T]` prefixes -> `[B, vocab]` logits for the next token."""
        if prefix_ids.shape[1] == 0 or (prefix_ids[:, -1] == PAD).any():
            raise ValueError("Pass nonempty, unpadded prefixes ending in a real token")
        return self.forward(prefix_ids, y)[0][:, -1, :]


def freeze_backbone(model: RNNEncoder) -> RNNEncoder:
    """Freeze the generator before training a head on its features."""
    model.requires_grad_(False)
    model.eval()
    return model


def save_checkpoint(model: RNNEncoder, path: str) -> None:
    """Write `{"config", "state_dict"}` so the architecture travels with the weights."""
    torch.save({"config": model.config, "state_dict": model.state_dict()}, path)


def load_checkpoint(path: str, device: str = "cpu") -> RNNEncoder:
    """Load a checkpoint written by `save_checkpoint`."""
    payload = torch.load(path, map_location=device, weights_only=True)
    model = RNNEncoder(**payload["config"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device)


def decode(token_ids) -> str:
    """Token ids -> a residue string, dropping BOS/EOS/PAD like `ProteinDataset.decode`."""
    return "".join(AA[int(t) - FIRST_AA] for t in token_ids if FIRST_AA <= int(t) <= LAST_AA)


def _mask_invalid(logits: torch.Tensor) -> torch.Tensor:
    """Forbid sampling PAD and BOS; a residue or EOS is all that may come next."""
    logits = logits.clone()
    logits[:, PAD] = -torch.inf
    logits[:, BOS] = -torch.inf
    return logits


@torch.no_grad()
def sample(
    model: RNNEncoder,
    n: int = 100,
    y=None,
    logit_fn=None,
    temperature: float = 1.0,
    max_residues: int = MAX_RESIDUES,
    device=None,
) -> list[str]:
    """Sample `n` sequences, one token at a time, starting from BOS.

    `logit_fn(logits, h, i)` is the guidance hook `03_classifier.ipynb` uses: it
    receives the next-token logits, the hidden state *before* the candidate
    token (so a hook can score every candidate with `model.step`) and the step
    index, and returns adjusted logits. `y` conditions the generator; left out,
    the null condition makes this the unconditional sampler.
    """
    model.eval()
    device = device or next(model.parameters()).device

    token = torch.full((n,), BOS, dtype=torch.long, device=device)
    h = None
    alive = torch.ones(n, dtype=torch.bool, device=device)
    sequences: list[list[int]] = [[] for _ in range(n)]

    for i in range(max_residues):
        logits, _, h = model.step(token, h, y)
        if logit_fn is not None:
            logits = logit_fn(logits, h, i)
        probs = torch.softmax(_mask_invalid(logits) / temperature, dim=-1)
        token = torch.multinomial(probs, 1)[:, 0]
        # A finished sequence keeps EOS as its input so its state stops moving.
        token = torch.where(alive, token, torch.full_like(token, EOS))
        alive = alive & (token != EOS)
        for j in torch.nonzero(alive, as_tuple=False)[:, 0].tolist():
            sequences[j].append(int(token[j]))
        if not alive.any():
            break

    return [decode(s) for s in sequences]


@torch.no_grad()
def sample_cfg(
    model: RNNEncoder,
    n: int = 100,
    family_id: int = 0,
    guidance_scale: float = 1.0,
    temperature: float = 1.0,
    max_residues: int = MAX_RESIDUES,
    device=None,
) -> list[str]:
    """Classifier-free guidance: sample `n` sequences of family `family_id`.

    At every step the same network is run twice, once on the family and once on
    the null condition, and the two logits are combined

        logits = logits_uncond + w * (logits_cond - logits_uncond)

    so `w=0` is the unconditional model, `w=1` the plain conditional one, and
    `w>1` sharpens towards the family. The two runs are one batch of `2n`, with
    the conditional half first, so this costs one model call per step.
    """
    if family_id not in range(len(FAMILIES)):
        raise ValueError(f"family_id must be one of {list(range(len(FAMILIES)))}")
    model.eval()
    device = device or next(model.parameters()).device

    y = torch.cat([
        torch.full((n,), family_id, dtype=torch.long, device=device),
        torch.full((n,), NULL_FAMILY, dtype=torch.long, device=device),
    ])
    token = torch.full((2 * n,), BOS, dtype=torch.long, device=device)
    h = None
    alive = torch.ones(n, dtype=torch.bool, device=device)
    sequences: list[list[int]] = [[] for _ in range(n)]

    for _ in range(max_residues):
        logits, _, h = model.step(token, h, y)
        cond, uncond = logits[:n], logits[n:]
        guided = uncond + guidance_scale * (cond - uncond)
        probs = torch.softmax(_mask_invalid(guided) / temperature, dim=-1)
        drawn = torch.multinomial(probs, 1)[:, 0]
        drawn = torch.where(alive, drawn, torch.full_like(drawn, EOS))
        alive = alive & (drawn != EOS)
        for j in torch.nonzero(alive, as_tuple=False)[:, 0].tolist():
            sequences[j].append(int(drawn[j]))
        if not alive.any():
            break
        # Both halves are fed the same token: one sequence, two conditions.
        token = drawn.repeat(2)

    return [decode(s) for s in sequences]
