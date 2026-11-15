"""Minimal Phase-1 -> Phase-2 interface prototype for DTU 02456.

UNTRAINED prototype: demonstrates shapes, method names, and hidden states.
Do not use its outputs to evaluate real protein sequences.
"""

import torch
from torch import nn


class ProteinGRU(nn.Module):
    """Unidirectional, autoregressive GRU with inspectable prefix features."""

    def __init__(
        self,
        vocab_size: int = 23,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.lm_head = nn.Linear(hidden_dim, vocab_size)
        self.config = {
            "vocab_size": vocab_size,
            "embedding_dim": embedding_dim,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
        }

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """input_ids [B, T] -> logits [B, T, 23], hidden_states [B, T, H]."""
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError("input_ids must be a torch.long tensor of shape [B, T]")
        embedded = self.embedding(input_ids)
        hidden_states, _ = self.gru(embedded)
        logits = self.lm_head(hidden_states)
        return {"logits": logits, "hidden_states": hidden_states}

    def next_token_logits(self, prefix_ids: torch.Tensor) -> torch.Tensor:
        """Unpadded [B, T] prefixes ending at last token -> [B, 23]."""
        if prefix_ids.shape[1] == 0 or (prefix_ids[:, -1] == 0).any():
            raise ValueError("Pass nonempty, unpadded prefixes ending in a real token")
        return self.forward(prefix_ids)["logits"][:, -1, :]


def freeze_backbone(model: ProteinGRU) -> ProteinGRU:
    """Freeze pretrained generator weights for Phase-2 head training."""
    model.requires_grad_(False)
    model.eval()
    return model


def load_prototype_checkpoint(path: str, device: str = "cpu"):
    """Load only this prototype checkpoint format, including explicit config."""
    payload = torch.load(path, map_location=device, weights_only=True)
    model = ProteinGRU(**payload["config"])
    model.load_state_dict(payload["model_state_dict"])
    return model.to(device), payload
