"""Create or inspect an intentionally UNTRAINED prototype state_dict checkpoint."""

import torch
from phase1_gru_stub import ProteinGRU, load_prototype_checkpoint


def create_untrained(path="untrained_gru_checkpoint.pt"):
    torch.manual_seed(42)
    model = ProteinGRU()
    payload = {
        "format_version": "phase1-interface-v0.1",
        "model_status": "UNTRAINED_RANDOM_INITIALIZATION",
        "trained": False,
        "config": model.config,
        "model_state_dict": model.state_dict(),
        "token_ids": {"PAD": 0, "BOS": 1, "EOS": 2},
        "family_ids": {"AcyP": 0, "HPr": 1, "HU": 2},
    }
    torch.save(payload, path)
    return path


if __name__ == "__main__":
    path = create_untrained()
    restored, metadata = load_prototype_checkpoint(path)
    print("Saved and loaded:", path)
    print("Model status:", metadata["model_status"])
    print("Model config:", metadata["config"])
