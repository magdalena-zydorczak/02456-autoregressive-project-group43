"""Run with: .venv/bin/python phase2_smoke_test.py"""

import torch
from torch import nn

from phase1_gru_stub import ProteinGRU, freeze_backbone
from phase2_guidance_skeleton import score_amino_acids


def main() -> None:
    torch.manual_seed(42)
    model = ProteinGRU()

    # Repository IDs: PAD=0, BOS=1, EOS=2, M=13, I=10, K=11, Q=16.
    inputs = torch.tensor([[1, 13, 10, 11, 11, 16],
                           [1, 13, 10, 11, 11, 16]], dtype=torch.long)
    output = model(inputs)
    print("Input IDs:", tuple(inputs.shape))
    print("Next-token logits (all positions):", tuple(output["logits"].shape))
    print("Prefix hidden states:", tuple(output["hidden_states"].shape))
    print("Next-token logits (last position):", tuple(model.next_token_logits(inputs).shape))

    assert output["logits"].shape == (2, 6, 23)
    assert output["hidden_states"].shape == (2, 6, 64)
    assert torch.allclose(model.next_token_logits(inputs), output["logits"][:, -1, :])

    # Phase 2 trains only this head; it is random here.
    freeze_backbone(model)
    classifier = nn.Linear(64, 3)
    predicted = classifier(output["hidden_states"][:, -1, :].detach())
    assert predicted.shape == (2, 3)
    print("Illustrative family logits:", tuple(predicted.shape))
    assert not any(parameter.requires_grad for parameter in model.parameters())

    # Demonstrate that classifier-guided candidate scoring can call the interface.
    candidates, guided_probs = score_amino_acids(
        model, classifier, inputs[:1], family_id=1, guidance_strength=2.0
    )
    assert candidates.shape == guided_probs.shape == (20,)
    assert torch.isfinite(guided_probs).all()
    assert torch.allclose(guided_probs.sum(), torch.tensor(1.0), atol=1e-6)
    print("Candidate amino-acid IDs:", tuple(candidates.shape))
    print("Guided probability vector:", tuple(guided_probs.shape))
    print("Probability sum:", round(float(guided_probs.sum()), 6))
    print("SMOKE TEST PASSED (model is UNTRAINED)")


if __name__ == "__main__":
    main()
