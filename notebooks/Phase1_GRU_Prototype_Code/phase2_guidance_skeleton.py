"""Illustrative 20-amino-acid candidate scoring, NOT final generation.

EOS, sampling policy, stopping and biological evaluation are deliberately
out of scope for this early interface smoke test.
"""

import torch


def score_amino_acids(model, classifier, prefix_ids, family_id: int, guidance_strength: float):
    """Return candidate IDs [20] and guided probabilities [20] for a single prefix.

    prefix_ids: [1, T], starts with BOS (ID 1), no trailing PAD.
    classifier: maps the last prefix hidden state [N, H] -> [N, 3].
    family_id: 0=AcyP, 1=HPr, 2=HU.
    """
    if prefix_ids.ndim != 2 or prefix_ids.shape[0] != 1:
        raise ValueError("This simple demo expects a single prefix of shape [1, T]")
    if family_id not in (0, 1, 2):
        raise ValueError("family_id must be 0, 1, or 2")

    model.eval()
    classifier.eval()
    with torch.no_grad():
        # AA token IDs from the course repository: 3 through 22 inclusive.
        candidates = torch.arange(3, 23, device=prefix_ids.device)
        generator_scores = torch.log_softmax(
            model.next_token_logits(prefix_ids), dim=-1
        )[0, candidates]

        # Each candidate yields a different completed prefix.
        repeated = prefix_ids.expand(20, -1)
        candidate_prefixes = torch.cat((repeated, candidates[:, None]), dim=1)
        last_hidden = model(candidate_prefixes)["hidden_states"][:, -1, :]
        family_scores = torch.log_softmax(classifier(last_hidden), dim=-1)[:, family_id]

        scores = generator_scores + guidance_strength * family_scores
        probabilities = torch.softmax(scores, dim=0)
    return candidates, probabilities
