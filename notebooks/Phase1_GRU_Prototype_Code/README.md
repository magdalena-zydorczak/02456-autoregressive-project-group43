# Phase 1 -> Phase 2: early GRU interface prototype

**Status:** UNTRAINED prototype. This archive is a starter contract for parallel team development; it is not a scientifically evaluated model and not the final Phase 1 deliverable.

## Quick start in the existing course repository

1. Extract these files into the repository root (`~/Desktop/02456-autoregressive-project/`), alongside `pyproject.toml`.
2. Run: `.venv/bin/python phase2_smoke_test.py`
3. Expected last line: `SMOKE TEST PASSED (model is UNTRAINED)`.

Only the CPU PyTorch installation already present on the user's laptop is needed. You do not need to run `uv sync` or download ESMFold to run this prototype.

**Included checkpoint:** `untrained_gru_checkpoint.pt` was created with a deterministic seed (42). It exists only to test model loading. Load it with `from phase1_gru_stub import load_prototype_checkpoint` and `model, metadata = load_prototype_checkpoint("untrained_gru_checkpoint.pt")`; `metadata["trained"]` is `False`.

## Model contract v0.1

- Model: `from phase1_gru_stub import ProteinGRU`
- Construction: `model = ProteinGRU(vocab_size=23, embedding_dim=32, hidden_dim=64, num_layers=1)`
- `model(input_ids)` where `input_ids` is a `torch.long` tensor `[B,T]` -> `{"logits": [B,T,23], "hidden_states": [B,T,64]}`
- `model.next_token_logits(prefix_ids)` where `prefix_ids` is a nonempty, unpadded `[B,T]` tensor -> `[B,23]` logits for the next token
- Freeze with `freeze_backbone(model)` before training the three-class head
- To classify `BOS + residues_1 ... residues_i`, use the hidden state **after consuming residue i**: `hidden_states[:, -1, :]` for an unpadded prefix
- On full padded training batches, mask PAD/BOS/EOS positions for the family-classifier objective and ignore `target == -1` for next-token loss.

Token IDs are inherited from the public course repository: `PAD=0, BOS=1, EOS=2`, twenty canonical amino acids IDs `3..22`. Family IDs are `AcyP=0, HPr=1, HU=2`.

## What the Phase 2 teammate can do now

- Implement `nn.Linear(64,3)` or a small MLP head.
- Prepare prefix-aware classifier training and evaluation using the course `ProteinDataset`.
- Build the 20-amino-acid candidate scoring loop: for candidate token `a`, append `a`, run the GRU, classify the last hidden state, combine scores with generator log probabilities.
- Write unit tests for shapes, freezing, candidate scoring and padding behavior.

## What cannot be claimed yet

- The checkpoint is **randomly initialized**; its predictions and family scores have no scientific significance.
- Embedding and hidden dimensions can change after training; the **names and tensor semantics** are what this sketch freezes. A changed hidden dimension requires updating the classifier head constructor.
- The guidance example only scores the 20 amino acids; EOS handling, sequence stopping, generation length policy, calibration, and evaluation are to be agreed before final generation experiments.

## Handoff checklist for the final trained release

- Frozen architecture + full `config`; trained `state_dict` and model load method
- Tokenizer/version, family mapping, special tokens
- Validation NLL/perplexity; best checkpoint and seed; training script
- A tested next-token and prefix-feature interface
- Generated samples in the course evaluation CSV format
- A note on pad masks, EOS rules, and limitations

Source: https://github.com/Christianhvilshoej/02456-autoregressive-project (repository's `ProteinDataset` API and fixed token IDs). Assignment: 02456 Project 2, Phase 1 and Phase 2.
