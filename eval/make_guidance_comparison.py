"""Collect both guidance sweeps, the baseline and the controls into one CSV for `eval.py`.

`eval.py` groups by a `setting` column, so one file holding every setting gives one summary row
each, scored against the same reference in the same run.

    uv run python eval/make_guidance_comparison.py
    uv run python eval/eval.py --samples results/sequences/guidance_comparison_100.csv

Two pairs of controls. `eval/make_controls.py` draws from every family, which is the right control
for an unconditional model. Every guided set here targets one family, and a set conditioned on a
family is bound to sit closer to that family's training proteins than to a three-family mixture,
so the family-matched pair is what the guided sets are read against: real HU proteins from
data/test.csv, which no model trained on, and the same proteins with their residues permuted.

`--num` is the sequences per setting, 100 by default because that is what `03_classifier.ipynb`
samples per lambda. Some metrics depend on the size of the set, so every setting is cut to the
same number rather than contributing everything it has.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEQUENCES = ROOT / "results/sequences"
FAMILY = "HU"   # the family both sweeps target

# setting name -> the CSV the notebooks wrote
SOURCES = {
    **{f"cfg_w{w:g}": f"generated_sequences_cfg_w{w:g}.csv" for w in [0, 1, 2, 3, 5, 10]},
    **{f"classifier_lambda{l:g}": f"guided_lambda{l:g}.csv" for l in [0, 1, 3, 10, 50, 100]},
    "rnn_unguided": "generated_sequences_rnn_unguided.csv",
    "control_real": "control_real.csv",
    "control_shuffled": "control_shuffled.csv",
}


def family_controls(num, seed):
    """Real and shuffled proteins of the target family, as two `(name, sequences)` pairs."""
    test = pd.read_csv(ROOT / "data/test.csv")
    held_out = test.loc[test.family == FAMILY, "sequence"].tolist()
    if not held_out:
        raise SystemExit(f"no {FAMILY} proteins in data/test.csv")
    rng = np.random.default_rng(seed)
    real = list(rng.choice(held_out, size=min(num, len(held_out)), replace=False))
    # Permuting each sequence holds its length and composition fixed, so the gap between the two
    # controls comes from residue order alone - the same construction make_controls.py uses.
    shuffled = ["".join(rng.permutation(list(sequence))) for sequence in real]
    print(f"{len(held_out)} {FAMILY} proteins in data/test.csv -> {len(real)} sampled")
    return [(f"control_real_{FAMILY}", real), (f"control_shuffled_{FAMILY}", shuffled)]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num", type=int, default=100, help="sequences per setting (default: 100)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the family controls")
    parser.add_argument("--out", help="output CSV (default: results/sequences/"
                                      "guidance_comparison_<num>.csv)")
    args = parser.parse_args()

    frames, missing = [], []
    for setting, filename in SOURCES.items():
        path = SEQUENCES / filename
        if not path.exists():
            missing.append(f"{setting} ({filename})")
            continue
        table = pd.read_csv(path).head(args.num)[["sequence"]]
        table["setting"] = setting
        frames.append(table)
        if len(table) < args.num:
            print(f"note: {setting} has only {len(table)} sequences, asked for {args.num}")

    for setting, sequences in family_controls(args.num, args.seed):
        frames.append(pd.DataFrame({"sequence": sequences, "setting": setting}))

    if missing:
        # A set that has not been sampled yet is normal while the notebooks are still being run,
        # so name it and carry on rather than failing the whole comparison.
        print("missing, skipped: " + ", ".join(missing))
    if not frames:
        raise SystemExit("nothing to compare: run the notebooks and eval/make_controls.py first")

    out = Path(args.out) if args.out else SEQUENCES / f"guidance_comparison_{args.num}.csv"
    combined = pd.concat(frames, ignore_index=True)
    combined["sequence"] = combined["sequence"].fillna("")
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False)
    print(f"\nwrote {out.relative_to(ROOT).as_posix()}")
    print(combined.setting.value_counts(sort=False).to_string())


if __name__ == "__main__":
    main()
