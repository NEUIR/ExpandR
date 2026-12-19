import argparse
import os
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_default_input() -> str:
    candidates = [
        REPO_ROOT / "data" / "echo-data" / "merge_data_80w.jsonl",
        REPO_ROOT / "data" / "merge_data_80w.jsonl",
        Path("data/echo-data/merge_data_80w.jsonl"),
        Path("ExpandR/data/merge_data_80w.jsonl"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


def random_split_data(
    input_path: str,
    out_path_1: str,
    out_path_2: str,
    n: int,
    seed: int = 42,
):
    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    rng = random.Random(seed)
    rng.shuffle(lines)

    for out_path in (out_path_1, out_path_2):
        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

    with open(out_path_1, "w", encoding="utf-8") as fout1, open(
        out_path_2, "w", encoding="utf-8"
    ) as fout2:
        for i, line in enumerate(lines):
            if i < n:
                fout1.write(line)
            else:
                fout2.write(line)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Randomly split merged echo training data into DPO (10w) and supervised (70w) subsets."
    )
    parser.add_argument(
        "--input",
        "--input_file",
        dest="input_file",
        type=str,
        default=None,
        help="Path to merged JSONL file (defaults to data/echo-data/merge_data_80w.jsonl).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=str(REPO_ROOT / "data" / "process_data"),
        help="Base output directory for dpo-data/split_10w.jsonl and supervised-data/split_70w.jsonl.",
    )
    parser.add_argument(
        "--dpo_output",
        type=str,
        default=None,
        help="Optional explicit output path for the DPO split (overrides --outdir/dpo-data/split_10w.jsonl).",
    )
    parser.add_argument(
        "--supervised_output",
        type=str,
        default=None,
        help="Optional explicit output path for the supervised split (overrides --outdir/supervised-data/split_70w.jsonl).",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=100000,
        help="Number of records allocated to the DPO split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible shuffling.",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    input_path = args.input_file or resolve_default_input()
    dpo_out = args.dpo_output or os.path.join(args.outdir, "dpo-data", "split_10w.jsonl")
    sup_out = args.supervised_output or os.path.join(
        args.outdir, "supervised-data", "split_70w.jsonl"
    )
    random_split_data(input_path, dpo_out, sup_out, args.sample_size, seed=args.seed)


if __name__ == "__main__":
    main()
