import argparse
import json
import os
import random
from typing import Tuple

import numpy as np
import torch
from tqdm import tqdm

try:
    from flagmodel import FlagModel
    from generator.promptor import Promptor
except ImportError:
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from flagmodel import FlagModel
    from generator.promptor import Promptor


def compute_rrf_rewards(
    posi_dot_product_scores: torch.Tensor,
    answ_dot_product_scores: torch.Tensor,
) -> Tuple[torch.Tensor, int, int]:
    """Compute Reciprocal Rank Fusion (RRF) rewards for candidate query expansions.

    Returns ``(r_final, most_relevant_idx, least_relevant_idx)`` where
    ``r_final = 1 / posi_ranks + 1 / answ_ranks`` (1-indexed ranks).
    """
    device = posi_dot_product_scores.device
    posi_sorted_indices = torch.argsort(posi_dot_product_scores, descending=True)
    answ_sorted_indices = torch.argsort(answ_dot_product_scores, descending=True)

    posi_ranks = torch.zeros_like(posi_sorted_indices)
    answ_ranks = torch.zeros_like(answ_sorted_indices)

    posi_ranks[posi_sorted_indices] = torch.arange(
        1, len(posi_dot_product_scores) + 1, device=device, dtype=posi_ranks.dtype
    )
    answ_ranks[answ_sorted_indices] = torch.arange(
        1, len(answ_dot_product_scores) + 1, device=device, dtype=answ_ranks.dtype
    )

    r_rank = 1.0 / posi_ranks.float()
    r_ans = 1.0 / answ_ranks.float()
    r_final = r_rank + r_ans

    r_final_np = r_final.detach().cpu().numpy()
    most_relevant_idx = int(np.argmax(r_final_np))
    least_relevant_idx = int(np.argmin(r_final_np))
    return r_final, most_relevant_idx, least_relevant_idx


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default=None)
    parser.add_argument(
        "--outdir",
        type=str,
        required=True,
        help="Directory containing query_posi_doc32_ans.jsonl and output DPO files.",
    )
    parser.add_argument(
        "--task_type",
        type=str,
        default="q2d",
        help="Prompt task type (e.g., q2d).",
    )
    parser.add_argument(
        "--output_filename",
        type=str,
        default="dpo_data.jsonl",
        help="Output DPO JSONL filename inside --outdir (matches gen_dpo_data.sh).",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=30000,
        help="Maximum number of DPO preference pairs to sample.",
    )
    parser.add_argument(
        "--score_threshold",
        type=float,
        default=0.6,
        help="Minimum combined dot-product score required to retain a query.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def construct_dpo_dataset(args) -> str:
    random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    model = FlagModel(args.model_name_or_path, pooling_method="mean", use_fp16=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_file = os.path.join(args.outdir, "query_posi_doc32_ans.jsonl")
    raw_dpo_file = os.path.join(args.outdir, "dpo-data-raw.jsonl")
    output_file = os.path.join(args.outdir, args.output_filename)

    prompter = Promptor(task=args.task_type)

    with open(input_file, "r", encoding="utf-8") as f_in, open(
        raw_dpo_file, "w", encoding="utf-8"
    ) as f_out:
        for line in tqdm(f_in, desc="Processing Passages"):
            data = json.loads(line)
            query = data["query"]
            positive = data["positive"]
            docs = data["passages"]
            answer = data["answer"]

            if answer == "":
                continue

            if len(docs) != 32:
                print(f"Warning: Passage contains {len(docs)} docs, expected 32.")
                continue

            with torch.no_grad():
                positive_embedding = model.encode_corpus([positive], max_length=512)
                answer_embedding = model.encode_corpus([answer], max_length=512)
                docs_embeddings = model.encode_queries(docs, batch_size=32, max_length=512)

                if isinstance(positive_embedding, np.ndarray):
                    positive_embedding = torch.tensor(positive_embedding, device=device)
                else:
                    positive_embedding = positive_embedding.to(device)
                if isinstance(answer_embedding, np.ndarray):
                    answer_embedding = torch.tensor(answer_embedding, device=device)
                else:
                    answer_embedding = answer_embedding.to(device)
                if isinstance(docs_embeddings, np.ndarray):
                    docs_embeddings = torch.tensor(docs_embeddings, device=device)
                else:
                    docs_embeddings = docs_embeddings.to(device)

                positive_embedding = positive_embedding.expand(docs_embeddings.size(0), -1)
                answer_embedding = answer_embedding.expand(docs_embeddings.size(0), -1)

                # sim(.)
                posi_dot_product_scores = torch.sum(positive_embedding * docs_embeddings, dim=1)
                answ_dot_product_scores = torch.sum(answer_embedding * docs_embeddings, dim=1)

                # filter
                dot_product_scores = posi_dot_product_scores + answ_dot_product_scores
                max_score, _ = torch.max(dot_product_scores, dim=0)
                if max_score < args.score_threshold:
                    continue

                _, most_relevant_idx, least_relevant_idx = compute_rrf_rewards(
                    posi_dot_product_scores, answ_dot_product_scores
                )

                most_relevant_doc = docs[most_relevant_idx]
                least_relevant_doc = docs[least_relevant_idx]

                prompt = prompter.build_prompt(query)
                out_data = {
                    "conversations": [
                        {
                            "from": "human",
                            "value": prompt,
                        }
                    ],
                    "chosen": {
                        "from": "gpt",
                        "value": most_relevant_doc,
                    },
                    "rejected": {
                        "from": "gpt",
                        "value": least_relevant_doc,
                    },
                }

                f_out.write(json.dumps(out_data, ensure_ascii=False) + "\n")

    # Sample up to sample_size (default 30k) preference pairs
    with open(raw_dpo_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    if len(lines) < args.sample_size:
        print(
            f"Warning: There are only {len(lines)} records in the data file, "
            f"which is less than {args.sample_size}. All will be used."
        )
        sampled_lines = lines
    else:
        sampled_lines = random.sample(lines, args.sample_size)

    with open(output_file, "w", encoding="utf-8") as f_out:
        for line in sampled_lines:
            f_out.write(line)

    return output_file


def main():
    parser = build_parser()
    args = parser.parse_args()
    construct_dpo_dataset(args)


if __name__ == "__main__":
    main()
