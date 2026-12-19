#!/usr/bin/env python3
"""Minimal runnable ExpandR quickstart: query expansion + dense retrieval scoring.

Examples:
  # 30-second zero-GPU / zero-download CPU demo:
  python examples/quickstart_expand_and_retrieve.py --mock

  # Live HuggingFace demo (requires GPU + merged/LoRA ExpandR_LLM and ExpandR_Retriever):
  python examples/quickstart_expand_and_retrieve.py \
      --llm_model chengpingan/ExpandR_LLM \
      --base_model meta-llama/Meta-Llama-3-8B-Instruct \
      --retriever_model chengpingan/ExpandR_Retriever
"""

import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beir.retrieval.search.dense.exact_search import DenseRetrievalExactSearch
from evaluate.denseencodermodel import DenseEncoderModel
from generator.promptor import Promptor, post_process


TOY_QUERY = "Why do coastal cities experience milder winters than inland cities?"
TOY_RAW_LLM_OUTPUT = (
    "Here is a passage to answer the question: "
    "Ocean water has a high specific heat capacity and absorbs thermal energy during summer, "
    "then slowly releases stored heat into coastal air masses throughout winter, moderating "
    "seasonal temperature swings compared to continental interiors."
)
TOY_CORPUS: Dict[str, Dict[str, str]] = {
    "doc_ocean": {
        "title": "Maritime Climate Moderation",
        "text": (
            "Large bodies of water possess a high specific heat capacity, storing thermal energy "
            "and slowly releasing heat to keep coastal temperatures mild during winter."
        ),
    },
    "doc_desert": {
        "title": "Arid Basin Diurnal Cycles",
        "text": (
            "Dry continental deserts lack atmospheric moisture, causing rapid radiative cooling "
            "at night and extreme seasonal temperature ranges."
        ),
    },
    "doc_urban": {
        "title": "Urban Transit Planning",
        "text": (
            "Modern rail networks connect metropolitan suburbs to downtown commercial districts "
            "through dedicated electric commuter lines."
        ),
    },
}


class ToyHashTokenizer:
    """Deterministic character-trigram / word tokenizer for zero-download CPU demos."""

    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size

    def _encode_one(self, text: str) -> List[int]:
        tokens = [tok.strip(".,?!:;()[]\"'").lower() for tok in text.split()]
        ids = []
        for tok in tokens:
            if not tok:
                continue
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            ids.append(1 + (int.from_bytes(digest[:4], "little") % (self.vocab_size - 1)))
        return ids or [1]

    def batch_encode_plus(
        self,
        texts: List[str],
        max_length: int = 512,
        padding: bool = True,
        truncation: bool = True,
        add_special_tokens: bool = True,
        return_tensors: str = "pt",
    ) -> Dict[str, torch.Tensor]:
        encoded = [self._encode_one(t)[:max_length] for t in texts]
        max_len = max(len(seq) for seq in encoded)
        input_ids = torch.zeros((len(encoded), max_len), dtype=torch.long)
        attention_mask = torch.zeros((len(encoded), max_len), dtype=torch.long)
        for row, seq in enumerate(encoded):
            input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row, : len(seq)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


class ToyBagOfTokensEncoder(torch.nn.Module):
    """Deterministic multi-hot dense encoder for CPU mock verification."""

    def __init__(self, vocab_size: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.dummy_param = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def _encode(self, tokenized: Dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = tokenized["input_ids"]
        mask = tokenized["attention_mask"]
        batch_size = input_ids.size(0)
        reps = torch.zeros((batch_size, self.vocab_size), dtype=torch.float32, device=input_ids.device)
        for i in range(batch_size):
            valid_ids = input_ids[i][mask[i].bool()]
            reps[i].index_add_(0, valid_ids, torch.ones_like(valid_ids, dtype=torch.float32))
        return reps

    def encode_query(self, tokenized: Dict[str, torch.Tensor]):
        reps = self._encode(tokenized)
        return None, reps

    def encode_passage(self, tokenized: Dict[str, torch.Tensor]):
        reps = self._encode(tokenized)
        return None, reps


def run_mock_demo() -> None:
    print("=== ExpandR Zero-GPU Quickstart (Mock CPU Mode) ===")
    prompter = Promptor(task="q2d")
    prompt = prompter.build_prompt(TOY_QUERY)
    pseudo_doc = post_process(TOY_RAW_LLM_OUTPUT)

    print(f"\n[1] Prompt (q2d):\n{prompt}")
    print(f"\n[2] Post-processed pseudo-document:\n{pseudo_doc}")

    tokenizer = ToyHashTokenizer(vocab_size=256)
    encoder = ToyBagOfTokensEncoder(vocab_size=256)
    dense_model = DenseEncoderModel(
        query_encoder=encoder,
        doc_encoder=encoder,
        tokenizer=tokenizer,
        lower_case=True,
        normalize_text=True,
    )
    searcher = DenseRetrievalExactSearch(dense_model, batch_size=8, dataname="mock_demo")

    with tempfile.TemporaryDirectory() as tmpdir:
        emb_file = os.path.join(tmpdir, "nested", "corpus_embeddings.npy")
        raw_results = searcher.search(
            corpus=TOY_CORPUS,
            queries={"q1": TOY_QUERY},
            top_k=3,
            score_function="dot",
            embeddings_file=emb_file,
        )
        expanded_results = searcher.search(
            corpus=TOY_CORPUS,
            queries={"q1": [TOY_QUERY, pseudo_doc]},
            top_k=3,
            score_function="dot",
            embeddings_file=emb_file,
        )

    print("\n[3] Raw Query Retrieval (dot product on CPU FAISS):")
    for doc_id, score in sorted(raw_results["q1"].items(), key=lambda kv: kv[1], reverse=True):
        print(f"    {doc_id:12s} | score={score:.4f} | {TOY_CORPUS[doc_id]['title']}")

    print("\n[4] ExpandR Query-Expansion Retrieval ((L2(q) + L2(pseudo_doc)) * 0.5):")
    for doc_id, score in sorted(
        expanded_results["q1"].items(), key=lambda kv: kv[1], reverse=True
    ):
        print(f"    {doc_id:12s} | score={score:.4f} | {TOY_CORPUS[doc_id]['title']}")

    top_doc = max(expanded_results["q1"].items(), key=lambda kv: kv[1])[0]
    assert top_doc == "doc_ocean", f"Expected doc_ocean to rank #1, got {top_doc}"
    print("\nVerified: doc_ocean ranked #1 with ExpandR query-expansion fusion on CPU.")


def run_live_hf_demo(args) -> None:
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from evaluate.arguments import ModelArguments
    from evaluate.modeling import DenseModelForInference
    from evaluate.utils import load_stuff
    from train.dpo.merge_ckpts import resolve_base_model_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ExpandR Live HuggingFace Demo (device={device}) ===")

    # Step 1: Generate query expansion with ExpandR_LLM
    prompter = Promptor(task="q2d")
    prompt = prompter.build_prompt(args.query)

    try:
        peft_cfg = PeftConfig.from_pretrained(args.llm_model)
        base_model_id = resolve_base_model_path(
            peft_cfg.base_model_name_or_path, args.base_model
        )
        llm_tok = AutoTokenizer.from_pretrained(base_model_id)
        base_lm = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            device_map="auto" if device.type == "cuda" else None,
        )
        llm = PeftModel.from_pretrained(base_lm, args.llm_model)
    except Exception:
        # Already a merged model checkpoint
        llm_tok = AutoTokenizer.from_pretrained(args.llm_model)
        llm = AutoModelForCausalLM.from_pretrained(
            args.llm_model,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            device_map="auto" if device.type == "cuda" else None,
        )

    llm.eval()
    chat_prompt = llm_tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )
    inputs = llm_tok(chat_prompt, return_tensors="pt").to(llm.device)
    with torch.no_grad():
        gen_ids = llm.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    raw_text = llm_tok.decode(gen_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    pseudo_doc = post_process(raw_text)
    print(f"\n[1] Query: {args.query}")
    print(f"[2] ExpandR_LLM pseudo-document:\n{pseudo_doc}")

    # Step 2: Score toy corpus with ExpandR_Retriever (AnchorDR)
    model_args = ModelArguments(
        model_name_or_path=args.retriever_model,
        use_t5_decoder=True,
        use_converted=True,
    )
    config, retriever_tok = load_stuff(model_args, use_fast=True)
    retriever_model = DenseModelForInference.build(
        model_name_or_path=args.retriever_model,
        model_args=model_args,
        config=config,
    ).to(device)
    retriever_model.eval()

    dense_model = DenseEncoderModel(
        query_encoder=retriever_model,
        doc_encoder=retriever_model,
        tokenizer=retriever_tok,
    )
    searcher = DenseRetrievalExactSearch(dense_model, batch_size=8, dataname="live_demo")

    with tempfile.TemporaryDirectory() as tmpdir:
        emb_file = os.path.join(tmpdir, "corpus_embeddings.npy")
        results = searcher.search(
            corpus=TOY_CORPUS,
            queries={"q1": [args.query, pseudo_doc]},
            top_k=3,
            score_function="dot",
            embeddings_file=emb_file,
        )

    print("\n[3] ExpandR_Retriever ranked results:")
    for doc_id, score in sorted(results["q1"].items(), key=lambda kv: kv[1], reverse=True):
        print(f"    {doc_id:12s} | score={score:.4f} | {TOY_CORPUS[doc_id]['title']}")


def main():
    parser = argparse.ArgumentParser(description="ExpandR Quickstart Example")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run a fast zero-GPU, zero-download CPU demo verifying prompt, fusion, and FAISS.",
    )
    parser.add_argument(
        "--llm_model",
        type=str,
        default="chengpingan/ExpandR_LLM",
        help="HuggingFace repo ID or local path for ExpandR LLM (LoRA or merged).",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        help="Base Llama-3 model ID/path when loading the LoRA adapter.",
    )
    parser.add_argument(
        "--retriever_model",
        type=str,
        default="chengpingan/ExpandR_Retriever",
        help="HuggingFace repo ID or local path for ExpandR Retriever (AnchorDR).",
    )
    parser.add_argument("--query", type=str, default=TOY_QUERY, help="Input query text.")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    args = parser.parse_args()

    if args.mock:
        run_mock_demo()
    else:
        run_live_hf_demo(args)


if __name__ == "__main__":
    main()
