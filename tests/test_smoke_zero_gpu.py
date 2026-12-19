"""Zero-GPU CPU smoke test suite for ExpandR reproducibility hardening.

Run with:
    pytest -v tests/test_smoke_zero_gpu.py
"""

import importlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
TRAIN_DIR = SRC_DIR / "train"

for p in (str(SRC_DIR), str(TRAIN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


class _DummyTokenizer:
    """Deterministic ASCII-bucket tokenizer for unit testing DenseEncoderModel on CPU."""

    def __init__(self, dim: int = 16):
        self.dim = dim

    def batch_encode_plus(
        self,
        texts: List[str],
        max_length: int = 512,
        padding: bool = True,
        truncation: bool = True,
        add_special_tokens: bool = True,
        return_tensors: str = "pt",
    ) -> Dict[str, torch.Tensor]:
        rows = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for idx, ch in enumerate(text[:max_length]):
                vec[(ord(ch) + idx) % self.dim] += 1.0
            if np.linalg.norm(vec) == 0:
                vec[0] = 1.0
            rows.append(vec)
        return {"features": torch.tensor(np.stack(rows, axis=0), dtype=torch.float32)}


class _DummyDualEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        self.p_scale = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        self.seen_q_features: List[torch.Tensor] = []
        self.seen_p_features: List[torch.Tensor] = []

    def encode_query(self, tokenized: Dict[str, torch.Tensor]):
        feats = tokenized["features"] * self.q_scale
        self.seen_q_features.append(feats.detach().clone())
        return None, feats

    def encode_passage(self, tokenized: Dict[str, torch.Tensor]):
        feats = tokenized["features"] * self.p_scale
        self.seen_p_features.append(feats.detach().clone())
        return None, feats


def test_clean_imports_and_no_debug_regressions():
    modules = [
        "evaluate.arguments",
        "evaluate.modeling",
        "evaluate.utils",
        "evaluate.denseencodermodel",
        "evaluate.eval_beir",
        "construct_dpo_data",
        "split",
        "generator.promptor",
        "generator.vllm_inference_supervised",
        "generator.vllm_inference_dpo",
        "generator.vllm_inference_eval",
        "generator.vllm_inference_answer",
        "train.dpo.merge_ckpts",
        "supervised.arguments",
        "supervised.data",
        "supervised.modeling",
        "supervised.utils",
        "beir.retrieval.search.dense.exact_search",
    ]
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None

    eval_modeling_src = (SRC_DIR / "evaluate" / "modeling.py").read_text(encoding="utf-8")
    assert "evaluate_anchor" not in eval_modeling_src
    assert "\npdb.set_trace()" not in eval_modeling_src
    assert "\n        pdb.set_trace()" not in eval_modeling_src

    sup_modeling_src = (SRC_DIR / "train" / "supervised" / "modeling.py").read_text(encoding="utf-8")
    assert "print(1)" not in sup_modeling_src
    assert "print(2)" not in sup_modeling_src

    vllm_sup_src = (SRC_DIR / "generator" / "vllm_inference_supervised.py").read_text(
        encoding="utf-8"
    )
    assert '"passage": passage' in vllm_sup_src


def test_cosine_scheduler_math_import():
    from evaluate.utils import CosineScheduler

    param = torch.nn.Parameter(torch.tensor([1.0]))
    opt = torch.optim.SGD([param], lr=1.0)
    sched = CosineScheduler(opt, warmup=2, total=10, ratio=0.1)
    assert sched.lr_lambda(0) == pytest.approx(0.0)
    assert sched.lr_lambda(1) == pytest.approx(0.5)
    assert sched.lr_lambda(2) == pytest.approx(1.0)
    assert 0.1 < sched.lr_lambda(6) < 1.0
    assert sched.lr_lambda(10) == pytest.approx(0.1)


def test_promptor_all_tasks_and_post_process():
    from generator.promptor import Promptor, post_process
    from generator.vllm_inference_supervised import post_process as sup_post_process

    assert sup_post_process is post_process

    assert "Related Document: doc text" in Promptor("q2a").build_prompt("what?", "doc text")
    assert "Output:" in Promptor("q2q").build_prompt("dense retrieval")
    assert "Keywords:" in Promptor("q2e").build_prompt("dense retrieval")
    assert "Give the rationale" in Promptor("q2c").build_prompt("dense retrieval")
    assert "Question: what is bm25?" in Promptor("q2d").build_prompt("what is bm25?")

    with pytest.raises(ValueError):
        Promptor("unknown_task").build_prompt("hello")

    raw = "Here is a passage to answer the question:  ExpandR aligns LLMs with dense retrievers.  "
    assert post_process(raw) == "ExpandR aligns LLMs with dense retrievers."
    assert post_process("  Clean passage already. ") == "Clean passage already."


def test_dense_encoder_raw_vs_expanded_queries_and_fusion_math():
    from evaluate.denseencodermodel import DenseEncoderModel

    tokenizer = _DummyTokenizer(dim=16)
    encoder = _DummyDualEncoder()
    model = DenseEncoderModel(
        query_encoder=encoder,
        doc_encoder=encoder,
        tokenizer=tokenizer,
        lower_case=True,
        normalize_text=True,
    )

    # _preprocess handles both List[str] and List[List[str]] cleanly
    assert model._preprocess(["Hello — World"]) == ["hello - world"]
    assert model._preprocess([["Hello", "World — Doc"]]) == [["hello", "world - doc"]]

    # Raw string queries (e.g. standard BEIR Quora queries.jsonl) must NOT slice q[0], q[1]
    raw_query = "What is the capital of France?"
    raw_emb = model.encode_queries([raw_query], batch_size=4)
    expected_raw = tokenizer.batch_encode_plus([raw_query.lower()])["features"]
    expected_raw = torch.nn.functional.normalize(expected_raw, dim=-1).numpy()
    np.testing.assert_allclose(raw_emb, expected_raw, atol=1e-6)

    # Expanded paired queries [query, pseudo_doc] must compute (L2(q_emb) + L2(d_emb)) * 0.5
    pair = ["What is the capital of France?", "Paris is the capital and largest city of France."]
    pair_emb = model.encode_queries([pair], batch_size=4)
    q_vec = torch.nn.functional.normalize(
        tokenizer.batch_encode_plus([pair[0].lower()])["features"], dim=-1
    )
    d_vec = torch.nn.functional.normalize(
        tokenizer.batch_encode_plus([pair[1].lower()])["features"], dim=-1
    )
    expected_pair = ((q_vec + d_vec) * 0.5).numpy()
    np.testing.assert_allclose(pair_emb, expected_pair, atol=1e-6)

    # Confirm raw query did NOT get silently turned into first 2 chars ('w', 'h')
    sliced_pair_emb = model.encode_queries([[raw_query[0], raw_query[1]]], batch_size=4)
    assert not np.allclose(raw_emb, sliced_pair_emb)


def test_cpu_faiss_exact_search_small_corpus_sentinel_guard_and_cache(tmp_path):
    from beir.retrieval.search.dense.exact_search import DenseRetrievalExactSearch

    class _FixedModel:
        def __init__(self):
            self.corpus_encode_calls = 0

        def encode_queries(self, queries, batch_size=16, **kwargs):
            return np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                ],
                dtype=np.float32,
            )

        def encode_corpus(self, corpus, batch_size=16, **kwargs):
            self.corpus_encode_calls += 1
            vectors = []
            for doc in corpus:
                if "alpha" in doc["text"]:
                    vectors.append([1.0, 0.0, 0.0, 0.0])
                elif "beta" in doc["text"]:
                    vectors.append([0.0, 1.0, 0.0, 0.0])
                else:
                    vectors.append([0.0, 0.0, 1.0, 0.0])
            return np.array(vectors, dtype=np.float32)

    corpus = {
        "d1": {"title": "A", "text": "alpha document long text"},
        "d2": {"title": "B", "text": "beta document"},
        "q1": {"title": "Self", "text": "alpha self id match"},
    }
    queries = {"q1": "find alpha", "q2": "find beta"}

    fixed_model = _FixedModel()
    searcher = DenseRetrievalExactSearch(fixed_model, batch_size=2, dataname="tiny_test")

    nested_emb_path = tmp_path / "nested" / "dir" / "tiny_embeddings.npy"
    assert not nested_emb_path.parent.exists()

    # top_k=10 > len(corpus)=3 triggers FAISS -1 padding; must filter -1 cleanly!
    results_dot = searcher.search(
        corpus=corpus,
        queries=queries,
        top_k=10,
        score_function="dot",
        embeddings_file=str(nested_emb_path),
    )
    assert nested_emb_path.exists()
    assert fixed_model.corpus_encode_calls == 1

    # Self-exclusion: q1 must NOT return corpus doc "q1"
    assert "q1" not in results_dot["q1"]
    assert set(results_dot["q1"].keys()) == {"d1", "d2"}
    assert results_dot["q1"]["d1"] > results_dot["q1"]["d2"]

    # q2 has no self-id collision, should get all 3 corpus docs (no -1 duplicates/crashes)
    assert set(results_dot["q2"].keys()) == {"d1", "d2", "q1"}
    assert results_dot["q2"]["d2"] > results_dot["q2"]["d1"]

    # Second search reuses cached .npy file and also tests cos_sim on CPU
    results_cos = searcher.search(
        corpus=corpus,
        queries=queries,
        top_k=10,
        score_function="cos_sim",
        embeddings_file=str(nested_emb_path),
    )
    assert fixed_model.corpus_encode_calls == 1
    assert results_cos["q1"]["d1"] == pytest.approx(1.0, abs=1e-5)
    assert results_cos["q2"]["d2"] == pytest.approx(1.0, abs=1e-5)


def test_construct_dpo_rrf_reward_ranking_and_cli_defaults():
    import construct_dpo_data

    # Doc 0: rank 1 on posi, rank 2 on answ -> 1/1 + 1/2 = 1.5
    # Doc 1: rank 2 on posi, rank 1 on answ -> 1/2 + 1/1 = 1.5
    # Doc 2: rank 3 on posi, rank 3 on answ -> 1/3 + 1/3 = 0.6667
    # Doc 3: rank 4 on posi, rank 4 on answ -> 1/4 + 1/4 = 0.5 (rejected)
    posi = torch.tensor([0.95, 0.80, 0.40, 0.10], dtype=torch.float32)
    answ = torch.tensor([0.90, 0.50, 0.30, 0.05], dtype=torch.float32)
    r_final, best_idx, worst_idx = construct_dpo_data.compute_rrf_rewards(posi, answ)

    assert best_idx == 0  # rank 1 in both -> 2.0
    assert worst_idx == 3  # rank 4 in both -> 0.5
    assert r_final[0].item() == pytest.approx(2.0)
    assert r_final[1].item() == pytest.approx(1.0)
    assert r_final[2].item() == pytest.approx(2.0 / 3.0)
    assert r_final[3].item() == pytest.approx(0.5)

    args = construct_dpo_data.build_parser().parse_args(["--outdir", "/tmp/dpo_out"])
    assert args.output_filename == "dpo_data.jsonl"


def test_merge_ckpts_base_model_resolution():
    from train.dpo.merge_ckpts import (
        DEFAULT_LLAMA3_BASE,
        LEGACY_LOCAL_LLAMA3_PATH,
        resolve_base_model_path,
    )

    assert resolve_base_model_path(LEGACY_LOCAL_LLAMA3_PATH, None) == DEFAULT_LLAMA3_BASE
    assert resolve_base_model_path(LEGACY_LOCAL_LLAMA3_PATH, "/local/llama3") == "/local/llama3"
    assert (
        resolve_base_model_path("meta-llama/Meta-Llama-3-8B-Instruct", None)
        == "meta-llama/Meta-Llama-3-8B-Instruct"
    )


def test_split_script_deterministic_and_creates_dirs(tmp_path):
    import split as split_mod

    src_file = tmp_path / "merged.jsonl"
    records = [f'{{"query": "q{i}"}}\n' for i in range(20)]
    src_file.write_text("".join(records), encoding="utf-8")

    out1_a = tmp_path / "run_a" / "dpo" / "split_10w.jsonl"
    out2_a = tmp_path / "run_a" / "sup" / "split_70w.jsonl"
    out1_b = tmp_path / "run_b" / "dpo" / "split_10w.jsonl"
    out2_b = tmp_path / "run_b" / "sup" / "split_70w.jsonl"

    split_mod.random_split_data(str(src_file), str(out1_a), str(out2_a), n=5, seed=42)
    split_mod.random_split_data(str(src_file), str(out1_b), str(out2_b), n=5, seed=42)

    lines1 = out1_a.read_text(encoding="utf-8").splitlines()
    lines2 = out2_a.read_text(encoding="utf-8").splitlines()
    assert len(lines1) == 5
    assert len(lines2) == 15
    assert set(lines1).isdisjoint(set(lines2))
    assert len(set(lines1) | set(lines2)) == 20
    assert out1_a.read_text(encoding="utf-8") == out1_b.read_text(encoding="utf-8")


def test_all_shell_scripts_syntax_and_fixed_contracts():
    scripts_dir = REPO_ROOT / "scripts"
    scripts = sorted(scripts_dir.glob("*.sh"))
    assert len(scripts) == 7

    for script in scripts:
        proc = subprocess.run(
            ["bash", "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"bash -n failed for {script}: {proc.stderr}"
        content = script.read_text(encoding="utf-8")
        assert "set -euo pipefail" in content
        assert "REPO_ROOT=" in content

    gen_eval = (scripts_dir / "gen_eval_data.sh").read_text(encoding="utf-8")
    assert "--model_name_or_path" in gen_eval
    assert "--model_path " not in gen_eval

    sup_train = (scripts_dir / "supervised_train.sh").read_text(encoding="utf-8")
    assert "--use_t5_decoder" in sup_train
    assert "--use_converted" in sup_train
    assert '"${opts[@]}"' in sup_train

    eval_beir = (scripts_dir / "eval_beir_15.sh").read_text(encoding="utf-8")
    assert "dbpeida" not in eval_beir
    assert "dbpedia-entity" in eval_beir

    gen_dpo = (scripts_dir / "gen_dpo_data.sh").read_text(encoding="utf-8")
    assert "cd ../src" not in gen_dpo
    assert "dpo_data.jsonl" in gen_dpo

    gen_sup = (scripts_dir / "gen_supervised_data.sh").read_text(encoding="utf-8")
    assert "cd ../src" not in gen_sup
