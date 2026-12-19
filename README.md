# ExpandR: Teaching Dense Retrievers Beyond Queries with LLM Guidance

<div align="center">
<p align="center" dir="auto">

[![EMNLP 2025](https://img.shields.io/badge/EMNLP%202025-Main%20(Oral)-4B44CE)](https://aclanthology.org/2025.emnlp-main.963/)
[![Project Page](https://img.shields.io/badge/Project%20Page-ExpandR-2E7D32?logo=githubpages&logoColor=white)](https://passionate11.github.io/ExpandR-project-page/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NEUIR/ExpandR/blob/main/notebooks/ExpandR_Quickstart.ipynb)
[![DOI](https://img.shields.io/badge/DOI-10.18653%2Fv1%2F2025.emnlp--main.963-007EC6)](https://doi.org/10.18653/v1/2025.emnlp-main.963)
[![arXiv](https://img.shields.io/badge/arXiv-2502.17057-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2502.17057)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</p>
<p align="center" dir="auto">

[![HuggingFace Collection](https://img.shields.io/badge/HuggingFace-Models%20%26%20Data-yellow?logo=huggingface)](https://huggingface.co/collections/chengpingan/expandr-6868f00180f9faf8926b89f8)
[![ExpandR_LLM](https://img.shields.io/badge/Model-ExpandR__LLM-yellow?logo=huggingface)](https://huggingface.co/chengpingan/ExpandR_LLM)
[![ExpandR_Retriever](https://img.shields.io/badge/Model-ExpandR__Retriever-orange?logo=huggingface)](https://huggingface.co/chengpingan/ExpandR_Retriever)
[![HF Demo](https://img.shields.io/badge/HF%20Demo-Interactive%20Space-blue?logo=huggingface)](https://huggingface.co/spaces/chengpingan/query-expansion-for-dense-retrieval)
[![LLM Training Data](https://img.shields.io/badge/Dataset-LLM%20DPO%20Data-blue?logo=huggingface)](https://huggingface.co/datasets/chengpingan/ExpandR_llm_training_data)
[![Retriever Training Data](https://img.shields.io/badge/Dataset-Retriever%20Data-green?logo=huggingface)](https://huggingface.co/datasets/chengpingan/ExpandR_retriever_training_data)

</p>
</div>

<div align="center">
<p align="center" dir="auto">

• ⚡ [30-Second Quickstart](#-30-second-one-click-quickstart-no-gpu-required)
• 📖 [Overview](#-overview)
• 🤗 [Resources](#-resources)
• ⚙️ [Environment Setup](#%EF%B8%8F-environment-setup)
• 🏋️‍♂️ [Training](#%EF%B8%8F%EF%B8%8F-training)
• 📊 [Evaluation & BEIR-14 Audit](#-evaluation--beir-14-audit)
• 📚 [Citation](#-citation)
• 📄 [License](#-license)
• ✉️ [Contact](#%EF%B8%8F-contact)

</p>
</div>

> **Publication Note:** Accepted to **EMNLP 2025 Main Conference (Oral)** ([ACL Anthology](https://aclanthology.org/2025.emnlp-main.963/), DOI: [`10.18653/v1/2025.emnlp-main.963`](https://doi.org/10.18653/v1/2025.emnlp-main.963), [Project Page](https://passionate11.github.io/ExpandR-project-page/)). Earlier arXiv preprint versions ([`arXiv:2502.17057v1`](https://arxiv.org/abs/2502.17057v1) / `v2`) circulated under the title *"LLM-QE: Improving Query Expansion by Aligning Large Language Models with Ranking Preferences"*; the official camera-ready title is **ExpandR**.

## ⚡ 30-Second One-Click Quickstart (No GPU Required)

Verify the ExpandR query-expansion prompt/post-processing, `(L2(q) + L2(d_pseudo)) * 0.5` embedding fusion on CPU FAISS, and EMNLP 2025 Table 2 / Table 6 / Table 8 BEIR-14 & Quora reference numbers in **under 30 seconds** with zero model downloads:

### Option 1: One Click in Google Colab (Free CPU Runtime)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NEUIR/ExpandR/blob/main/notebooks/ExpandR_Quickstart.ipynb)

Open [`notebooks/ExpandR_Quickstart.ipynb`](notebooks/ExpandR_Quickstart.ipynb) in Colab and click **Runtime → Run all** to:
1. Run the mock CPU end-to-end query-expansion fusion demo (`doc_ocean` promoted to **Rank #1** over raw query retrieval),
2. Run the EMNLP 2025 Table 2 / 6 / 8 verifier and plot the **BEIR-14 gains vs. Quora failure boundary**, and
3. Copy a ready-to-run GPU template for `chengpingan/ExpandR_LLM` and `chengpingan/ExpandR_Retriever`.

### Option 2: 3-Line Local CPU Copy-Paste

```bash
git clone https://github.com/NEUIR/ExpandR.git && cd ExpandR
pip install faiss-cpu numpy torch tqdm && pip install --no-deps -e src/beir
python examples/quickstart_expand_and_retrieve.py --mock && python tests/audit_beir14_quora.py
```

Want the full zero-GPU unit test suite as well? Run `pip install -r requirements.txt && pytest -v tests/test_smoke_zero_gpu.py`.

### Reproduction Recipes at a Glance

| Track | Hardware | Core Assets / Entrypoint | What It Reproduces |
| --- | --- | --- | --- |
| **1. CPU Smoke Demo** | CPU only (`<30s`) | [Colab Notebook](https://colab.research.google.com/github/NEUIR/ExpandR/blob/main/notebooks/ExpandR_Quickstart.ipynb) or `examples/quickstart_expand_and_retrieve.py --mock` + `tests/audit_beir14_quora.py` | End-to-end `q2d` prompt/post-processing, `(L2(q) + L2(d_pseudo)) * 0.5` FAISS fusion, and EMNLP 2025 Table 2 / 6 / 8 & Quora boundary audit |
| **2. Evaluate Pretrained Checkpoints on BEIR-14** | 1× GPU | `chengpingan/ExpandR_LLM` + `chengpingan/ExpandR_Retriever` → `scripts/merge_lora.sh` → `scripts/gen_eval_data.sh` → `scripts/eval_beir_15.sh` → `tests/audit_beir14_quora.py` | Official zero-shot BEIR-14 (`49.28` nDCG@10, `+10.89` vs. raw AnchorDR) and Quora raw-vs-expanded comparison |
| **3. Full DPO + Retriever Joint Training** | Multi-GPU | Echo 800k split (`src/split.py`) or HF datasets (`ExpandR_retriever_training_data`, `ExpandR_llm_training_data`) → `scripts/supervised_train.sh` & `scripts/dpo_train.sh` | Full contrastive AnchorDR training + RRF-preference DPO alignment of Llama-3-8B-Instruct |

<details>
<summary>中文速览 &amp; 一键复现 / Chinese Quick Overview</summary>

**ExpandR**（**EMNLP 2025 Main Oral**，[项目主页](https://passionate11.github.io/ExpandR-project-page/)，早期 arXiv 预印本名 `LLM-QE`，`arXiv:2502.17057`）提出了一种将大语言模型（LLM）查询扩写与稠密检索器（Dense Retriever）联合优化的框架：

- **30 秒无 GPU 一键复现**：点击上方 **Open in Colab** 徽章直接运行 [`notebooks/ExpandR_Quickstart.ipynb`](notebooks/ExpandR_Quickstart.ipynb)，或本地复制上面 3 行 CPU 命令，即可完成 `q2d` 扩写融合（`0.5 * (L2(q) + L2(d_pseudo))`）演示与 EMNLP 2025 表 2 / 表 6 / 表 8 指标核验。
- **核心方法**：利用 LLM 生成的伪文档扩写查询，对稠密检索器（AnchorDR）进行对比学习微调；同时融合“检索排序偏好奖励”与“自洽回答奖励”构造 RRF 偏好对，用 DPO 对齐查询扩写模型（Llama-3-8B-Instruct）。
- **双环境分离建议**：LLM 生成/DPO 训练使用较新 `transformers>=4.40` + `vllm` / `trl` / `peft`（`requirements-llm.txt`）；AnchorDR 检索器依赖内置 `src/transformers`（`4.21.0.dev0`）中的 `FairseqT5Tokenizer`（`requirements-retriever.txt`），建议拆成两个独立环境。
- **BEIR-14 收益与 Quora 边界**：联合训练在 14 个零样本 BEIR 基准均值上将 AnchorDR 从 `38.39` 提升至 `49.28`（`+10.89` nDCG@10）；同时我们在论文表 2、表 6 与表 8 中明确披露了重复问句检索任务 Quora 上的边界现象（联合训练 nDCG@10 `-4.15`、Recall@100 `+0.44`；冻结 AnchorDR 迁移较原始查询 `-17.1` 但较 Vanilla QE/HyDE 提升 `+3.2`），并在 `tests/audit_beir14_quora.py` 中提供自动汇总与对照审计脚本。

</details>

## 📖 Overview

We introduce **ExpandR**, a joint optimization framework that enhances dense retrieval by aligning Large Language Models (LLMs) with dense retriever preferences through query expansion.

ExpandR prompts LLMs to generate query expansions (pseudo-documents) and uses them to guide both contrastive dense retriever training and preference-aligned LLM refinement. To align generation with retrieval utility, ExpandR combines **retriever ranking reward** and **self-reward** signals via Reciprocal Rank Fusion (RRF) and fine-tunes the LLM with Direct Preference Optimization (DPO). During retrieval, ExpandR fuses the normalized representations of the original query and its generated expansion: `e = 0.5 * (L2(q) + L2(d_pseudo))`.

![ExpandR Overview](assets/expandr.png)

## 🤗 Resources

All pretrained checkpoints, training datasets, interactive demos, and documentation are publicly available in the [🤗 ExpandR HuggingFace Collection](https://huggingface.co/collections/chengpingan/expandr-6868f00180f9faf8926b89f8):

| Resource | Description | Link |
| --- | --- | --- |
| **Project Page** | Interactive overview, results, and paper links | [🌐 ExpandR Project Page](https://passionate11.github.io/ExpandR-project-page/) |
| **Colab Quickstart** | 30-second zero-GPU executable demo & BEIR-14/Quora chart | [🚀 Open in Colab](https://colab.research.google.com/github/NEUIR/ExpandR/blob/main/notebooks/ExpandR_Quickstart.ipynb) |
| **ExpandR_LLM** | Query expansion LoRA adapter trained on Llama-3-8B-Instruct | [🤗 chengpingan/ExpandR_LLM](https://huggingface.co/chengpingan/ExpandR_LLM) |
| **ExpandR_Retriever** | Jointly trained dense retriever based on AnchorDR | [🤗 chengpingan/ExpandR_Retriever](https://huggingface.co/chengpingan/ExpandR_Retriever) |
| **LLM Training Data** | Preference pairs used for DPO alignment of the query expander | [🤗 chengpingan/ExpandR_llm_training_data](https://huggingface.co/datasets/chengpingan/ExpandR_llm_training_data) |
| **Retriever Training Data** | Expanded queries and positive/negative passages for contrastive training | [🤗 chengpingan/ExpandR_retriever_training_data](https://huggingface.co/datasets/chengpingan/ExpandR_retriever_training_data) |
| **Interactive Demo** | Live query expansion and dense retrieval Space | [🤗 HuggingFace Space](https://huggingface.co/spaces/chengpingan/query-expansion-for-dense-retrieval) |

To run the quickstart script directly with the official HuggingFace checkpoints on GPU:

```bash
python examples/quickstart_expand_and_retrieve.py \
    --llm_model chengpingan/ExpandR_LLM \
    --base_model meta-llama/Meta-Llama-3-8B-Instruct \
    --retriever_model chengpingan/ExpandR_Retriever
```

## ⚙️ Environment Setup

ExpandR spans two incompatible HuggingFace `transformers` generations:

1. **LLM environment (`expandr-llm`)** — uses modern `transformers>=4.40`, `vllm`, `peft`, `trl`, and `deepspeed` for Llama-3-8B-Instruct query expansion, DPO training, and LoRA merging.
2. **Retriever environment (`expandr-retriever`)** — uses the vendored `src/transformers` (`4.21.0.dev0`) required for AnchorDR's `FairseqT5Tokenizer` (`sp.model` + `dict.txt`) together with the customized `src/beir` package.

We strongly recommend creating two separate Python 3.10 virtual/conda environments:

```bash
git clone https://github.com/NEUIR/ExpandR.git
cd ExpandR
```

### Environment 1: LLM Generation & DPO (`expandr-llm`)

```bash
conda create -n expandr-llm python=3.10 -y
conda activate expandr-llm
pip install -r requirements-llm.txt
```

### Environment 2: AnchorDR Retriever Training & BEIR Evaluation (`expandr-retriever`)

```bash
conda create -n expandr-retriever python=3.10.14 -y
conda activate expandr-retriever

# Install PyTorch matching your CUDA toolkit, then:
pip install -r requirements-retriever.txt

# Install FAISS (GPU recommended; CPU fallback is supported automatically):
# conda install -c pytorch faiss-gpu=1.7.2   # or: pip install faiss-cpu

# Install customized BEIR and vendored transformers (for FairseqT5Tokenizer)
pip install -e src/beir --no-deps
pip install -e src/transformers --no-deps

# AnchorDR (`use_converted=True`) also requires fairseq for FairseqT5Tokenizer:
# pip install fairseq --no-deps
```

> **Checkpoint Path Note:** `chengpingan/ExpandR_LLM/adapter_config.json` stores the original local base path (`Models/llama3-8b-instruct`). `src/train/dpo/merge_ckpts.py` automatically falls back to `meta-llama/Meta-Llama-3-8B-Instruct` when that local directory is absent, or you can override it explicitly with `--base_model_name_or_path`.

## 🏋️‍♂️ Training

All shell scripts in `scripts/` auto-resolve `REPO_ROOT` and support environment variable overrides so you can run them directly from the repository root.

### 1. Prepare the Data

We use eight public datasets curated by [Repetition Improves Language Model Embeddings (Echo Embeddings)](https://arxiv.org/abs/2402.15449), downloadable from the [Echo Embeddings repository](https://github.com/jakespringer/echo-embeddings#training). Place them under `data/echo-data/`:

```text
data/
└─ echo-data/
   ├─ eli5_question_answer.jsonl
   ├─ fever.jsonl
   ├─ hotpot_qa.jsonl
   ├─ msmarco_document.jsonl
   ├─ msmarco_passage.jsonl
   ├─ nq.jsonl
   ├─ squad.jsonl
   └─ trivia_qa.jsonl
```

Merge and split into the 100k DPO subset and 700k supervised contrastive subset:

```bash
cat data/echo-data/*.jsonl > data/echo-data/merge_data_80w.jsonl
python src/split.py --input data/echo-data/merge_data_80w.jsonl --outdir data/process_data --seed 42
```

### 2. Supervised Contrastive Retriever Training

You can download our trained AnchorDR retriever checkpoint directly from [HuggingFace (`chengpingan/ExpandR_Retriever`)](https://huggingface.co/chengpingan/ExpandR_Retriever), or train it from scratch:

1. Download the base [AnchorDR](https://huggingface.co/yiqingx/AnchorDR/tree/main) checkpoint.
2. Construct the supervised contrastive dataset (or download our pre-built dataset from [HuggingFace (`chengpingan/ExpandR_retriever_training_data`)](https://huggingface.co/datasets/chengpingan/ExpandR_retriever_training_data)):
   ```bash
   # In `expandr-llm` environment:
   LLM_MODEL_PATH=/path/to/Meta-Llama-3-8B-Instruct bash scripts/gen_supervised_data.sh
   ```
3. Train the AnchorDR dense retriever (`--use_t5_decoder --use_converted` are passed automatically):
   ```bash
   # In `expandr-retriever` environment:
   CUDA_VISIBLE_DEVICES=0,1 MODEL_PATH=/path/to/AnchorDR bash scripts/supervised_train.sh
   ```

### 3. DPO Alignment for the Query Expansion LLM

You can download our trained LoRA adapter directly from [HuggingFace (`chengpingan/ExpandR_LLM`)](https://huggingface.co/chengpingan/ExpandR_LLM) and merge it, or train it from scratch:

1. Download [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) as the base generator.
2. Construct the DPO preference dataset (or download our pre-built dataset from [HuggingFace (`chengpingan/ExpandR_llm_training_data`)](https://huggingface.co/datasets/chengpingan/ExpandR_llm_training_data)):
   ```bash
   # In `expandr-llm` environment:
   LLM_MODEL_PATH=/path/to/Meta-Llama-3-8B-Instruct \
   RETRIEVER_MODEL_PATH=/path/to/contriever \
   bash scripts/gen_dpo_data.sh
   ```
3. Fine-tune the query expansion LLM with DPO + LoRA:
   ```bash
   MODEL_PATH=/path/to/Meta-Llama-3-8B-Instruct bash scripts/dpo_train.sh
   ```
4. Merge the LoRA checkpoint with the base Llama-3-8B-Instruct weights:
   ```bash
   MODEL_PATH=chengpingan/ExpandR_LLM \
   BASE_MODEL_PATH=meta-llama/Meta-Llama-3-8B-Instruct \
   SAVE_PATH=model/merged_expandr_llm \
   bash scripts/merge_lora.sh
   ```

## 📊 Evaluation & BEIR-14 Audit

### 1. Generate Query Expansions for BEIR

```bash
# In `expandr-llm` environment:
MODEL_PATH=model/merged_expandr_llm \
BEIR_DIR=data/beir \
QUERIES_FILE_NAME=queries_q2d.jsonl \
bash scripts/gen_eval_data.sh
```

### 2. Evaluate on BEIR (Expanded Queries or Raw Queries)

`DenseEncoderModel` automatically detects paired `[query, pseudo_doc]` entries (`queries_q2d.jsonl`) vs. raw string queries (`queries.jsonl`), and `eval_beir.py` saves structured `metrics.json` alongside `run.log` for every dataset:

```bash
# In `expandr-retriever` environment — Expanded queries (ExpandR):
CUDA_VISIBLE_DEVICES=0 \
MODEL_PATH=chengpingan/ExpandR_Retriever \
BEIR_DIR=data/beir \
OUTPUT_DIR_BASE=outputs/beir_eval_q2d \
QUERY_FILE_NAME=queries_q2d.jsonl \
bash scripts/eval_beir_15.sh

# Raw-query baseline (e.g., Quora sanity check):
CUDA_VISIBLE_DEVICES=0 \
MODEL_PATH=chengpingan/ExpandR_Retriever \
BEIR_DIR=data/beir \
OUTPUT_DIR_BASE=outputs/beir_eval_raw \
QUERY_FILE_NAME=queries.jsonl \
DATASETS="quora" \
bash scripts/eval_beir_15.sh
```

### 3. Aggregate BEIR-14 & Audit Quora Boundary Behavior

```bash
python tests/audit_beir14_quora.py \
    --results_dir outputs/beir_eval_q2d \
    --raw_results_dir outputs/beir_eval_raw
```

#### Reference Results & Quora Evaluation Note (EMNLP 2025)

When benchmarking query expansion, always include a **raw-query baseline** alongside expanded-query methods and distinguish **joint training (Table 2)** from **frozen-retriever transfer (Table 8)**:

| Paper Setting | Evaluation Scope | Raw Query | Reference Baseline | ExpandR | Δ vs. Raw |
| --- | --- | ---: | ---: | ---: | ---: |
| **Table 2**: Joint Training (AnchorDR, nDCG@10) | **BEIR-14 Avg** | 38.39 | SFT: 42.72 | **49.28** | **+10.89** |
| **Table 2**: Joint Training (AnchorDR, nDCG@10) | Quora (duplicate Qs) | 83.49 | SFT: 85.06 | 79.34 | **-4.15** |
| **Table 6**: Joint Training (AnchorDR, Recall@100) | Quora (duplicate Qs) | 95.71 | — | **96.15** | **+0.44** |
| **Table 8**: Frozen AnchorDR Transfer (nDCG@10) | **BEIR-14 Avg** | 38.4 | Vanilla QE: 43.3 | **44.1** | **+5.7** |
| **Table 8**: Frozen AnchorDR Transfer (nDCG@10) | Quora (duplicate Qs) | 83.5 | Vanilla QE: 63.2 | 66.4 | **-17.1** (+3.2 vs. Vanilla QE) |
| **Table 8**: Frozen BGE-large-1.5 Transfer (nDCG@10) | **BEIR-14 Avg** | 52.8 | Vanilla QE: 55.1 | **56.1** | **+3.3** |
| **Table 8**: Frozen BGE-large-1.5 Transfer (nDCG@10) | Quora (duplicate Qs) | 89.0 | Vanilla QE: 87.9 | 88.0 | -1.0 (+0.1 vs. Vanilla QE) |

## 📚 Citation

If you find this work useful, please cite our EMNLP 2025 paper (and see [`CITATION.cff`](CITATION.cff)):

```bibtex
@inproceedings{yao-etal-2025-expandr,
    title = "{E}xpand{R}: Teaching Dense Retrievers Beyond Queries with {LLM} Guidance",
    author = "Yao, Sijia  and
      Huang, Pengcheng  and
      Liu, Zhenghao  and
      Gu, Yu  and
      Yan, Yukun  and
      Yu, Shi  and
      Yu, Ge",
    editor = "Christodoulopoulos, Christos  and
      Chakraborty, Tanmoy  and
      Rose, Carolyn  and
      Peng, Violet",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.emnlp-main.963/",
    doi = "10.18653/v1/2025.emnlp-main.963",
    pages = "19036--19054",
    ISBN = "979-8-89176-332-6"
}
```

## 📄 License

This repository is released under the [MIT License](LICENSE). Third-party vendored code in [`src/transformers/`](src/transformers/LICENSE) retains its original upstream **Apache-2.0** license notice.

## ✉️ Contact

If you have questions, suggestions, or bug reports, please open an issue or email:

```text
ysj1426746590@outlook.com
```
