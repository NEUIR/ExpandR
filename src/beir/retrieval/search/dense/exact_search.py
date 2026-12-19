import logging
import os
import sys
from typing import Dict, List, Optional

import faiss
import numpy as np
import torch

from .util import cos_sim, dot_score

logger = logging.getLogger(__name__)


def _to_contiguous_float32(arr) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    return np.ascontiguousarray(arr, dtype=np.float32)


# Parent class for any dense model (supports FAISS GPU sharding and clean CPU fallback)
class DenseRetrievalExactSearch:
    def __init__(
        self,
        model,
        batch_size: int = 128,
        corpus_chunk_size: int = 50000,
        dataname: str = None,
        **kwargs,
    ):
        # model is a class that provides encode_corpus() and encode_queries()
        self.model = model
        self.batch_size = batch_size
        self.dataname = dataname
        self.score_functions = {
            "cos_sim": self.cosine_similarity,
            "dot": self.dot_product_faiss,
        }
        self.score_function_desc = {
            "cos_sim": "Cosine Similarity",
            "dot": "Dot Product",
        }
        self.corpus_chunk_size = corpus_chunk_size
        self.show_progress_bar = True  # TODO: implement no progress bar if false
        self.convert_to_tensor = True
        self.results = {}

        # Initialize FAISS GPU resources only when CUDA + faiss-gpu are available
        self.num_gpus = (
            faiss.get_num_gpus()
            if (torch.cuda.is_available() and hasattr(faiss, "get_num_gpus"))
            else 0
        )
        self.use_gpu = self.num_gpus > 0 and hasattr(faiss, "StandardGpuResources")
        self.res = faiss.StandardGpuResources() if self.use_gpu else None

    def cosine_similarity(self, query_embeddings, corpus_embeddings):
        q_emb = _to_contiguous_float32(query_embeddings).copy()
        c_emb = _to_contiguous_float32(corpus_embeddings).copy()
        faiss.normalize_L2(q_emb)
        faiss.normalize_L2(c_emb)

        if not self.use_gpu and sys.platform == "darwin" and hasattr(faiss, "omp_set_num_threads"):
            faiss.omp_set_num_threads(1)
        index = faiss.IndexFlatIP(q_emb.shape[1])
        if self.use_gpu and self.res is not None:
            index = faiss.index_cpu_to_gpu(self.res, 0, index)
        index.add(c_emb)
        distances, indices = index.search(q_emb, self.top_k)
        return distances, indices

    def dot_product_faiss(self, query_embeddings, corpus_embeddings):
        q_emb = _to_contiguous_float32(query_embeddings)
        c_emb = _to_contiguous_float32(corpus_embeddings)
        dim = q_emb.shape[1]

        num_gpus = (
            faiss.get_num_gpus()
            if (
                torch.cuda.is_available()
                and hasattr(faiss, "get_num_gpus")
                and hasattr(faiss, "StandardGpuResources")
            )
            else 0
        )

        if num_gpus == 0:
            logger.info("No CUDA/FAISS GPU detected; using CPU IndexFlatIP for FAISS search.")
            if sys.platform == "darwin" and hasattr(faiss, "omp_set_num_threads"):
                faiss.omp_set_num_threads(1)
            cpu_index = faiss.IndexFlatIP(dim)
            cpu_index.add(c_emb)

            all_scores, all_indices = [], []
            for i in range(0, len(q_emb), self.batch_size):
                q_batch = q_emb[i : i + self.batch_size]
                D, I = cpu_index.search(q_batch, self.top_k)
                all_scores.append(D)
                all_indices.append(I)

            return np.vstack(all_scores), np.vstack(all_indices)

        active_gpus = min(num_gpus, len(c_emb))
        logger.info(f"Using {active_gpus} GPU(s) for FAISS search.")

        gpu_resources = [faiss.StandardGpuResources() for _ in range(active_gpus)]
        gpu_indices = []
        index_offsets = []

        shard_size = max(1, len(c_emb) // active_gpus)

        for i in range(active_gpus):
            start = i * shard_size
            end = (i + 1) * shard_size if i < active_gpus - 1 else len(c_emb)
            sub_corpus = c_emb[start:end]

            cpu_index = faiss.IndexFlatIP(dim)
            gpu_index = faiss.index_cpu_to_gpu(gpu_resources[i], i, cpu_index)
            gpu_index.add(sub_corpus)
            gpu_indices.append(gpu_index)
            index_offsets.append(start)

        logger.info("All FAISS indices loaded onto GPUs. Start searching...")

        all_scores, all_indices = [], []
        for i in range(0, len(q_emb), self.batch_size):
            q_batch = q_emb[i : i + self.batch_size]
            batch_scores, batch_indices = [], []

            for j, gpu_index in enumerate(gpu_indices):
                D, I = gpu_index.search(q_batch, self.top_k)
                I = np.where(I >= 0, I + index_offsets[j], -1)
                batch_scores.append(D)
                batch_indices.append(I)

            batch_scores = np.hstack(batch_scores)
            batch_indices = np.hstack(batch_indices)

            k = min(self.top_k, batch_scores.shape[1])
            topk_idx = np.argsort(batch_scores, axis=1)[:, -k:][:, ::-1]
            topk_scores = np.take_along_axis(batch_scores, topk_idx, axis=1)
            topk_indices = np.take_along_axis(batch_indices, topk_idx, axis=1)

            all_scores.append(topk_scores)
            all_indices.append(topk_indices)

        distances = np.vstack(all_scores)
        indices = np.vstack(all_indices)
        return distances, indices

    def search(
        self,
        corpus: Dict[str, Dict[str, str]],
        queries: Dict[str, str],
        top_k: int,
        score_function: str,
        embeddings_file: Optional[str] = "corpus_embeddings.npy",
        return_sorted: bool = False,
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        self.top_k = top_k

        logger.info("Dataname is {}".format(self.dataname))
        if score_function not in self.score_functions:
            raise ValueError(
                "Score function: {} must be either (cos_sim) for cosine similarity or (dot) for dot product".format(
                    score_function
                )
            )

        logger.info("Encoding Queries...")
        query_ids = list(queries.keys())
        self.results = {qid: {} for qid in query_ids}
        query_list = [queries[qid] for qid in query_ids]

        if len(query_list) == 0 or len(corpus) == 0:
            return self.results

        query_embeddings = self.model.encode_queries(
            query_list, batch_size=self.batch_size, show_progress_bar=self.show_progress_bar
        )
        query_embeddings = _to_contiguous_float32(query_embeddings)

        logger.info("Sorting Corpus by document length (Longest first)...")
        corpus_ids = sorted(
            corpus,
            key=lambda k: len(corpus[k].get("title", "") + corpus[k].get("text", "")),
            reverse=True,
        )
        corpus_list = [corpus[cid] for cid in corpus_ids]

        if self.dataname != "cqadupstack":
            if embeddings_file and os.path.exists(embeddings_file):
                logger.info("Loading precomputed corpus embeddings from file...")
                corpus_embeddings = np.load(embeddings_file)
            else:
                logger.info("Encoding Corpus in batches... Warning: This might take a while!")
                logger.info(
                    "Scoring Function: {} ({})".format(
                        self.score_function_desc[score_function], score_function
                    )
                )

                itr = range(0, len(corpus_list), self.corpus_chunk_size)
                corpus_embeddings_list = []

                for batch_num, corpus_start_idx in enumerate(itr):
                    logger.info("Encoding Batch {}/{}...".format(batch_num + 1, len(itr)))
                    corpus_end_idx = min(corpus_start_idx + self.corpus_chunk_size, len(corpus_list))

                    sub_corpus_embeddings = self.model.encode_corpus(
                        corpus_list[corpus_start_idx:corpus_end_idx],
                        batch_size=self.batch_size,
                        show_progress_bar=self.show_progress_bar,
                    )
                    corpus_embeddings_list.append(sub_corpus_embeddings)

                corpus_embeddings = np.concatenate(corpus_embeddings_list, axis=0)

                if embeddings_file:
                    emb_dir = os.path.dirname(os.path.abspath(embeddings_file))
                    if emb_dir:
                        os.makedirs(emb_dir, exist_ok=True)
                    np.save(embeddings_file, corpus_embeddings)

        else:
            logger.info("Encoding Corpus in batches... Warning: This might take a while!")
            logger.info(
                "Scoring Function: {} ({})".format(
                    self.score_function_desc[score_function], score_function
                )
            )

            itr = range(0, len(corpus_list), self.corpus_chunk_size)
            corpus_embeddings_list = []

            for batch_num, corpus_start_idx in enumerate(itr):
                logger.info("Encoding Batch {}/{}...".format(batch_num + 1, len(itr)))
                corpus_end_idx = min(corpus_start_idx + self.corpus_chunk_size, len(corpus_list))

                sub_corpus_embeddings = self.model.encode_corpus(
                    corpus_list[corpus_start_idx:corpus_end_idx],
                    batch_size=self.batch_size,
                    show_progress_bar=self.show_progress_bar,
                )
                corpus_embeddings_list.append(sub_corpus_embeddings)

            corpus_embeddings = np.concatenate(corpus_embeddings_list, axis=0)

        logger.info("Successfully encoding Corpus!")
        corpus_embeddings = _to_contiguous_float32(corpus_embeddings)

        distances, indices = self.score_functions[score_function](
            query_embeddings, corpus_embeddings
        )

        num_corpus = len(corpus_ids)
        for query_itr in range(len(query_embeddings)):
            query_id = query_ids[query_itr]
            self.results[query_id] = {}
            for sub_corpus_id, score in zip(indices[query_itr], distances[query_itr]):
                sub_corpus_id = int(sub_corpus_id)
                # Filter FAISS -1 sentinel padding when len(corpus) < top_k
                if sub_corpus_id < 0 or sub_corpus_id >= num_corpus:
                    continue
                corpus_id = corpus_ids[sub_corpus_id]
                if corpus_id != query_id:
                    self.results[query_id][corpus_id] = float(score)

        return self.results
