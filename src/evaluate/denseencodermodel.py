import torch
import torch.distributed as dist
import numpy as np
from typing import List, Dict, Sequence, Union

try:
    from evaluate import dist_utils
    from evaluate import normalize_text
except ImportError:
    import dist_utils
    import normalize_text


class DenseEncoderModel:
    def __init__(
        self,
        query_encoder,
        doc_encoder=None,
        tokenizer=None,
        max_length=512,
        add_special_tokens=True,
        norm_query=False,
        norm_doc=False,
        lower_case=False,
        normalize_text=False,
    ):
        self.query_encoder = query_encoder
        self.doc_encoder = doc_encoder or query_encoder
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.add_special_tokens = add_special_tokens
        self.norm_query = norm_query
        self.norm_doc = norm_doc
        self.lower_case = lower_case
        self.normalize_text = normalize_text

    @staticmethod
    def _resolve_device(encoder) -> torch.device:
        if isinstance(encoder, torch.nn.Module):
            try:
                return next(encoder.parameters()).device
            except StopIteration:
                pass
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _preprocess_text(self, text: str) -> str:
        if self.normalize_text:
            text = normalize_text.normalize(text)
        if self.lower_case:
            text = text.lower()
        return text

    def _preprocess(
        self, texts: Sequence[Union[str, Sequence[str]]]
    ) -> List[Union[str, List[str]]]:
        processed = []
        for item in texts:
            if isinstance(item, (list, tuple)):
                processed.append([self._preprocess_text(sub) for sub in item])
            else:
                processed.append(self._preprocess_text(item))
        return processed

    def _encode_batches(self, texts: List[str], encoder_fn, batch_size: int) -> np.ndarray:
        if len(texts) == 0:
            return np.empty((0, 0), dtype=np.float32)

        encoder = getattr(encoder_fn, "__self__", self.query_encoder)
        device = self._resolve_device(encoder)
        allemb = []

        if dist.is_initialized():
            idx = np.array_split(range(len(texts)), dist.get_world_size())[dist.get_rank()]
            texts = [texts[i] for i in idx]

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            tokenized = self.tokenizer.batch_encode_plus(
                batch,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                add_special_tokens=self.add_special_tokens,
                return_tensors="pt",
            )
            tokenized = {k: v.to(device) for k, v in tokenized.items()}

            with torch.no_grad():
                output = encoder_fn(tokenized)
                if isinstance(output, tuple):
                    output = output[1]
                output = torch.nn.functional.normalize(output, dim=-1)
            allemb.append(output.cpu())

        embs = torch.cat(allemb, dim=0)
        if dist.is_initialized():
            embs = dist_utils.varsize_gather_nograd(embs.to(device)).cpu()

        return embs.numpy()

    def encode_queries(
        self,
        queries: Sequence[Union[str, Sequence[str]]],
        batch_size: int,
        **kwargs,
    ) -> np.ndarray:
        if len(queries) == 0:
            return np.empty((0, 0), dtype=np.float32)

        # Auto-detect paired [query, pseudo_doc] expansions vs. raw string queries.
        if isinstance(queries[0], (list, tuple)):
            return self._encode_queries_doc1_query_faster(queries, batch_size, **kwargs)

        raw_queries = self._preprocess(queries)
        return self._encode_batches(raw_queries, self.query_encoder.encode_query, batch_size)

    def _encode_queries_doc1_query_faster(
        self, queries: Sequence[Sequence[str]], batch_size: int, **kwargs
    ) -> np.ndarray:
        """
        queries: Sequence of [query, pseudo_doc] pairs.
        Returns: L2-normalized averaged query + pseudo-document embeddings: (q_emb + d_emb) * 0.5
        """
        if len(queries) == 0:
            return np.empty((0, 0), dtype=np.float32)

        q_device = self._resolve_device(self.query_encoder)
        d_device = self._resolve_device(self.doc_encoder)

        if dist.is_initialized():
            idx = np.array_split(range(len(queries)), dist.get_world_size())[dist.get_rank()]
            queries = [queries[i] for i in idx]

        query_texts = self._preprocess([q[0] for q in queries])
        pseudo_docs = self._preprocess([q[1] for q in queries])
        allemb = []

        with torch.no_grad():
            for i in range(0, len(query_texts), batch_size):
                q_batch = query_texts[i : i + batch_size]
                d_batch = pseudo_docs[i : i + batch_size]

                q_tok = self.tokenizer.batch_encode_plus(
                    q_batch,
                    max_length=self.max_length,
                    padding=True,
                    truncation=True,
                    add_special_tokens=self.add_special_tokens,
                    return_tensors="pt",
                )
                d_tok = self.tokenizer.batch_encode_plus(
                    d_batch,
                    max_length=self.max_length,
                    padding=True,
                    truncation=True,
                    add_special_tokens=self.add_special_tokens,
                    return_tensors="pt",
                )

                q_tok = {k: v.to(q_device) for k, v in q_tok.items()}
                d_tok = {k: v.to(d_device) for k, v in d_tok.items()}

                q_out = self.query_encoder.encode_query(q_tok)
                q_emb = q_out[1] if isinstance(q_out, tuple) else q_out
                d_out = self.doc_encoder.encode_passage(d_tok)
                d_emb = d_out[1] if isinstance(d_out, tuple) else d_out

                q_emb = torch.nn.functional.normalize(q_emb, dim=-1)
                d_emb = torch.nn.functional.normalize(d_emb, dim=-1)

                emb = (q_emb.cpu() + d_emb.cpu()) * 0.5
                allemb.append(emb)

        embs = torch.cat(allemb, dim=0)
        if dist.is_initialized():
            embs = dist_utils.varsize_gather_nograd(embs.to(q_device)).cpu()
        return embs.numpy()

    def encode_corpus(
        self, corpus: List[Dict[str, str]], batch_size: int, **kwargs
    ) -> np.ndarray:
        docs = [c["title"] + " " + c["text"] if c.get("title") else c["text"] for c in corpus]
        docs = self._preprocess(docs)
        return self._encode_batches(docs, self.doc_encoder.encode_passage, batch_size)
