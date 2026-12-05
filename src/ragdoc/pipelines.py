"""The retrieval pipelines (BM25, BGE-M3, reranker, ColQwen2.5) and the end-to-end latency test.

Each ranking is {question_id: {page_id: score}} with the RUN_DEPTH best pages.
"""

import time

import numpy as np
import torch

from . import config
from .metrics import rrf, top


# ---------- A. BM25 on the page text ----------
def french_stemmer():
    try:
        import Stemmer

        return Stemmer.Stemmer("french")
    except ImportError:  # fallback if PyStemmer does not install
        import snowballstemmer

        return snowballstemmer.stemmer("french")


def build_bm25(texts, stemmer):
    import bm25s

    bm25 = bm25s.BM25()  # standard parameters: k1=1.5, b=0.75
    bm25.index(bm25s.tokenize(texts, stopwords="fr", stemmer=stemmer, show_progress=False), show_progress=False)
    return bm25


def run_bm25(bm25, stemmer, page_ids, q_ids, q_texts, k=config.RUN_DEPTH):
    import bm25s

    tokens = bm25s.tokenize(q_texts, stopwords="fr", stemmer=stemmer, show_progress=False)
    idx, scores = bm25.retrieve(tokens, k=k, show_progress=False)
    return {qid: {page_ids[j]: float(s) for j, s in zip(idx[i], scores[i])} for i, qid in enumerate(q_ids)}


# ---------- B. BGE-M3 dense (one vector per page) ----------
def load_bge_m3():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(config.BGE_M3, device="cuda")
    model.half()  # fp16: half the memory, faster
    model.max_seq_length = config.DENSE_MAX_LEN
    return model


def encode_pages_dense(model, texts):
    return model.encode(texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)


def run_dense(model, pages_emb, page_ids, q_ids, q_texts, k=config.RUN_DEPTH):
    Q = model.encode(q_texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    S = Q @ pages_emb.T  # one score per (question, page)
    best = np.argsort(-S, axis=1)[:, :k]
    return {qid: {page_ids[j]: float(S[i, j]) for j in best[i]} for i, qid in enumerate(q_ids)}


# ---------- C / HR. Reranker: question and page read together ----------
def load_reranker():
    from sentence_transformers import CrossEncoder

    reranker = CrossEncoder(config.RERANKER, max_length=config.RERANK_MAX_LEN, device="cuda")
    reranker.model.half()
    return reranker


def rerank(reranker, run, page_text, q_ids, q_texts, k=config.RERANK_TOP_K, batch_size=16):
    """For each question, re-score the k first pages of the ranking."""
    out = {}
    for qid, q in zip(q_ids, q_texts):
        candidates = top(run[qid], k)
        scores = reranker.predict(
            [(q, page_text[p]) for p in candidates], batch_size=batch_size, show_progress_bar=False
        )
        out[qid] = {p: float(s) for p, s in zip(candidates, scores)}
    return out


# ---------- D. ColQwen2.5 on the page images (one vector per image patch) ----------
def load_colqwen():
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

    model = ColQwen2_5.from_pretrained(
        config.COLQWEN, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    return model, ColQwen2_5_Processor.from_pretrained(config.COLQWEN)


def encode_pages_colqwen(model, processor, corpus, batch=8):
    emb = []
    for i in range(0, len(corpus), batch):
        with torch.no_grad():
            e = model(**processor.process_images(corpus[i : i + batch]["image"]).to(model.device))
        emb.extend(torch.unbind(e.to("cpu")))
    return emb


def run_colqwen(model, processor, pages_emb, page_ids, q_ids, q_texts, k=config.RUN_DEPTH):
    with torch.no_grad():
        q_emb = []
        for i in range(0, len(q_texts), 32):
            e = model(**processor.process_queries(q_texts[i : i + 32]).to(model.device))
            q_emb.extend(torch.unbind(e.to("cpu")))
    try:
        S = processor.score_multi_vector(q_emb, pages_emb, device="cuda")  # MaxSim score
    except TypeError:
        S = processor.score_multi_vector(q_emb, pages_emb)
    S = S.float().cpu().numpy()
    best = np.argsort(-S, axis=1)[:, :k]
    return {qid: {page_ids[j]: float(S[i, j]) for j in best[i]} for i, qid in enumerate(q_ids)}


# ---------- End-to-end latency: one question at a time, all models on the same GPU ----------
def single_query_pipelines(
    bm25, stemmer, bge, dense_emb, reranker, colqwen, processor, colqwen_emb, page_ids, page_text
):
    """Each pipeline as a function: question -> {page: score}. Embeddings must already be on the GPU."""
    import bm25s

    def rerank_one(q, run, k=config.RERANK_TOP_K):
        cand = top(run, k)
        s = reranker.predict([(q, page_text[p]) for p in cand], batch_size=16, show_progress_bar=False)
        return {p: float(x) for p, x in zip(cand, s)}

    def fuse(*runs):
        return rrf(*[{"q": r} for r in runs])["q"]

    def A(q):
        i, s = bm25.retrieve(
            bm25s.tokenize([q], stopwords="fr", stemmer=stemmer, show_progress=False),
            k=config.RUN_DEPTH,
            show_progress=False,
        )
        return {page_ids[j]: float(x) for j, x in zip(i[0], s[0])}

    def B(q):
        qv = bge.encode([q], normalize_embeddings=True, convert_to_tensor=True).half()
        v, i = torch.topk(dense_emb @ qv[0], config.RUN_DEPTH)
        return {page_ids[j]: float(x) for j, x in zip(i.tolist(), v.tolist())}

    def D(q):
        with torch.no_grad():
            qe = colqwen(**processor.process_queries([q]).to(colqwen.device))
            s = processor.score_multi_vector(list(torch.unbind(qe)), colqwen_emb, device="cuda")[0]
        v, i = torch.topk(s.float(), config.RUN_DEPTH)
        return {page_ids[j]: float(x) for j, x in zip(i.tolist(), v.tolist())}

    def C(q):
        return rerank_one(q, B(q))

    def H(q):
        return fuse(A(q), B(q))

    def HR(q):
        return rerank_one(q, H(q))

    def F(q):
        return fuse(HR(q), D(q))  # HR then D, one after the other

    return {"A": A, "B": B, "C": C, "H": H, "HR": HR, "D": D, "F": F}


def measure_latency(pipes, saved_runs, q_ids, q_texts, n=50, warmup=3):
    """Median and p95 latency on n questions, after a few warm-up questions,
    and the share of the top 10 identical to the evaluated ranking."""
    sample = list(zip(q_ids, q_texts))[:n]
    rows = []
    for code, f in pipes.items():
        for _, q in sample[:warmup]:
            f(q)  # GPU warm-up, not timed
        lat, same = [], []
        for qid, q in sample:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = f(q)
            torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000)
            same.append(len(set(top(res, 10)) & set(top(saved_runs[code][qid], 10))) / 10)
        rows.append(
            {
                "pipeline": config.LABELS[code],
                "median latency (ms)": round(float(np.median(lat)), 1),
                "p95 (ms)": round(float(np.percentile(lat, 95)), 1),
                "top 10 identical to evaluated run": f"{np.mean(same):.0%}",
            }
        )
    return rows
