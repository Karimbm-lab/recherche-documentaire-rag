"""Dataset, models, parameters and file locations."""

from pathlib import Path

DATASET = "vidore/vidore_v3_energy"
LANGUAGE = "french"

BGE_M3 = "BAAI/bge-m3"
RERANKER = "BAAI/bge-reranker-v2-m3"
COLQWEN = "vidore/colqwen2.5-v0.2"

DENSE_MAX_LEN = 4096  # no page is cut (longest page: 2,692 tokens)
RERANK_MAX_LEN = 3072  # chosen beforehand: longest page + the question
RERANK_TOP_K = 50  # candidates re-scored by the reranker
RUN_DEPTH = 100  # pages kept per question in every ranking
RRF_K = 60  # standard value, fixed beforehand (not tuned on the test set)
N_BOOT = 1000
SEED = 0

# code, label, ranking file
PIPELINES = [
    ("A", "A · BM25", "A_bm25"),
    ("B", "B · BGE-M3 dense", "B_bge_m3_dense"),
    ("C", "C · BGE-M3 dense + reranker", "C_bge_m3_dense_rerank"),
    ("H", "H · Hybrid BM25 + BGE-M3 (RRF)", "H_hybride_rrf"),
    ("HR", "HR · Hybrid + reranker", "HR_hybride_rrf_rerank"),
    ("D", "D · ColQwen2.5 (page image)", "D_colqwen25"),
    ("F", "F · Fusion HR + ColQwen (RRF)", "F_fusion_HR_colqwen"),
]
LABELS = {code: label for code, label, _ in PIPELINES}
FILES = {code: file for code, _, file in PIPELINES}

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"  # French questions and relevance judgments (CC BY 4.0)
RUNS = ROOT / "runs"  # the 7 rankings evaluated in the README
RESULTS = ROOT / "results"
FIGURES = ROOT / "docs" / "figures"
