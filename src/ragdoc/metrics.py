"""Scoring grid shared by all pipelines, bootstrap confidence intervals, RRF fusion."""

import collections

import numpy as np
import pandas as pd

from . import config


def top(scores, k):
    """Pages of a {page: score} dict, best first, cut at k."""
    return sorted(scores, key=scores.get, reverse=True)[:k]


def ndcg_at_k(ranking, relevance, k=10):
    """nDCG@k with gain = score (1 or 2), as in trec_eval / MTEB."""
    dcg = sum(relevance.get(p, 0) / np.log2(i + 2) for i, p in enumerate(ranking[:k]))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranking, relevance, k):
    """Share of the relevant pages (score 1 or 2) found in the top k."""
    good = {p for p, s in relevance.items() if s > 0}
    return len(good & set(ranking[:k])) / len(good)


def success_at_k(ranking, relevance, k=10):
    """1 if at least one relevant page is in the top k."""
    return float(any(relevance.get(p, 0) > 0 for p in ranking[:k]))


def evaluate(run, qrels):
    """run = {question: {page: score}} -> one row of scores per question."""
    scores = {}
    for qid, relevance in qrels.items():
        ranking = top(run.get(qid, {}), None)
        scores[qid] = {
            "nDCG@10": ndcg_at_k(ranking, relevance, 10),
            "S@10": success_at_k(ranking, relevance, 10),
            "R@10": recall_at_k(ranking, relevance, 10),
            "R@50": recall_at_k(ranking, relevance, 50),
        }
    return pd.DataFrame(scores).T


def summarize(scores, name, n_boot=config.N_BOOT, seed=config.SEED):
    """Mean of each metric with its 95 % bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    row = {"pipeline": name}
    for m in scores.columns:
        v = scores[m].values
        means = rng.choice(v, (n_boot, len(v))).mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        row[m] = f"{v.mean():.3f} [{low:.3f}–{high:.3f}]"
    return row


def compare(scores_a, scores_b, metric="nDCG@10", n_boot=config.N_BOOT, seed=config.SEED):
    """Paired bootstrap on the same questions: B - A with its 95 % interval."""
    rng = np.random.default_rng(seed)
    q = scores_a.index.intersection(scores_b.index)
    diff = (scores_b.loc[q, metric] - scores_a.loc[q, metric]).values
    means = rng.choice(diff, (n_boot, len(diff))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "B - A": round(float(diff.mean()), 3),
        "IC95": f"[{low:+.3f} ; {high:+.3f}]",
        "significant": bool(low > 0 or high < 0),
    }


def rrf(*runs, k=config.RRF_K, depth=config.RUN_DEPTH):
    """Reciprocal Rank Fusion: each page gets the sum of 1 / (k + rank) over the rankings."""
    fused = {}
    for qid in runs[0]:
        s = collections.defaultdict(float)
        for run in runs:
            for rank, p in enumerate(top(run[qid], depth), start=1):
                s[p] += 1.0 / (k + rank)
        fused[qid] = dict(sorted(s.items(), key=lambda kv: -kv[1])[:depth])
    return fused
