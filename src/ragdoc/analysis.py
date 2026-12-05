"""Results by question type, hardest questions, and figures."""

import collections

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .data import as_list
from .metrics import top


def by_group(scores, groups, min_n, metric="nDCG@10"):
    """Mean score per group; groups = {question: [labels]}. Groups smaller than min_n are left out."""
    g = collections.defaultdict(list)
    for qid, v in scores[metric].items():
        for label in groups[qid]:
            g[label].append(v)
    return {label: (round(float(np.mean(v)), 3), len(v)) for label, v in g.items() if len(v) >= min_n}


def group_table(all_scores, groups, codes, min_n):
    """One row per group, one column per pipeline, hardest groups first (for the last pipeline)."""
    rows = {}
    for code in codes:
        for label, (mean, n) in by_group(all_scores[code], groups, min_n).items():
            rows.setdefault(f"{label} ({n} q.)", {})[code] = mean
    return pd.DataFrame(rows).T.sort_values(codes[-1])


def best_rank(run, qrels, qid):
    """Rank of the first relevant page (1 = first). None = not in the ranking."""
    ranks = [i + 1 for i, p in enumerate(top(run[qid], None)) if qrels[qid].get(p, 0) > 0]
    return min(ranks) if ranks else None


def hard_questions(runs, scores, qrels, queries):
    """Questions with no relevant page in the top 10, neither for HR nor for ColQwen."""
    info = queries.set_index(queries["query_id"].astype(str))
    hard = [q for q in qrels if scores["HR"].loc[q, "S@10"] == 0 and scores["D"].loc[q, "S@10"] == 0]
    return pd.DataFrame(
        [
            {
                "qid": q,
                "question": info.loc[q, "query"][:90],
                "types": ", ".join(as_list(info.loc[q, "query_types"])),
                "content": ", ".join(as_list(info.loc[q, "content_type"])),
                "relevant pages": len(qrels[q]),
                "rank BM25": best_rank(runs["A"], qrels, q),
                "rank HR": best_rank(runs["HR"], qrels, q),
                "rank D": best_rank(runs["D"], qrels, q),
                "rank F": best_rank(runs["F"], qrels, q),
            }
            for q in hard
        ]
    )


def examine(qid, runs, qrels, queries, pages, corpus=None, max_pages=3, n_chars=500):
    """A question, its relevant pages (with their rank in each pipeline) and the page ranked first by HR."""
    from IPython.display import display

    qid = str(qid)
    info = queries.set_index(queries["query_id"].astype(str)).loc[qid]
    row_of = {str(c): i for i, c in enumerate(pages["corpus_id"])}
    print("QUESTION:", info["query"])
    print("Types:", as_list(info["query_types"]), "| Content:", as_list(info["content_type"]))
    print("REFERENCE ANSWER:", str(info["answer"])[:400])
    good = sorted(qrels[qid].items(), key=lambda kv: -kv[1])
    print(
        f"\n--- {len(good)} relevant pages ({sum(s == 2 for _, s in good)} complete, "
        f"{sum(s == 1 for _, s in good)} partial) ---"
    )
    for p, s in good[:max_pages]:
        r = row_of[p]
        ranks = {
            c: (top(runs[c][qid], None).index(p) + 1 if p in runs[c][qid] else None) for c in ["A", "H", "HR", "D", "F"]
        }
        print(f"\nPage {p} (score {s}) - {pages.loc[r, 'doc_id']}, p. {pages.loc[r, 'page_number_in_doc']}")
        print("Rank in each pipeline:", ranks)
        print("Extracted text:", pages.loc[r, "markdown"][:n_chars].replace("\n", " "))
        if corpus is not None:
            img = corpus[r]["image"].copy()
            img.thumbnail((700, 700))
            display(img)
    p1 = top(runs["HR"][qid], 1)[0]
    r = row_of[p1]
    print(
        f"\n--- Page ranked first by HR: {p1} - {pages.loc[r, 'doc_id']}, p. {pages.loc[r, 'page_number_in_doc']}"
        f" - relevant: {'yes' if p1 in qrels[qid] else 'NO'} ---"
    )
    print("Extracted text:", pages.loc[r, "markdown"][:n_chars].replace("\n", " "))


# ---------- Figures ----------
COLORS = {
    "A": "#8c8c8c",
    "B": "#9ecae1",
    "C": "#4292c6",
    "H": "#a1d99b",
    "HR": "#31a354",
    "D": "#fd8d3c",
    "F": "#a63603",
}


def _finish(fig, save):
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()


def quality_vs_latency(scores, latency, save=None):
    """nDCG@10 (with its 95 % interval) against the median latency, log scale."""
    lat = dict(zip(latency["pipeline"], latency["median latency (ms)"]))
    fig, ax = plt.subplots(figsize=(8, 5))
    for code, label, _ in config.PIPELINES:
        v = scores[code]["nDCG@10"].values
        means = np.random.default_rng(config.SEED).choice(v, (config.N_BOOT, len(v))).mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        x = lat[label]
        ax.errorbar(
            x,
            v.mean(),
            yerr=[[v.mean() - low], [high - v.mean()]],
            fmt="o",
            ms=9,
            capsize=4,
            color=COLORS[code],
            label=label,
        )
        ax.annotate(code, (x, v.mean()), xytext=(8, 4), textcoords="offset points", fontsize=11, weight="bold")
    ax.set_xscale("log")
    ax.set_xlabel("Median latency per question (ms, log scale, GPU L4)")
    ax.set_ylabel("nDCG@10 (95 % interval)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Retrieval quality vs latency, 308 French questions")
    _finish(fig, save)


def heatmap(table, title, save=None):
    """nDCG@10 per group (rows) and pipeline (columns)."""
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(table) + 1.2))
    im = ax.imshow(table.values, cmap="Greens", vmin=0.4, vmax=0.7, aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, f"{table.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, label="nDCG@10")
    ax.set_title(title)
    _finish(fig, save)
