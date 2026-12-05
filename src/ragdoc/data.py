"""ViDoRe V3 Energy: French questions, relevance judgments (qrels) and page texts."""

import collections
import json
from pathlib import Path

import pandas as pd

from . import config


def as_list(x):
    """Turn a pandas / numpy list cell into a plain Python list."""
    if isinstance(x, str) or not hasattr(x, "__len__"):
        return [x]
    return list(x)


def load_vidore(name=config.DATASET):
    """All parts of the dataset: corpus (pages), queries, qrels, documents_metadata."""
    from datasets import get_dataset_config_names, load_dataset

    data = {}
    for part in get_dataset_config_names(name):
        d = load_dataset(name, part)
        data[part] = d[list(d.keys())[0]]
    return data


def french_queries(data):
    queries = data["queries"].to_pandas()
    q = queries[queries["language"] == config.LANGUAGE].reset_index(drop=True)
    q = q[["query_id", "query", "query_types", "content_type", "answer"]].copy()
    q["query_types"] = q["query_types"].apply(as_list)
    q["content_type"] = q["content_type"].apply(as_list)
    return q


def build_qrels(data, query_ids):
    """{question: {page: score}}, score 2 = complete answer, 1 = partial."""
    ids = set(query_ids)
    qrels = collections.defaultdict(dict)
    for r in data["qrels"].to_pandas().itertuples():
        if r.query_id in ids:
            qrels[str(r.query_id)][str(r.corpus_id)] = int(r.score)
    return dict(qrels)


def page_texts(data):
    """Text extracted from each page (provided by ViDoRe), without the images."""
    pages = data["corpus"].remove_columns("image").to_pandas()
    return pages[["corpus_id", "doc_id", "page_number_in_doc", "markdown"]]


def save_questions(queries, qrels, folder=config.DATA):
    Path(folder).mkdir(parents=True, exist_ok=True)
    queries.to_json(Path(folder) / "queries_fr.jsonl", orient="records", lines=True, force_ascii=False)
    (Path(folder) / "qrels_fr.json").write_text(json.dumps(qrels))


def load_questions(folder=config.DATA):
    queries = pd.read_json(Path(folder) / "queries_fr.jsonl", lines=True)
    qrels = json.loads((Path(folder) / "qrels_fr.json").read_text())
    return queries, qrels


def save_run(run, code, folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / f"{config.FILES[code]}.json").write_text(json.dumps(run))


def load_run(code, folder=config.RUNS):
    return json.loads((Path(folder) / f"{config.FILES[code]}.json").read_text())
