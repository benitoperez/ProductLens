"""Pipeline A theme discovery: embeddings -> PCA -> HDBSCAN -> TF-IDF descriptions.

HDBSCAN is a density-based clustering algorithm (not a language model). Density estimates in
1024 dimensions are unreliable, so embeddings are first reduced with PCA (a linear, deterministic
projection). Points HDBSCAN cannot place confidently are labelled -1 ("unassigned"/outliers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

UNASSIGNED = "unassigned"

_EXTRA_STOP = {"app", "apps", "just", "like", "use", "using", "get", "really", "im", "it's", "dont", "don't",
               "even", "would", "one", "also", "please", "every", "time", "still", "make", "much", "can't",
               "cant", "know", "want", "thing", "things", "way", "lot", "got", "go"}


def cluster_embeddings(emb: np.ndarray, min_cluster_size: int | None = None, pca_dims: int = 15,
                       seed: int = 0) -> tuple[np.ndarray, dict]:
    """Returns integer labels (-1 = outlier) and the parameters used."""
    import hdbscan

    n = len(emb)
    if n == 0:
        return np.array([], dtype=int), {"note": "empty input"}
    if n < 6:
        return np.zeros(n, dtype=int), {"note": "too few reviews to cluster; single group", "n": n}
    mcs = min_cluster_size or max(4, min(15, n // 25))
    dims = int(min(pca_dims, n - 1, emb.shape[1]))
    reduced = PCA(n_components=dims, random_state=seed).fit_transform(emb)
    clusterer = hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=max(2, mcs // 2), metric="euclidean",
                                cluster_selection_method="leaf")
    labels = clusterer.fit_predict(reduced)
    if (labels >= 0).sum() == 0:  # everything noise -> retry with smaller clusters before giving up
        clusterer = hdbscan.HDBSCAN(min_cluster_size=max(3, mcs // 2), min_samples=2, metric="euclidean")
        labels = clusterer.fit_predict(reduced)
    return labels, {"min_cluster_size": mcs, "min_samples": max(2, mcs // 2), "pca_dims": dims,
                    "selection": "leaf", "n": n}


def describe_clusters(texts: list[str], labels: np.ndarray, emb: np.ndarray, n_keywords: int = 6,
                      n_reps: int = 3) -> dict[int, dict]:
    """TF-IDF (cluster-as-document, c-TF-IDF style) keywords + centroid-nearest representatives."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    stop = list(ENGLISH_STOP_WORDS | _EXTRA_STOP)
    ids = sorted(set(int(x) for x in labels) - {-1})
    if not ids:
        return {}
    docs = [" ".join(t for t, l in zip(texts, labels) if l == c) for c in ids]
    try:
        vec = TfidfVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=1, max_df=0.9 if len(ids) > 2 else 1.0,
                              sublinear_tf=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")
        mat = vec.fit_transform(docs)
        vocab = np.array(vec.get_feature_names_out())
    except ValueError:
        mat, vocab = None, np.array([])
    out = {}
    for row, c in enumerate(ids):
        idx = np.where(labels == c)[0]
        kws: list[str] = []
        if mat is not None and len(vocab):
            scores = mat[row].toarray().ravel()
            for j in scores.argsort()[::-1]:
                if scores[j] <= 0:
                    break
                w = vocab[j]
                if not any(w in k or k in w for k in kws):
                    kws.append(w)
                if len(kws) == n_keywords:
                    break
        centroid = emb[idx].mean(axis=0)
        sims = emb[idx] @ centroid
        reps = idx[np.argsort(-sims)[:n_reps]].tolist()
        name = " / ".join(kws[:3]) if kws else f"Cluster {c}"
        out[c] = {"keywords": kws, "rep_idx": reps, "theme_name": name.capitalize(),
                  "theme_description": f"Statistical cluster of {len(idx)} reviews; top terms: {', '.join(kws)}",
                  "size": int(len(idx))}
    return out


def themes_from_clusters(df: pd.DataFrame, labels: np.ndarray, desc: dict[int, dict], prefix: str) -> tuple[
        pd.DataFrame, list[dict]]:
    """Convert cluster output to the shared assignment/theme contract."""
    fids = df["feedback_id"].tolist()
    assign = pd.DataFrame({"feedback_id": fids,
                           "theme_id": [f"{prefix}-c{int(l)}" if l >= 0 else UNASSIGNED for l in labels]})
    themes = []
    for c, d in desc.items():
        members = [fids[i] for i in np.where(labels == c)[0]]
        themes.append({"theme_id": f"{prefix}-c{c}", "theme_name": d["theme_name"],
                       "theme_description": d["theme_description"], "keywords": d["keywords"],
                       "associated_feedback_ids": members,
                       "representative_feedback_ids": [fids[i] for i in d["rep_idx"]]})
    return assign, themes
