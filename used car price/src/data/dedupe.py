"""Find copies of the same car (reposts, edited prices) so that they never sit in both train and test (D6).

Two listings are linked when either
    1. their fingerprint matches: same model, year, mileage rounded to 1,000 km, price rounded to Rs. 50,000 and
       town; or
    2. their descriptions are near-identical (TF-IDF cosine > 0.9, at least 5 words) AND model and year match.
       Model and year must match because dealers reuse one template text for different cars.
Linked listings form a duplicate group (connected components, so links chain: A~B and B~C puts A, B, C together).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TEXT_THRESHOLD = 0.9
MIN_WORDS = 5


def fingerprint(df: pd.DataFrame) -> pd.Series:
    mileage = (df["mileage_km"] / 1_000).round().fillna(-1).astype(int).astype(str)
    price = (df["price_lkr"] / 50_000).round().astype(int).astype(str)
    return df["model_key"] + "|" + df["yom"].astype(str) + "|" + mileage + "|" + price + "|" + df["town"].str.lower()


def _text_links(df: pd.DataFrame) -> list[tuple[int, int]]:
    links = []
    text = df["description_clean"].fillna("")
    long_enough = text.str.split().str.len() >= MIN_WORDS
    for _, part in df[long_enough].groupby(["model_key", "yom"]):
        if len(part) < 2:
            continue
        positions = df.index.get_indexer(part.index)
        sims = cosine_similarity(TfidfVectorizer().fit_transform(text.loc[part.index]))
        rows, cols = np.where(np.triu(sims, k=1) > TEXT_THRESHOLD)
        links.extend(zip(positions[rows], positions[cols], strict=True))
    return links


def assign_dup_groups(df: pd.DataFrame) -> pd.Series:
    """Integer duplicate-group id per row (same index as df)."""
    n = len(df)
    links = []
    for _, positions in pd.Series(range(n)).groupby(fingerprint(df).to_numpy()):
        first = positions.iloc[0]
        links.extend((first, other) for other in positions.iloc[1:])
    links.extend(_text_links(df))
    if links:
        a, b = map(np.array, zip(*links, strict=True))
    else:
        a = b = np.array([], dtype=int)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return pd.Series(labels, index=df.index, name="dup_group")


def keep_latest(df: pd.DataFrame) -> pd.DataFrame:
    """One row per duplicate group: the most recently posted listing."""
    return (
        df.sort_values(["dup_group", "posted_at", "listing_id"])
        .groupby("dup_group", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
