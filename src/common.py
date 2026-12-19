from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
KEY = ["search_id", "item_id"]
VALID_DAY = 4


def read_raw(name):
    path = DATA / f"{name}.csv.gz"
    if not path.exists():
        path = DATA / f"{name}.csv"
    types = {"search_id": str, "item_id": str, "query": str, "title": str}
    df = pd.read_csv(path, dtype=types, low_memory=False)
    df[["query", "title"]] = df[["query", "title"]].fillna("")
    return df


def load_features(name, columns=None):
    return pd.read_parquet(DATA / f"{name}_features.parquet", columns=columns)


def has_action(df):
    return df.groupby("search_id")["target"].transform("max") > 0


def rank_in_search(df, score):
    return pd.Series(score, index=df.index).groupby(df["search_id"]).rank(pct=True).to_numpy()


def save_predictions(df, score, name):
    OUTPUT.mkdir(exist_ok=True)
    df[KEY].assign(score=np.asarray(score)).to_parquet(OUTPUT / f"{name}.parquet", index=False)


def base_features(columns):
    from features import SEARCH_CONTEXT
    from item_history import ITEM_HISTORY
    from text_match import TEXT_MATCH

    skip = {"search_id", "item_id", "target", "day", "location_id", *SEARCH_CONTEXT, *TEXT_MATCH, *ITEM_HISTORY}
    return [c for c in columns if c not in skip]


def split_valid(valid):
    tune = valid["search_id"].str[-2:].apply(int, base=16) % 2 == 0
    return valid[tune], valid[~tune]
