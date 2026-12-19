import time

import numpy as np
import pandas as pd

from common import DATA, read_raw
from features import add_search_context, build
from text_match import build_text_match


def make(name):
    start = time.time()
    raw = read_raw(name)
    df = build(raw)
    df = add_search_context(df)
    df = pd.concat([df, build_text_match(df)], axis=1)
    df = df.drop(columns=["query", "title"])
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype(np.float32)
    df.to_parquet(DATA / f"{name}_features.parquet", index=False)
    print(f"{name}: {df.shape[0]} rows, {df.shape[1]} columns, {time.time() - start:.0f}s")


if __name__ == "__main__":
    for name in ["train", "test"]:
        make(name)
