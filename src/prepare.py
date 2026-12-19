import time

import numpy as np
import pandas as pd

from common import DATA, read_raw
from features import add_search_context, build
from text_match import Vocabulary, build_text_match


def make(name, raw, vocab, query_price):
    start = time.time()
    df = add_search_context(build(raw))
    df = pd.concat([df, build_text_match(df, vocab, query_price)], axis=1)
    df = df.drop(columns=["query", "title"])
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype(np.float32)
    df.to_parquet(DATA / f"{name}_features.parquet", index=False)
    print(f"{name}: {df.shape[0]} rows, {df.shape[1]} columns, {time.time() - start:.0f}s")


def main():
    raws = {name: read_raw(name) for name in ["train", "test"]}
    both = pd.concat([raws["train"], raws["test"]], ignore_index=True)
    vocab = Vocabulary(both["title"], both["query"])
    query_price = np.log1p(both["price"].clip(lower=0)).groupby(both["query"]).median()
    del both
    for name, raw in raws.items():
        make(name, raw, vocab, query_price)


if __name__ == "__main__":
    main()
