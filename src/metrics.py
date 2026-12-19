import numpy as np
import pandas as pd


def ndcg_at_k(search_ids, item_ids, target, score, k=10):
    """Mean NDCG@k over searches with at least one positive target.

    Ties in score are broken by lexicographically smaller item_id, as in the checker.
    """
    df = pd.DataFrame({"s": search_ids, "i": item_ids, "t": target, "p": score})
    has_pos = df.groupby("s")["t"].transform("max") > 0
    df = df[has_pos]

    df = df.sort_values(["s", "p", "i"], ascending=[True, False, True])
    pos = df.groupby("s").cumcount().to_numpy()
    disc = 1.0 / np.log2(pos + 2)
    gain = np.where(pos < k, df["t"].to_numpy() * disc, 0.0)
    dcg = pd.Series(gain).groupby(df["s"].to_numpy()).sum()

    ideal = df.sort_values(["s", "t"], ascending=[True, False])
    ipos = ideal.groupby("s").cumcount().to_numpy()
    igain = np.where(ipos < k, ideal["t"].to_numpy() / np.log2(ipos + 2), 0.0)
    idcg = pd.Series(igain).groupby(ideal["s"].to_numpy()).sum()

    return float((dcg / idcg).mean())
