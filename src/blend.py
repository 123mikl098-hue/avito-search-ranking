import numpy as np
import pandas as pd

from common import KEY, OUTPUT, load_features, split_valid
from metrics import ndcg_at_k

MODELS = ["lgb", "catboost"]
LGB_WEIGHT = 0.5


def load(part):
    frames = [pd.read_parquet(OUTPUT / f"{m}_{part}.parquet").sort_values(KEY, ignore_index=True) for m in MODELS]
    keys = frames[0][KEY]
    ranks = []
    for f in frames:
        assert f[KEY].equals(keys)
        ranks.append(f.groupby("search_id")["score"].rank(pct=True).to_numpy())
    return keys, np.column_stack(ranks)


def main():
    keys, valid = load("valid")
    keys = keys.merge(load_features("train", KEY + ["target"]), on=KEY, how="left")

    blend = pd.Series(valid @ np.array([LGB_WEIGHT, 1 - LGB_WEIGHT]), index=keys.index)
    tune, holdout = split_valid(keys)
    for part, d in [("tune", tune), ("holdout", holdout), ("day 4", keys)]:
        print(f"blend {part}: {ndcg_at_k(d.search_id, d.item_id, d.target, blend[d.index]):.4f}")

    keys, test = load("test")
    keys.assign(score=test @ np.array([LGB_WEIGHT, 1 - LGB_WEIGHT])).to_csv(OUTPUT / "submission.csv", index=False)
    print(f"saved {OUTPUT / 'submission.csv'}")


if __name__ == "__main__":
    main()
