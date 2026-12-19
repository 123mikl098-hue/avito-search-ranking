import numpy as np
import pandas as pd

from common import KEY, OUTPUT, load_features
from metrics import ndcg_at_k

MODELS = ["lgb", "catboost"]
WEIGHTS = np.linspace(0, 1, 21)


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

    def score(w):
        return ndcg_at_k(keys.search_id, keys.item_id, keys.target, valid @ np.array([w, 1 - w]))

    for i, m in enumerate(MODELS):
        print(f"{m}: {score(1 - i):.4f}")
    best = max(WEIGHTS, key=score)
    print(f"blend: {score(best):.4f} with lgb weight {best:.2f}")

    keys, test = load("test")
    keys.assign(score=test @ np.array([best, 1 - best])).to_csv(OUTPUT / "submission.csv", index=False)
    print(f"saved {OUTPUT / 'submission.csv'}")


if __name__ == "__main__":
    main()
