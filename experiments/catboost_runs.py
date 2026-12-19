import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
from catboost import CatBoostRanker, Pool

from common import VALID_DAY, base_features, has_action, load_features, split_valid
from item_history import ITEM_HISTORY, item_history
from metrics import ndcg_at_k
from text_match import TEXT_MATCH

CAT = ["category", "location_id"]
BASE = dict(loss_function="YetiRank", learning_rate=0.15, depth=6, l2_leaf_reg=3, iterations=400,
            eval_metric="NDCG:top=10;type=Base;denominator=LogPosition", metric_period=50,
            thread_count=4, random_seed=0, verbose=0)
RUNS = {
    "yetirank_base": dict(),
    "yetirank_item_history": dict(extra=ITEM_HISTORY),
    "yetirank_item_history_long": dict(extra=ITEM_HISTORY, fraction=1.0,
                                       params=dict(learning_rate=0.08, iterations=1200)),
}


def pool(df, cols):
    return Pool(df[cols], label=df["target"], group_id=df["search_id"].to_numpy(), cat_features=CAT)


def run(name, df, extra=(), params=None, fraction=0.7):
    start = time.time()
    cols = [c for c in base_features(df.columns) if c not in CAT] + TEXT_MATCH + list(extra) + CAT
    train = df[(df.day < VALID_DAY) & has_action(df)]
    if fraction < 1:
        ids = train["search_id"].drop_duplicates().sample(frac=fraction, random_state=0)
        train = train[train["search_id"].isin(ids)]
    valid = df[df.day == VALID_DAY].sort_values("search_id", kind="stable")
    tune, holdout = split_valid(valid)
    model = CatBoostRanker(use_best_model=True, **{**BASE, **(params or {})})
    model.fit(pool(train.sort_values("search_id", kind="stable"), cols), eval_set=pool(tune[has_action(tune)], cols))
    pred = pd.Series(model.predict(valid[cols]), index=valid.index)
    scores = {part: ndcg_at_k(d.search_id, d.item_id, d.target, pred[d.index]) for part, d in
              [("tune", tune), ("holdout", holdout), ("day4", valid)]}
    print(f"{name}: holdout {scores['holdout']:.4f} tune {scores['tune']:.4f} day4 {scores['day4']:.4f} "
          f"iters {model.get_best_iteration() + 1} {time.time() - start:.0f}s", flush=True)
    return pred


if __name__ == "__main__":
    df = load_features("train")
    df = df.join(item_history(df, list(range(VALID_DAY))))
    df[CAT] = df[CAT].astype(str)
    for name in sys.argv[1:] or list(RUNS):
        pred = run(name, df, **RUNS[name])
        df.loc[pred.index, ["search_id", "item_id"]].assign(score=pred).to_parquet(
            Path(__file__).parent / "logs" / f"{name}.parquet", index=False)
