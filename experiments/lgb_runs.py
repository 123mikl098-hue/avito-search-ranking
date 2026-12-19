import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import lightgbm as lgb
import pandas as pd

from common import VALID_DAY, base_features, has_action, load_features, split_valid
from features import SEARCH_CONTEXT
from item_history import ITEM_HISTORY, item_history
from metrics import ndcg_at_k

BASE = dict(
    objective="rank_xendcg", metric="ndcg", ndcg_eval_at=[10], label_gain=[0, 1, 2, 3],
    learning_rate=0.02, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.7,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=4, seed=0,
)
STALE = ["user_views_7d", "user_logcat_views_7d", "user_logcat_hours_since_view", "user_item_hours_since_view",
         "user_logcat_view_share_7d", "logcat_views_per_total", "user_logcat_median_view_price_7d"]

RUNS = {
    "xendcg_labels_013": dict(),
    "xendcg_labels_012": dict(label_map={3: 2}),
    "lambdarank_gain_013": dict(params=dict(objective="lambdarank", lambdarank_truncation_level=20)),
    "xendcg_012_no_stale": dict(label_map={3: 2}, drop=STALE),
    "xendcg_012_leaves63": dict(label_map={3: 2}, params=dict(num_leaves=63, min_data_in_leaf=300)),
    "xendcg_item_history": dict(extra=ITEM_HISTORY),
    "xendcg_item_history_no_stale": dict(extra=ITEM_HISTORY, drop=STALE),
}


def dataset(df, cols, label_map):
    df = df[has_action(df)].sort_values("search_id", kind="stable")
    label = df["target"].replace(label_map) if label_map else df["target"]
    group = df.groupby("search_id", sort=False).size().to_numpy()
    return lgb.Dataset(df[cols], label, group=group, categorical_feature=["category"], free_raw_data=False)


def run(name, df, label_map=None, params=None, drop=(), extra=()):
    start = time.time()
    cols = [c for c in base_features(df.columns) + SEARCH_CONTEXT + list(extra) if c not in drop]
    train, valid = df[df.day < VALID_DAY], df[df.day == VALID_DAY]
    tune, holdout = split_valid(valid)
    p = {**BASE, **(params or {})}
    if label_map:
        p["label_gain"] = [0, 1, 3]
    model = lgb.train(p, dataset(train, cols, label_map), num_boost_round=5000,
                      valid_sets=[dataset(tune, cols, label_map)],
                      callbacks=[lgb.early_stopping(200, verbose=False)])
    pred = pd.Series(model.predict(valid[cols], num_iteration=model.best_iteration), index=valid.index)
    scores = {part: ndcg_at_k(d.search_id, d.item_id, d.target, pred[d.index]) for part, d in
              [("tune", tune), ("holdout", holdout), ("day4", valid)]}
    print(f"{name}: holdout {scores['holdout']:.4f} tune {scores['tune']:.4f} day4 {scores['day4']:.4f} "
          f"iters {model.best_iteration} {time.time() - start:.0f}s", flush=True)
    return pred


if __name__ == "__main__":
    df = load_features("train")
    df = df.join(item_history(df, list(range(VALID_DAY))))
    names = sys.argv[1:] or list(RUNS)
    for name in names:
        pred = run(name, df, **RUNS[name])
        df.loc[pred.index, ["search_id", "item_id"]].assign(score=pred).to_parquet(
            Path(__file__).parent / "logs" / f"{name}.parquet", index=False)
