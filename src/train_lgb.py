import lightgbm as lgb
import numpy as np
import pandas as pd

from common import ROOT, VALID_DAY, base_features, has_action, load_features, rank_in_search, save_predictions, split_valid
from features import SEARCH_CONTEXT
from item_history import ITEM_HISTORY, item_history
from metrics import ndcg_at_k

PARAMS = dict(
    objective="rank_xendcg",
    metric="ndcg",
    ndcg_eval_at=[10],
    label_gain=[0, 1, 2, 3],
    learning_rate=0.02,
    num_leaves=31,
    min_data_in_leaf=500,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=10,
    verbose=-1,
    num_threads=4,
)
SEEDS = [0, 1, 2]
FULL_DATA_SCALE = 1.25


def dataset(df, cols):
    df = df[has_action(df)].sort_values("search_id", kind="stable")
    group = df.groupby("search_id", sort=False).size().to_numpy()
    return lgb.Dataset(df[cols], df["target"], group=group, categorical_feature=["category"], free_raw_data=False)


def fit(train, cols, seed, rounds, tune=None):
    params = {**PARAMS, "seed": seed}
    if tune is None:
        return lgb.train(params, dataset(train, cols), num_boost_round=rounds)
    return lgb.train(params, dataset(train, cols), num_boost_round=rounds, valid_sets=[dataset(tune, cols)],
                     callbacks=[lgb.early_stopping(200, verbose=False)])


def bagged(df, models, cols):
    return np.mean([rank_in_search(df, m.predict(df[cols], num_iteration=m.best_iteration or m.current_iteration())) for m in models], axis=0)


def report(valid, score):
    tune, holdout = split_valid(valid)
    s = pd.Series(score, index=valid.index)
    for part, d in [("tune", tune), ("holdout", holdout), ("day 4", valid)]:
        print(f"{part}: {ndcg_at_k(d.search_id, d.item_id, d.target, s[d.index]):.4f}")


def main():
    df = load_features("train")
    cols = base_features(df.columns) + SEARCH_CONTEXT + ITEM_HISTORY

    early = df.join(item_history(df, list(range(VALID_DAY))))
    train, valid = early[early.day < VALID_DAY], early[early.day == VALID_DAY]
    tune, _ = split_valid(valid)
    first = fit(train, cols, SEEDS[0], 5000, tune)
    best = first.best_iteration
    print("best iteration:", best)
    models = [first] + [fit(train, cols, seed, best) for seed in SEEDS[1:]]
    score = bagged(valid, models, cols)
    report(valid, score)
    save_predictions(valid, score, "lgb_valid")
    rounds = int(best * FULL_DATA_SCALE)
    del early, train, valid, tune

    test = load_features("test")
    full = pd.concat([df, test], ignore_index=True)
    full = full.join(item_history(full, list(range(VALID_DAY + 1))))
    train, test = full[full.day <= VALID_DAY], full[full.day > VALID_DAY]
    models = [fit(train, cols, seed, rounds) for seed in SEEDS]
    (ROOT / "models").mkdir(exist_ok=True)
    for seed, m in zip(SEEDS, models):
        m.save_model(str(ROOT / "models" / f"lgb_seed{seed}.txt"))
    save_predictions(test, bagged(test, models, cols), "lgb_test")
    print(f"test predictions saved, {rounds} rounds")


if __name__ == "__main__":
    main()
