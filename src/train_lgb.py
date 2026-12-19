import lightgbm as lgb
import numpy as np

from common import ROOT, VALID_DAY, base_features, has_action, load_features, rank_in_search, save_predictions
from features import SEARCH_CONTEXT
from metrics import ndcg_at_k

PARAMS = dict(
    objective="rank_xendcg",
    metric="ndcg",
    ndcg_eval_at=[10],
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
SEEDS = [0, 1]
FULL_DATA_SCALE = 1.25


def dataset(df, cols):
    df = df[has_action(df)].sort_values("search_id", kind="stable")
    group = df.groupby("search_id", sort=False).size().to_numpy()
    return lgb.Dataset(df[cols], df["target"], group=group, categorical_feature=["category"], free_raw_data=False)


def fit(train, cols, seed, rounds, valid=None):
    params = {**PARAMS, "seed": seed}
    if valid is None:
        return lgb.train(params, dataset(train, cols), num_boost_round=rounds)
    return lgb.train(params, dataset(train, cols), num_boost_round=rounds, valid_sets=[dataset(valid, cols)],
                     callbacks=[lgb.early_stopping(200, verbose=False)])


def bagged(df, models, cols):
    return np.mean([rank_in_search(df, m.predict(df[cols], num_iteration=m.best_iteration or None)) for m in models], axis=0)


def main():
    df = load_features("train")
    cols = base_features(df.columns) + SEARCH_CONTEXT
    train, valid = df[df.day < VALID_DAY], df[df.day == VALID_DAY]

    models = [fit(train, cols, seed, 5000, valid) for seed in SEEDS]
    for seed, m in zip(SEEDS, models):
        print(f"seed {seed}: best iteration {m.best_iteration}")
    score = bagged(valid, models, cols)
    print(f"valid NDCG@10: {ndcg_at_k(valid.search_id, valid.item_id, valid.target, score):.4f}")
    save_predictions(valid, score, "lgb_valid")

    rounds = int(np.mean([m.best_iteration for m in models]) * FULL_DATA_SCALE)
    models = [fit(df, cols, seed, rounds) for seed in SEEDS]
    (ROOT / "models").mkdir(exist_ok=True)
    for seed, m in zip(SEEDS, models):
        m.save_model(str(ROOT / "models" / f"lgb_seed{seed}.txt"))

    test = load_features("test")
    save_predictions(test, bagged(test, models, cols), "lgb_test")
    print(f"test predictions saved, {rounds} rounds")


if __name__ == "__main__":
    main()
