import pandas as pd
from catboost import CatBoostRanker, Pool

from common import VALID_DAY, ROOT, base_features, has_action, load_features, save_predictions
from metrics import ndcg_at_k
from text_match import TEXT_MATCH

CAT = ["category", "location_id"]
PARAMS = dict(
    loss_function="YetiRank",
    learning_rate=0.15,
    depth=6,
    l2_leaf_reg=3,
    eval_metric="NDCG:top=10;type=Base;denominator=LogPosition",
    metric_period=50,
    thread_count=4,
    random_seed=0,
    verbose=100,
)
ITERATIONS = 400
SEARCH_FRACTION = 0.7
FULL_DATA_SCALE = 1.15


def load(name):
    df = load_features(name)
    df[CAT] = df[CAT].astype(str)
    return df


def pool(df, cols, labeled=True):
    return Pool(df[cols], label=df["target"] if labeled else None,
                group_id=df["search_id"].to_numpy(), cat_features=CAT)


def train_frame(df):
    df = df[has_action(df)]
    ids = df["search_id"].drop_duplicates().sample(frac=SEARCH_FRACTION, random_state=0)
    return df[df["search_id"].isin(ids)].sort_values("search_id", kind="stable")


def main():
    df = load("train")
    cols = [c for c in base_features(df.columns) if c not in CAT] + TEXT_MATCH + CAT
    valid = df[df.day == VALID_DAY].sort_values("search_id", kind="stable")

    model = CatBoostRanker(iterations=ITERATIONS, use_best_model=True, **PARAMS)
    model.fit(pool(train_frame(df[df.day < VALID_DAY]), cols), eval_set=pool(valid[has_action(valid)], cols))
    score = model.predict(pool(valid, cols, labeled=False))
    print(f"valid NDCG@10: {ndcg_at_k(valid.search_id, valid.item_id, valid.target, score):.4f}")
    save_predictions(valid, score, "catboost_valid")

    rounds = int((model.get_best_iteration() + 1) * FULL_DATA_SCALE)
    model = CatBoostRanker(iterations=rounds, **PARAMS)
    model.fit(pool(train_frame(df), cols))
    (ROOT / "models").mkdir(exist_ok=True)
    model.save_model(str(ROOT / "models" / "catboost.cbm"))

    test = load("test")
    save_predictions(test, model.predict(pool(test, cols, labeled=False)), "catboost_test")
    print(f"test predictions saved, {rounds} rounds")


if __name__ == "__main__":
    main()
