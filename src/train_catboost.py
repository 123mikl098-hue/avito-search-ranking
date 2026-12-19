import pandas as pd
from catboost import CatBoostRanker, Pool

from common import ROOT, VALID_DAY, base_features, has_action, load_features, save_predictions, split_valid
from item_history import ITEM_HISTORY, item_history
from metrics import ndcg_at_k
from text_match import TEXT_MATCH

CAT = ["category", "location_id"]
PARAMS = dict(
    loss_function="YetiRank",
    learning_rate=0.08,
    depth=6,
    l2_leaf_reg=3,
    eval_metric="NDCG:top=10;type=Base;denominator=LogPosition",
    metric_period=50,
    thread_count=4,
    random_seed=0,
    verbose=100,
)
ITERATIONS = 1200
FULL_DATA_SCALE = 1.15


def pool(df, cols, labeled=True):
    return Pool(df[cols], label=df["target"] if labeled else None,
                group_id=df["search_id"].to_numpy(), cat_features=CAT)


def train_frame(df):
    return df[has_action(df)].sort_values("search_id", kind="stable")


def main():
    df = load_features("train")
    df[CAT] = df[CAT].astype(str)
    cols = [c for c in base_features(df.columns) if c not in CAT] + TEXT_MATCH + ITEM_HISTORY + CAT

    early = df.join(item_history(df, list(range(VALID_DAY))))
    valid = early[early.day == VALID_DAY].sort_values("search_id", kind="stable")
    tune, _ = split_valid(valid)
    model = CatBoostRanker(iterations=ITERATIONS, use_best_model=True, **PARAMS)
    model.fit(pool(train_frame(early[early.day < VALID_DAY]), cols), eval_set=pool(train_frame(tune), cols))
    score = pd.Series(model.predict(pool(valid, cols, labeled=False)), index=valid.index)
    for part, d in zip(["tune", "holdout", "day 4"], [*split_valid(valid), valid]):
        print(f"{part}: {ndcg_at_k(d.search_id, d.item_id, d.target, score[d.index]):.4f}")
    save_predictions(valid, score, "catboost_valid")
    rounds = int((model.get_best_iteration() + 1) * FULL_DATA_SCALE)
    del early, valid, tune

    test = load_features("test")
    test[CAT] = test[CAT].astype(str)
    full = pd.concat([df, test], ignore_index=True)
    full = full.join(item_history(full, list(range(VALID_DAY + 1))))
    train, test = full[full.day <= VALID_DAY], full[full.day > VALID_DAY]
    model = CatBoostRanker(iterations=rounds, **PARAMS)
    model.fit(pool(train_frame(train), cols))
    (ROOT / "models").mkdir(exist_ok=True)
    model.save_model(str(ROOT / "models" / "catboost.cbm"))
    save_predictions(test, model.predict(pool(test, cols, labeled=False)), "catboost_test")
    print(f"test predictions saved, {rounds} rounds")


if __name__ == "__main__":
    main()
