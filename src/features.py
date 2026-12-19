import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

TOKEN_RE = re.compile(r"\w+")
NUM_RE = re.compile(r"\d+")
STEM_LEN = 5

USER_COLS = [
    "user_known", "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def clean(text):
    return text.lower().replace("ё", "е")


def tokens(text):
    return TOKEN_RE.findall(clean(text))


def stem(tok):
    return tok[:STEM_LEN]


def pair_features(query, title):
    q = tokens(query)
    t = tokens(title)
    q_set, t_set = set(q), set(t)
    qs, ts = {stem(x) for x in q}, {stem(x) for x in t}
    q_num = set(NUM_RE.findall(query))
    t_num = set(NUM_RE.findall(title))
    n_q = len(q_set)
    return (
        len(q),
        len(t),
        len(q_set & t_set) / n_q if n_q else np.nan,
        len(qs & ts) / len(qs) if qs else np.nan,
        len(qs & ts) / len(qs | ts) if qs or ts else np.nan,
        len(q_num & t_num) / len(q_num) if q_num else np.nan,
        float(clean(query) in clean(title)) if query else np.nan,
        float(bool(t) and bool(q) and stem(t[0]) in qs),
        float("[скрыто]" in title),
    )


PAIR_COLS = [
    "q_len", "t_len", "q_tok_share", "q_stem_share", "stem_jaccard",
    "num_match", "query_in_title", "title_first_in_query", "title_hidden",
]


def char_cosine(queries, titles):
    vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 3), n_features=2**20,
                            alternate_sign=False, norm=None)
    q = normalize(vec.transform([clean(x) for x in queries]))
    t = normalize(vec.transform([clean(x) for x in titles]))
    return np.asarray(q.multiply(t).sum(axis=1)).ravel()


def text_features(df):
    pairs = df[["query", "title"]].drop_duplicates().reset_index(drop=True)
    feats = pd.DataFrame(
        [pair_features(q, t) for q, t in zip(pairs["query"], pairs["title"])],
        columns=PAIR_COLS,
    )
    feats["char_cos"] = char_cosine(pairs["query"], pairs["title"])
    feats = pd.concat([pairs, feats], axis=1)
    return df[["query", "title"]].merge(feats, on=["query", "title"], how="left")[
        PAIR_COLS + ["char_cos"]
    ].to_numpy()


def add_group_stats(df, cols, key="search_id"):
    g = df.groupby(key)
    for c in cols:
        x = df[c]
        df[f"{c}_rank"] = g[c].rank(pct=True, method="average")
        df[f"{c}_dmean"] = x - g[c].transform("mean")
        df[f"{c}_dmax"] = x - g[c].transform("max")
    return df


def build(df):
    df = df.copy()
    df["log_price"] = np.log1p(df["price"].clip(lower=0))
    df["log_age"] = np.log1p(df["item_age_days"].clip(lower=0))
    df["price_zero"] = (df["price"] <= 0).astype(np.int8)
    df["item_reviewed"] = (df["user_item_views_7d"] > 0).astype(np.int8)
    df["logcat_views_per_total"] = df["user_logcat_views_7d"] / df["user_views_7d"].replace(0, np.nan)

    text_cols = PAIR_COLS + ["char_cos"]
    df[text_cols] = text_features(df)

    g = df.groupby("search_id")
    df["group_size"] = g["item_id"].transform("size")
    df["loc_share"] = df.groupby(["search_id", "location_id"])["item_id"].transform("size") / df["group_size"]
    df["log_price_dmed"] = df["log_price"] - g["log_price"].transform("median")

    day_size = df.groupby("day")["item_id"].transform("size")
    df["item_day_freq"] = df.groupby(["day", "item_id"])["item_id"].transform("size") / day_size * 1e5
    df["item_freq"] = df.groupby("item_id")["item_id"].transform("size") / len(df) * 1e5
    q = df.drop_duplicates("search_id")
    q_cnt = q.groupby(["day", "query"]).size().rename("query_day_freq").reset_index()
    df = df.merge(q_cnt, on=["day", "query"], how="left")
    df["query_day_freq"] = df["query_day_freq"] / df["day"].map(q.groupby("day").size()) * 1e4

    df = add_group_stats(df, [
        "pctr", "log_price", "log_age", "char_cos", "q_stem_share", "stem_jaccard",
        "user_logcat_views_7d", "user_logcat_view_share_7d", "user_logcat_hours_since_view",
        "price_vs_user_logcat_median_7d", "item_day_freq", "loc_share", "t_len",
    ])
    df["pctr_ratio_max"] = df["pctr"] / g["pctr"].transform("max").replace(0, np.nan)
    df["pctr_order"] = g["pctr"].rank(ascending=False, method="first")
    return df


def add_search_context(df):
    g = df.groupby("search_id")
    by_cat = df.groupby(["search_id", "category"])
    df["cat_share"] = by_cat["item_id"].transform("size") / df["group_size"]
    df["n_cats"] = g["category"].transform("nunique")
    df["cat_major"] = (df["cat_share"] == g["cat_share"].transform("max")).astype(np.int8)
    df["pctr_rank_cat"] = by_cat["pctr"].rank(pct=True)
    df["price_rank_cat"] = by_cat["log_price"].rank(pct=True)
    df["age_rank_cat"] = by_cat["log_age"].rank(pct=True)
    df["price_z"] = (df["log_price"] - g["log_price"].transform("mean")) / (g["log_price"].transform("std") + 1e-3)
    df["pctr_z"] = (df["pctr"] - g["pctr"].transform("mean")) / (g["pctr"].transform("std") + 1e-4)
    df["pctr_std"] = g["pctr"].transform("std")
    df["pctr_x_cos"] = df["pctr_rank"] * df["char_cos_rank"]
    df["item_seen_rank"] = df["user_item_hours_since_view"].fillna(1e6).groupby(df["search_id"]).rank(pct=True)
    df["logcat_seen_any"] = (df["user_logcat_views_7d"] > 0).astype(np.int8)
    df["loc_major"] = (df["loc_share"] == g["loc_share"].transform("max")).astype(np.int8)
    return df


SEARCH_CONTEXT = [
    "cat_share", "n_cats", "cat_major", "pctr_rank_cat", "price_rank_cat", "age_rank_cat",
    "price_z", "pctr_z", "pctr_std", "pctr_x_cos", "item_seen_rank", "logcat_seen_any", "loc_major",
]
