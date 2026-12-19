import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

TOKEN_RE = re.compile(r"\w+")
ENDINGS = sorted(
    "а я о е ы и у ю ь й ой ей ый ий ая яя ое ее ые ие ом ем ам ям ах ях ов ев ую юю ого его ому ему ыми ими ами ями".split(),
    key=len, reverse=True,
)
REL_COLS = ["bm25", "idf_cover", "tfidf_cos", "char4_cos", "pctr_x_cover"]
TEXT_MATCH = [
    "idf_cover", "max_missed_idf", "n_missed", "bm25", "tfidf_cos", "char4_cos", "first_tok_in_q",
    "title_dup", "log_price_query_dmed", "pctr_x_cover", "seen_item_rank", "n_seen_in_search",
] + [f"{c}_{s}" for c in REL_COLS for s in ("rank", "dmax")]


def norm_token(tok):
    if tok.isdigit() or len(tok) <= 3:
        return tok
    for end in ENDINGS:
        if tok.endswith(end) and len(tok) - len(end) >= 3:
            return tok[: len(tok) - len(end)]
    return tok


def analyzer(text):
    text = text.lower().replace("ё", "е").replace("[скрыто]", " ")
    return [norm_token(t) for t in TOKEN_RE.findall(text)]


def clean(s):
    return s.str.lower().str.replace("ё", "е").str.replace("[скрыто]", " ", regex=False)


def rowwise_dot(a, b):
    return np.asarray(a.multiply(b).sum(axis=1)).ravel()


class Vocabulary:
    def __init__(self, titles, queries):
        titles, queries = pd.unique(titles), pd.unique(queries)
        self.cv = CountVectorizer(analyzer=analyzer, dtype=np.float32)
        self.cv.fit(np.concatenate([titles, queries]))
        doc_freq = np.asarray((self.cv.transform(titles) > 0).sum(axis=0)).ravel()
        self.idf = np.log1p((len(titles) - doc_freq + 0.5) / (doc_freq + 0.5)).astype(np.float32)


def text_scores(pairs, vocab):
    cv, idf = vocab.cv, vocab.idf

    q = cv.transform(pairs["query"])
    t = cv.transform(pairs["title"])
    q_bin = (q > 0).astype(np.float32)
    matched = q_bin.multiply(t > 0).tocsr()

    out = pd.DataFrame(index=pairs.index)
    q_idf = q_bin @ idf
    out["idf_cover"] = np.where(q_idf > 0, (matched @ idf) / np.maximum(q_idf, 1e-6), np.nan)
    missed = (q_bin - matched).tocsr()
    missed.data *= idf[missed.indices]
    out["max_missed_idf"] = np.asarray(missed.max(axis=1).todense()).ravel()
    out["n_missed"] = np.asarray(missed.astype(bool).sum(axis=1)).ravel()

    t_len = np.asarray(t.sum(axis=1)).ravel()
    k1, b = 1.2, 0.75
    tq = t.multiply(q_bin).tocsr()
    rows = np.repeat(np.arange(tq.shape[0]), np.diff(tq.indptr))
    tf = tq.data
    tq.data = idf[tq.indices] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * t_len[rows] / t_len.mean()))
    out["bm25"] = np.asarray(tq.sum(axis=1)).ravel()

    tfidf = TfidfTransformer(sublinear_tf=True)
    tfidf.idf_ = idf + 1
    out["tfidf_cos"] = rowwise_dot(normalize(tfidf.transform(q)), normalize(tfidf.transform(t)))

    hv = HashingVectorizer(analyzer="char_wb", ngram_range=(4, 4), n_features=2**20, alternate_sign=False)
    out["char4_cos"] = rowwise_dot(hv.transform(clean(pairs["query"])), hv.transform(clean(pairs["title"])))

    first = clean(pairs["title"]).str.extract(r"(\w+)")[0].fillna("").map(norm_token)
    q_tokens = pairs["query"].map(lambda s: set(analyzer(s)))
    out["first_tok_in_q"] = [float(f in qs) for f, qs in zip(first, q_tokens)]
    return out


def build_text_match(raw, vocab, query_price):
    pairs = raw[["query", "title"]].drop_duplicates().reset_index(drop=True)
    scores = pd.concat([pairs, text_scores(pairs, vocab)], axis=1)
    cols = ["search_id", "query", "title", "price", "pctr", "user_item_views_7d", "user_item_hours_since_view"]
    df = raw[cols].merge(scores, on=["query", "title"], how="left")

    g = df.groupby("search_id")
    log_price = np.log1p(df["price"].clip(lower=0))
    df["title_dup"] = df.groupby(["search_id", "title"])["search_id"].transform("size")
    df["log_price_query_dmed"] = log_price - df["query"].map(query_price)
    df["pctr_x_cover"] = df["pctr"] * df["idf_cover"].fillna(0)
    df["seen_item_rank"] = g["user_item_hours_since_view"].rank(pct=True, ascending=False)
    df["n_seen_in_search"] = (df["user_item_views_7d"] > 0).groupby(df["search_id"]).transform("sum")
    for c in REL_COLS:
        df[f"{c}_rank"] = g[c].rank(pct=True)
        df[f"{c}_dmax"] = df[c] - g[c].transform("max")
    return df[TEXT_MATCH].astype(np.float32).set_index(raw.index)
