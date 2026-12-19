import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from common import KEY, load_features, split_valid
from metrics import ndcg_at_k

a, b = sys.argv[1:3]
logs = Path(__file__).parent / "logs"
truth = load_features("train", KEY + ["target", "day"])
d = truth[truth.day == 4]
for name in (a, b):
    p = pd.read_parquet(logs / f"{name}.parquet").rename(columns={"score": name})
    d = d.merge(p, on=KEY)
    d[name] = d.groupby("search_id")[name].rank(pct=True)
tune, holdout = split_valid(d)


def score(part, w):
    return ndcg_at_k(part.search_id, part.item_id, part.target, w * part[a] + (1 - w) * part[b])


weights = np.linspace(0, 1, 11)
best = max(weights, key=lambda w: score(tune, w))
for w in weights:
    print(f"{w:.1f} tune {score(tune, w):.4f} holdout {score(holdout, w):.4f}")
print(f"weight chosen on tune {best:.1f}: holdout {score(holdout, best):.4f}, day4 {score(d, best):.4f}")
