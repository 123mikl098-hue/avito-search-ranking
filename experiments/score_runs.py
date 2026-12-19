import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd

from common import KEY, load_features, split_valid
from metrics import ndcg_at_k

truth = load_features("train", KEY + ["target", "day"])
valid = truth[truth.day == 4]
tune, holdout = split_valid(valid)
for name in sys.argv[1:]:
    pred = pd.read_parquet(Path(__file__).parent / "logs" / f"{name}.parquet")
    row = [name]
    for part in (tune, holdout, valid):
        d = part.merge(pred, on=KEY)
        row.append(f"{ndcg_at_k(d.search_id, d.item_id, d.target, d.score):.4f}")
    print(" ".join(row))
