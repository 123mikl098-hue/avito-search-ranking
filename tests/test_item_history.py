import numpy as np
import pandas as pd

import item_history as ih
from item_history import item_history


def frame():
    return pd.DataFrame({
        "search_id": ["s0", "s0", "s1", "s1", "s2", "s2"],
        "item_id": ["x", "y", "x", "y", "x", "y"],
        "day": [0, 0, 1, 1, 8, 8],
        "target": [3, 0, 1, 0, np.nan, np.nan],
    })


def test_own_day_target_does_not_leak(monkeypatch):
    monkeypatch.setattr(ih, "PRIOR", 0)
    df = frame()
    changed = df.copy()
    changed.loc[0, "target"] = 0
    before = item_history(df, [0, 1])
    after = item_history(changed, [0, 1])
    assert before.loc[0].equals(after.loc[0])
    assert not before.loc[2].equals(after.loc[2])


def test_counts_exclude_own_day():
    hist = item_history(frame(), [0, 1])
    assert hist["item_hist_shows"].tolist()[:4] == [1, 1, 1, 1]


def test_later_rows_see_all_source_days():
    hist = item_history(frame(), [0, 1])
    assert hist.loc[4, "item_hist_shows"] == 2
    assert hist.loc[4, "item_hist_action_rate"] > hist.loc[5, "item_hist_action_rate"]
