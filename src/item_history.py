import numpy as np
import pandas as pd

PRIOR = 30
ITEM_HISTORY = ["item_hist_shows", "item_hist_action_rate", "item_hist_contact_rate", "item_hist_gain",
                "item_hist_action_rate_rank", "item_hist_gain_rank"]


def item_history(df, source_days):
    rows = df[df["day"].isin(source_days)]
    per_day = rows.groupby(["item_id", "day"]).agg(
        shows=("target", "size"),
        actions=("target", lambda t: (t > 0).sum()),
        contacts=("target", lambda t: (t == 3).sum()),
        gain=("target", "sum"),
    )
    total = per_day.groupby("item_id").sum()

    key = pd.MultiIndex.from_arrays([df["item_id"], df["day"]])
    own = per_day.reindex(key).fillna(0).to_numpy()
    stats = total.reindex(df["item_id"]).fillna(0).to_numpy() - own
    shows, actions, contacts, gain = stats.T

    base_action = (rows["target"] > 0).mean()
    base_contact = (rows["target"] == 3).mean()
    base_gain = rows["target"].mean()
    out = pd.DataFrame(index=df.index)
    out["item_hist_shows"] = shows
    out["item_hist_action_rate"] = (actions + PRIOR * base_action) / (shows + PRIOR)
    out["item_hist_contact_rate"] = (contacts + PRIOR * base_contact) / (shows + PRIOR)
    out["item_hist_gain"] = (gain + PRIOR * base_gain) / (shows + PRIOR)
    g = out.groupby(df["search_id"])
    out["item_hist_action_rate_rank"] = g["item_hist_action_rate"].rank(pct=True)
    out["item_hist_gain_rank"] = g["item_hist_gain"].rank(pct=True)
    return out.astype(np.float32)
