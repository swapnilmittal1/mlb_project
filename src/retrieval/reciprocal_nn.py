from __future__ import annotations

import pandas as pd


def apply_reciprocal_filter(
    forward_hits: pd.DataFrame,
    reverse_hits: pd.DataFrame,
    forward_query_col: str = "query_id",
    forward_target_col: str = "target_id",
    reverse_query_col: str = "query_id",
    reverse_target_col: str = "target_id",
) -> pd.DataFrame:
    reverse_pairs = reverse_hits.rename(
        columns={
            reverse_query_col: forward_target_col,
            reverse_target_col: forward_query_col,
        }
    )[[forward_query_col, forward_target_col]]

    reciprocal = forward_hits.merge(
        reverse_pairs.assign(is_reciprocal=True),
        on=[forward_query_col, forward_target_col],
        how="left",
    )
    reciprocal["is_reciprocal"] = reciprocal["is_reciprocal"].fillna(False)
    return reciprocal
