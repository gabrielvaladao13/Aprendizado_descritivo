"""Frequent-pattern + exceptional-model mining over run-clusters.

A *transaction* is one run (match_id, poss_row, agent_slot). An *item* is a
discrete characterization label, encoded as the string "label_name=label_value".
All functions are pure: they take frames/arrays and return frames. The notebook
joins data and calls these; the module never reads files except the explicit
characterization loader (`load_entity_labels`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ITEM_SEP = "="

# Run identity used to join cluster rows to characterization labels. We join on
# player identity (NOT agent_slot): agent_slot ordering differs between the latent
# store and the characterization pipeline, but player_id/(entity_id) and
# (match_id, sequence_id) are stable across both. poss_row is unusable as a key
# because characterization uses its own 0-based global poss_row indexing.
DEFAULT_JOIN_KEYS = ("match_id", "sequence_id", "player_id")


def _coerce_key(s: pd.Series) -> pd.Series:
    """Normalize a join-key column to a clean string so int/float/str variants of
    the same value join (e.g. 37 / 37.0 / '37' -> '37'). sequence_id is already str."""
    if pd.api.types.is_float_dtype(s):
        return s.astype("Int64").astype(str)
    if pd.api.types.is_integer_dtype(s):
        return s.astype("int64").astype(str)
    return s.astype(str)


def build_run_transactions(
    keys: pd.DataFrame,
    entity_labels: pd.DataFrame,
    *,
    label_prefix: str = "label_",
    extra_item_cols: tuple[str, ...] = (),
    join_keys: tuple[str, ...] = DEFAULT_JOIN_KEYS,
    cluster_col: str = "cluster_id",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (onehot_bool_df, cluster_labels). One row per key row, same order.

    Items are every ``label_prefix``* column in entity_labels plus any
    ``extra_item_cols``, encoded as "<col>=<value>". Missing joins yield all-False
    rows (caller logs join coverage). Join keys are string-normalized on both sides.
    """
    item_cols = [c for c in entity_labels.columns if c.startswith(label_prefix)]
    item_cols += [c for c in extra_item_cols if c in entity_labels.columns]
    if not item_cols:
        raise ValueError("no item columns found (check label_prefix / extra_item_cols)")

    k = list(join_keys)
    left = keys.copy()
    right = entity_labels[k + item_cols].copy()
    for col in k:
        left[col] = _coerce_key(left[col])
        right[col] = _coerce_key(right[col])
    merged = left.merge(right, on=k, how="left", validate="m:1")
    frames = []
    for col in item_cols:
        s = merged[col]
        dummies = pd.get_dummies(s.astype("string"), prefix=col, prefix_sep=ITEM_SEP)
        frames.append(dummies)
    onehot = pd.concat(frames, axis=1).fillna(False).astype(bool)
    onehot.index = range(len(onehot))
    labels = merged[cluster_col].to_numpy()
    return onehot, labels


def mine_frequent_itemsets(
    onehot: pd.DataFrame,
    labels: np.ndarray,
    *,
    min_support: float = 0.10,
    max_len: int = 3,
    min_cluster_size: int = 200,
) -> pd.DataFrame:
    """Per-cluster FP-Growth. Returns long df: cluster_id, itemset (frozenset),
    support (within cluster), length, n_runs (cluster size)."""
    from mlxtend.frequent_patterns import fpgrowth

    rows = []
    for cid in sorted(set(int(c) for c in labels)):
        mask = labels == cid
        n = int(mask.sum())
        if n < min_cluster_size:
            continue
        sub = onehot.loc[mask].reset_index(drop=True)
        # drop all-False columns to keep fpgrowth fast
        sub = sub.loc[:, sub.any(axis=0)]
        if sub.shape[1] == 0:
            continue
        fi = fpgrowth(sub, min_support=min_support, max_len=max_len, use_colnames=True)
        for _, r in fi.iterrows():
            iset = frozenset(r["itemsets"])
            rows.append({"cluster_id": cid, "itemset": iset, "support": float(r["support"]),
                         "length": len(iset), "n_runs": n})
    cols = ["cluster_id", "itemset", "support", "length", "n_runs"]
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        # keep numeric dtypes so downstream nlargest/sort work on empty results
        df = df.astype({"cluster_id": "int64", "support": "float64",
                        "length": "int64", "n_runs": "int64"})
    return df


def _itemset_mask(onehot: pd.DataFrame, itemset) -> np.ndarray:
    cols = [c for c in itemset if c in onehot.columns]
    if not cols:
        return np.zeros(len(onehot), dtype=bool)
    return onehot[cols].all(axis=1).to_numpy()


def emm_contrast(
    itemsets: pd.DataFrame,
    onehot: pd.DataFrame,
    labels: np.ndarray,
    *,
    lift_eps: float = 1e-9,
) -> pd.DataFrame:
    """For each (cluster_id, itemset) row, contrast in-cluster vs rest:
    support_in_cluster, support_in_rest, lift, wracc."""
    N = len(labels)
    rows = []
    for _, r in itemsets.iterrows():
        cid = int(r["cluster_id"])
        iset = r["itemset"]
        present = _itemset_mask(onehot, iset)
        in_c = labels == cid
        n_c = int(in_c.sum())
        n_rest = N - n_c
        s_c = float(present[in_c].mean()) if n_c else 0.0
        s_rest = float(present[~in_c].mean()) if n_rest else 0.0
        s_global = float(present.mean()) if N else 0.0
        lift = s_c / (s_rest + lift_eps)
        wracc = (n_c / N) * (s_c - s_global) if N else 0.0
        rows.append({"cluster_id": cid, "itemset": iset, "length": len(iset),
                     "support_in_cluster": s_c, "support_in_rest": s_rest,
                     "lift": lift, "wracc": wracc})
    out = pd.DataFrame(rows, columns=["cluster_id", "itemset", "length",
                                      "support_in_cluster", "support_in_rest", "lift", "wracc"])
    return out.sort_values(["cluster_id", "lift"], ascending=[True, False]).reset_index(drop=True)


def emm_model(
    numeric: pd.DataFrame,
    labels: np.ndarray,
    *,
    pairs: list[tuple[str, str]],
    min_cluster_size: int = 200,
) -> pd.DataFrame:
    """Correlation-model EMM. For each cluster and each (a,b) pair, |r_cluster - r_pop|."""
    rows = []
    for a, b in pairs:
        if a not in numeric.columns or b not in numeric.columns:
            continue
        va, vb = numeric[a].to_numpy(float), numeric[b].to_numpy(float)
        ok_pop = np.isfinite(va) & np.isfinite(vb)
        r_pop = float(np.corrcoef(va[ok_pop], vb[ok_pop])[0, 1]) if ok_pop.sum() > 2 else np.nan
        for cid in sorted(set(int(c) for c in labels)):
            m = (labels == cid) & ok_pop
            if int(m.sum()) < min_cluster_size:
                continue
            r_c = float(np.corrcoef(va[m], vb[m])[0, 1]) if m.sum() > 2 else np.nan
            rows.append({"cluster_id": cid, "feature_a": a, "feature_b": b,
                         "r_cluster": r_c, "r_pop": r_pop,
                         "abs_delta": abs(r_c - r_pop) if np.isfinite(r_c) and np.isfinite(r_pop) else np.nan})
    out = pd.DataFrame(rows, columns=["cluster_id", "feature_a", "feature_b", "r_cluster", "r_pop", "abs_delta"])
    return out.sort_values(["cluster_id", "abs_delta"], ascending=[True, False]).reset_index(drop=True)


def _fmt_itemset(iset) -> str:
    return " & ".join(sorted(iset))


def pattern_stability(
    itemsets_a: pd.DataFrame,
    itemsets_b: pd.DataFrame,
    *,
    top_k: int = 15,
    rank_col: str = "lift",
    min_support_col: str | None = "support_in_cluster",
    min_support: float = 0.05,
) -> pd.DataFrame:
    """Jaccard overlap of the top-k *distinctive* itemsets per cluster across two
    seasons. Rank by ``rank_col`` (default ``lift`` — the EMM-contrast table), not
    raw support: near-universal boolean items have ~0.95 support in every cluster
    and every season, so ranking by support gives a trivially perfect Jaccard.
    ``min_support_col``/``min_support`` guard against huge-lift, near-zero-mass
    bundles. Pass ``rank_col='support', min_support_col=None`` for the FPM table."""
    def _top(df, cid):
        sub = df[df["cluster_id"] == cid].copy()
        if sub.empty:
            return set()
        if min_support_col and min_support_col in sub.columns:
            sub = sub[pd.to_numeric(sub[min_support_col], errors="coerce") >= min_support]
        if sub.empty:
            return set()
        sub[rank_col] = pd.to_numeric(sub[rank_col], errors="coerce")
        return set(sub.nlargest(top_k, rank_col)["itemset"])
    cids = sorted(set(itemsets_a["cluster_id"]).union(itemsets_b["cluster_id"]))
    rows = []
    for cid in cids:
        sa, sb = _top(itemsets_a, cid), _top(itemsets_b, cid)
        union = sa | sb
        jac = len(sa & sb) / len(union) if union else np.nan
        rows.append({"cluster_id": int(cid), "n_a": len(sa), "n_b": len(sb), "jaccard_topk": jac})
    return pd.DataFrame(rows, columns=["cluster_id", "n_a", "n_b", "jaccard_topk"])


def render_cluster_cards(
    frequent: pd.DataFrame,
    contrast: pd.DataFrame,
    model_emm: pd.DataFrame | None = None,
    *,
    top_n: int = 5,
) -> str:
    lines = []
    for cid in sorted(set(frequent["cluster_id"]).union(contrast["cluster_id"])):
        lines.append("=" * 70)
        n = int(frequent[frequent.cluster_id == cid]["n_runs"].max()) if (frequent.cluster_id == cid).any() else 0
        lines.append(f"cluster {cid}  (n_runs={n})")
        lines.append("-- frequent bundles (FPM) --")
        for _, r in frequent[frequent.cluster_id == cid].nlargest(top_n, "support").iterrows():
            lines.append(f"   sup={r['support']:.2f}  {_fmt_itemset(r['itemset'])}")
        lines.append("-- exceptional bundles (EMM lift) --")
        for _, r in contrast[contrast.cluster_id == cid].nlargest(top_n, "lift").iterrows():
            lines.append(f"   lift={r['lift']:.1f}  sup_c={r['support_in_cluster']:.2f}  {_fmt_itemset(r['itemset'])}")
        if model_emm is not None and (model_emm.cluster_id == cid).any():
            lines.append("-- exceptional correlations (EMM model) --")
            for _, r in model_emm[model_emm.cluster_id == cid].nlargest(top_n, "abs_delta").iterrows():
                lines.append(f"   d|r|={r['abs_delta']:.2f}  {r['feature_a']}~{r['feature_b']}  (r_c={r['r_cluster']:.2f} r_pop={r['r_pop']:.2f})")
        lines.append("")
    return "\n".join(lines)


def load_entity_labels(
    char_root,
    match_ids,
    *,
    label_prefix: str = "label_",
    extra_cols: tuple[str, ...] = (),
    join_keys: tuple[str, ...] = DEFAULT_JOIN_KEYS,
) -> pd.DataFrame:
    """Load + concat entity_labels.parquet for the given match_ids. Keeps only
    player entities, renames entity_id -> player_id, and returns join keys +
    label_prefix* columns + any extra_cols (e.g. numeric features for model-EMM).
    One row per (match_id, sequence_id, player_id). Skips missing matches silently."""
    from pathlib import Path
    char_root = Path(char_root)
    frames = []
    for mid in sorted(set(int(m) for m in match_ids)):
        p = char_root / f"match_id={mid}" / "entity_labels.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        if "entity_type" in df.columns:
            df = df[df["entity_type"] == "player"].copy()
        if "entity_id" in df.columns and "player_id" not in df.columns:
            df = df.rename(columns={"entity_id": "player_id"})
        keep = [c for c in df.columns
                if c in join_keys or c.startswith(label_prefix) or c in extra_cols]
        frames.append(df[keep])
    if not frames:
        return pd.DataFrame(columns=list(join_keys))
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=list(join_keys), keep="first").reset_index(drop=True)
    return out
