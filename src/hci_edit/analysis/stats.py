"""Paired statistics over items shared by two cells (same items in every arm/condition)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def paired_frame(df: pd.DataFrame, cells: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Wide frame: one row per item, one column per named cell (arm, condition); complete cases only.

    `df` holds a single (family, task, metric) slice of the long table."""
    cols = {}
    for name, (arm, cond) in cells.items():
        s = df[(df.arm == arm) & (df.condition == cond)].set_index("item_id")["value"]
        cols[name] = s[~s.index.duplicated()]
    wide = pd.DataFrame(cols)
    groups = df.drop_duplicates("item_id").set_index("item_id")["group_id"]
    wide["group_id"] = groups.reindex(wide.index)
    return wide.dropna()


def _group_means(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    _, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    return sums / counts


def contrast(wide: pd.DataFrame, weights: dict[str, float], n_boot: int = 2000, ci: float = 0.95,
             seed: int = 0, n_perm: int = 5000) -> dict[str, float]:
    """Linear contrast sum_c w_c * cell_c over items, e.g. {"edit": 1, "base": -1} or the 2x2 interaction.

    Cluster bootstrap over group_id (items that share a source question resample together) and a
    sign-flip permutation test on the group-level contrast for the p-value."""
    if wide.empty:
        return {"n_items": 0}
    d = sum(w * wide[c].to_numpy(dtype=float) for c, w in weights.items())
    g = _group_means(d, wide["group_id"].astype(str).to_numpy())
    rng = np.random.default_rng(seed)
    n = len(g)
    est = float(g.mean())
    boots = g[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    sd = float(g.std(ddof=1)) if n > 1 else float("nan")
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    perm = np.abs((signs * g).mean(axis=1))
    p = float((np.sum(perm >= abs(est) - 1e-12) + 1) / (n_perm + 1))
    return {
        "n_items": int(len(d)),
        "n_groups": int(n),
        "estimate": est,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "cohens_dz": est / sd if sd and sd > 0 else float("nan"),
        "p_perm": p,
    }


def bh_fdr(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted q-values (NaNs kept)."""
    mask = p.notna()
    ps = p[mask].to_numpy()
    if len(ps) == 0:
        return p
    order = np.argsort(ps)
    ranked = ps[order] * len(ps) / (np.arange(len(ps)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    res = p.copy()
    res[mask] = out
    return res
