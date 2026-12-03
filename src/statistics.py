"""Statistical utilities: stratified sampling, Wilson CIs, exact McNemar, Holm, bootstrap."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

ALPHA = 0.05


def rating_stratum(r) -> str:
    try:
        r = int(r)
    except (TypeError, ValueError):
        return "unknown"
    return {1: "1-2 stars", 2: "1-2 stars", 3: "3 stars", 4: "4-5 stars", 5: "4-5 stars"}.get(r, "unknown")


def stratified_sample(df: pd.DataFrame, per_app: int = 10, seed: int = 0,
                      strata_col: str = "star_rating") -> tuple[pd.DataFrame, dict]:
    """Per app: allocate `per_app` draws as evenly as possible across rating strata
    (1-2, 3, 4-5 stars), then fill any shortfall from the remaining pool. Seeded and reproducible.

    The resulting sample is deliberately balanced across strata, so its sentiment mix does NOT
    represent the natural distribution of the full dataset.
    """
    rng = np.random.default_rng(seed)
    picks, report = [], {"seed": seed, "per_app": per_app, "apps": {}}
    for app, g in df.groupby("product_id", sort=True):
        g = g.assign(_stratum=g[strata_col].map(rating_stratum))
        strata = sorted(g["_stratum"].unique())
        base, extra = divmod(per_app, len(strata))
        quota = {s: base + (1 if i < extra else 0) for i, s in enumerate(strata)}
        chosen = []
        for s in strata:
            pool = g[g["_stratum"] == s]
            k = min(quota[s], len(pool))
            if k:
                chosen.extend(pool.index[rng.choice(len(pool), size=k, replace=False)].tolist())
        short = per_app - len(chosen)
        if short > 0:
            rest = g.drop(index=chosen)
            k = min(short, len(rest))
            chosen.extend(rest.index[rng.choice(len(rest), size=k, replace=False)].tolist())
        sel = g.loc[chosen]
        picks.append(sel)
        report["apps"][app] = {"quota": quota, "selected_by_stratum": sel["_stratum"].value_counts().to_dict(),
                               "available_by_stratum": g["_stratum"].value_counts().to_dict(), "n": len(sel)}
    out = pd.concat(picks).drop(columns="_stratum")
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # shuffle display order
    return out, report


def wilson_ci(successes: int, n: int, alpha: float = ALPHA) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    lo, hi = proportion_confint(successes, n, alpha=alpha, method="wilson")
    return float(lo), float(hi)


def exact_mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact (binomial) McNemar test on paired correctness vectors."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int((a & ~b).sum())  # A right, B wrong
    n10 = int((~a & b).sum())  # A wrong, B right
    table = [[int((a & b).sum()), n01], [n10, int((~a & ~b).sum())]]
    if n01 + n10 == 0:
        p, stat = 1.0, 0.0
    else:
        res = mcnemar(table, exact=True)
        p, stat = float(res.pvalue), float(res.statistic)
    return {"n": int(len(a)), "a_only_correct": n01, "b_only_correct": n10, "discordant": n01 + n10,
            "statistic": stat, "p_value": p, "table": table}


def pairwise_mcnemar(correct: dict[str, np.ndarray], alpha: float = ALPHA) -> list[dict]:
    pairs = list(combinations(sorted(correct), 2))
    results = [{"pair": f"{x} vs {y}", "a": x, "b": y, **exact_mcnemar(correct[x], correct[y])} for x, y in pairs]
    if results:
        reject, p_adj, _, _ = multipletests([r["p_value"] for r in results], alpha=alpha, method="holm")
        for r, rej, pa in zip(results, reject, p_adj):
            r["p_holm"] = float(pa)
            r["significant_holm"] = bool(rej)
            r["alpha"] = alpha
    return results


def bootstrap_diff_ci(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 10000, seed: int = 0,
                      alpha: float = ALPHA) -> dict:
    """Paired percentile bootstrap CI for accuracy(A) - accuracy(B)."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    n = len(a)
    if n == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return {"diff": float(a.mean() - b.mean()), "lo": float(np.quantile(diffs, alpha / 2)),
            "hi": float(np.quantile(diffs, 1 - alpha / 2)), "n_boot": n_boot, "seed": seed}


def describe_timings(values: list[float]) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)), "mean": float(v.mean()), "min": float(v.min()),
            "max": float(v.max()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
