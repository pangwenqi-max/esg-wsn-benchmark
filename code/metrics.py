# -*- coding: utf-8 -*-
"""
Performance indicators and statistical validation, per manuscript Section 4.1.3.

  - Hypervolume (HV): nadir point of union of all non-dominated solutions,
    inflated 10% in every objective; same reference for every algorithm.
  - IGD: reference front = non-dominated set of union of all solutions from all
    algorithms and all seeds; mean Euclidean distance in normalised space.
  - Spread Delta: (sum|d_i-mean|) / (sum d_i + (N-1)*mean)
  - ESG feasibility rate: share of returned solutions that are feasible
  - Wilcoxon signed-rank + Holm correction
  - Friedman test + Nemenyi post-hoc
  - 95% CI of the mean (t interval)
  - matched-pairs rank-biserial correlation effect size
"""
import numpy as np
from scipy import stats


def _obj_array(sols):
    if not sols:
        return np.empty((0, 3))
    return np.array([[r["f1"], r["f2"], r["f3"]] for r in sols], float)


def hypervolume(sols, ref, ideal=None):
    """Monte-Carlo HV estimate for 3 minimised objectives, normalised to [0,1].

    The reference point must be WORSE than every objective value (componentwise
    larger for minimisation).  HV is the fraction of the box [ideal, ref]
    dominated by the returned set.

    IMPORTANT: ``ideal`` must be the GLOBAL ideal computed over all algorithms
    and all seeds.  Using each algorithm's own minimum would normalise every
    method into its own box and force every HV towards 1.0, making the
    indicator meaningless for cross-method comparison.
    """
    F = _obj_array(sols)
    if F.shape[0] == 0:
        return 0.0
    ref = np.asarray(ref, float)
    F = F[np.all(F <= ref + 1e-12, axis=1)]
    if F.shape[0] == 0:
        return 0.0
    # reduce to non-dominated points (vectorised)
    n = len(F)
    dom = np.zeros(n, dtype=bool)
    for j in range(n):
        if dom[j]:
            continue
        le = np.all(F <= F[j], axis=1)
        lt = np.any(F < F[j], axis=1)
        dom |= le & lt & (np.arange(n) != j)
    F = F[~dom]
    if ideal is None:
        ideal = F.min(axis=0)
    ideal = np.asarray(ideal, float)
    span = np.maximum(ref - ideal, 1e-12)
    rng = np.random.default_rng(12345)
    pts = ideal + rng.random((3000, 3)) * span
    cov = np.zeros(len(pts), dtype=bool)
    for p in F:
        cov |= np.all(pts >= p, axis=1)
    return float(cov.mean())


def compute_reference(all_run_solutions):
    """Nadir of union of all non-dominated solutions, inflated by 10% of range.

    For minimised objectives the reference must be componentwise LARGER than
    the worst (nadir) value: ref = nadir + 0.10*(nadir - ideal).
    """
    F = []
    for sols in all_run_solutions:
        if sols:
            F.append(_obj_array(sols))
    if not F:
        return np.ones(3)
    F = np.vstack(F)
    ideal = F.min(axis=0)
    nadir = F.max(axis=0)
    ref = nadir + 0.10 * np.maximum(nadir - ideal, 1e-6)
    return ref


def igd(sols, ref_front):
    """Mean Euclidean distance from reference points to nearest obtained point."""
    F = _obj_array(sols); R = _obj_array(ref_front)
    if F.shape[0] == 0 or R.shape[0] == 0:
        return np.inf
    # normalise both to [0,1] using reference front range
    lo = R.min(axis=0); hi = R.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    Fn = (F - lo) / span; Rn = (R - lo) / span
    d = np.linalg.norm(Rn[:, None, :] - Fn[None, :, :], axis=2)
    return float(d.min(axis=1).mean())


def spread(sols):
    """Delta spread metric (smaller = more uniform)."""
    F = _obj_array(sols)
    if F.shape[0] <= 2:
        return 0.0
    # use first objective ordering as in manuscript
    Fs = F[np.argsort(F[:, 0])]
    d = np.linalg.norm(np.diff(Fs, axis=0), axis=1)
    m = d.mean()
    denom = d.sum() + (len(d)) * m  # (N-1)*d_bar where N = len(d)+1
    return float(d.std() * len(d) / denom) if denom > 0 else 0.0


def feasibility_rate(sols):
    return float(np.mean([r["feasible"] for r in sols])) if sols else 0.0


def wilcoxon_holm(a, b, alpha=0.05):
    """Paired Wilcoxon signed-rank of a vs b across seeds, Holm-corrected."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    stat = float("nan")
    try:
        stat, p = stats.wilcoxon(a, b, alternative="two-sided")
    except ValueError:          # too few pairs, or every paired difference is zero
        p = 1.0
    # effect size: matched-pairs rank-biserial correlation
    diff = a - b
    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        r_rb = 0.0
    else:
        ranks = stats.rankdata(np.abs(nonzero))
        r_plus = ranks[nonzero > 0].sum()
        r_minus = ranks[nonzero < 0].sum()
        r_rb = (r_plus - r_minus) / (r_plus + r_minus) if (r_plus + r_minus) > 0 else 0.0
    return dict(statistic=float(stat), p_value=float(p), p_holm=None,
                effect_size=float(r_rb), alpha=alpha)


def holm_correction(pvals):
    """Holm step-down correction. pvals: dict name->p. Returns dict name->p_adj."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    for i, (k, p) in enumerate(items):
        out[k] = min(1.0, p * (m - i))
    # enforce monotonicity
    prev = 0.0
    for k, _ in items:
        out[k] = max(out[k], prev)
        prev = out[k]
    return out


def friedman_nemenyi(data, alpha=0.05):
    """Friedman test on algorithms x seeds matrix, Nemenyi post-hoc.

    data: dict algorithm -> list of per-seed metric values.
    """
    names = list(data.keys())
    arr = np.array([data[n] for n in names], float)  # (k, n_seeds)
    k, n = arr.shape
    try:
        stat, p = stats.friedmanchisquare(*[arr[i] for i in range(k)])
    except ValueError:
        stat, p = np.nan, 1.0
    # Rank the k algorithms WITHIN each seed (column); higher HV = rank 1.
    ranks = np.zeros_like(arr)
    for j in range(n):
        ranks[:, j] = stats.rankdata(-arr[:, j])
    mean_ranks = ranks.mean(axis=1)
    # Nemenyi critical difference
    q_alpha = 2.773  # studentized range q_{0.05, k=9, inf}; approximate
    cd = q_alpha * np.sqrt(k * (k + 1) / (6.0 * n))
    sig = {}
    for i in range(k):
        for j in range(i + 1, k):
            diff = abs(mean_ranks[i] - mean_ranks[j])
            sig[(names[i], names[j])] = bool(diff > cd)
    return dict(statistic=float(stat), p_value=float(p),
                mean_ranks=dict(zip(names, mean_ranks.tolist())),
                critical_difference=float(cd), significant=sig)


def mean_ci(values, confidence=0.95):
    x = np.asarray(values, float)
    if len(x) == 0:
        return 0.0, (0.0, 0.0)
    m = float(x.mean())
    se = float(stats.sem(x)) if len(x) > 1 else 0.0
    tcrit = float(stats.t.ppf(0.5 + confidence / 2.0, len(x) - 1)) if len(x) > 1 else 0.0
    return m, (m - tcrit * se, m + tcrit * se)


if __name__ == "__main__":
    a = np.random.default_rng(0).normal(0.86, 0.01, 30)
    b = np.random.default_rng(1).normal(0.79, 0.02, 30)
    print("wilcoxon", wilcoxon_holm(a, b))
    print("mean_ci", mean_ci(a))
    print("friedman", friedman_nemenyi({"A": a.tolist(), "B": b.tolist()})["p_value"])
