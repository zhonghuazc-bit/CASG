"""评估指标：分布特性（P/D/sigma）与一致性（r/spearman/QWK/MAE/RMSE）。

与论文 4.3 节定义一致：难度 ``P = 1 - mean/100``，区分度 ``D`` 取前后 27% 均值差，
QWK 采用 10 箱（``1..10`` 亦可）。全部指标可离线计算，不依赖 LLM。
"""

from __future__ import annotations

from typing import Dict, Mapping

import numpy as np
from scipy.stats import pearsonr, spearmanr


def quadratic_weighted_kappa(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    bins: int = 10,
    lo: float = 0.0,
    hi: float = 100.0,
) -> float:
    """二次加权 Kappa（把连续分数离散到 ``bins`` 个等宽箱后计算）。"""
    yt = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    if yt.size == 0:
        return 0.0
    edges = np.linspace(lo, hi, bins + 1)
    a = np.clip(np.digitize(yt, edges) - 1, 0, bins - 1)
    b = np.clip(np.digitize(yp, edges) - 1, 0, bins - 1)

    w = np.zeros((bins, bins))
    for i in range(bins):
        for j in range(bins):
            w[i, j] = ((i - j) ** 2) / ((bins - 1) ** 2)

    obs = np.zeros((bins, bins))
    for x, y in zip(a, b):
        obs[x, y] += 1
    if obs.sum() == 0:
        return 0.0
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    num = (w * obs).sum()
    den = (w * exp).sum()
    return float(1 - num / den) if den > 0 else 1.0


def compute_metrics(
    scores: Mapping[str, float],
    human: Mapping[str, float],
    max_score: float = 100.0,
    top_ratio: float = 0.27,
    bins: int = 10,
) -> Dict[str, float]:
    """计算分布指标与一致性指标。

    只对同时出现在 ``scores`` 与 ``human`` 中的学生计算；返回空字典表示无可比样本。
    """
    sids = [s for s in scores if s in human and scores[s] is not None]
    if not sids:
        return {}
    arr = np.array([scores[s] for s in sids], float)
    harr = np.array([human[s] for s in sids], float)
    n = arr.size

    mean = float(arr.mean())
    sigma = float(arr.std())
    P = 1 - mean / max_score

    ordered = np.sort(arr)
    k = max(1, int(n * top_ratio))
    D = (ordered[-k:].mean() - ordered[:k].mean()) / max_score

    if n >= 2 and arr.std() > 0 and harr.std() > 0:
        r = float(pearsonr(arr, harr)[0])
        rho = float(spearmanr(arr, harr)[0])
    else:
        r = float("nan")
        rho = float("nan")

    mae = float(np.abs(arr - harr).mean())
    rmse = float(np.sqrt(((arr - harr) ** 2).mean()))

    return {
        "n": int(n),
        "mean": mean,
        "P": float(P),
        "D": float(D),
        "sigma": sigma,
        "pearson_r": r,
        "spearman_rho": rho,
        "qwk_10": quadratic_weighted_kappa(harr, arr, bins=10, hi=max_score),
        "qwk_5": quadratic_weighted_kappa(harr, arr, bins=5, hi=max_score),
        "mae": mae,
        "rmse": rmse,
    }
