"""
指标与拟合工具：
  - 80-20 律
  - 幂律尾部斜率（log-log 直方图线性回归）
  - talent-of-best 统计
"""
from __future__ import annotations
import numpy as np


def pareto_share(capitals: np.ndarray, top_frac: float = 0.20) -> float:
    """前 top_frac 的人口持有的资本占比。"""
    sorted_c = np.sort(capitals)[::-1]
    k = max(1, int(len(sorted_c) * top_frac))
    return float(sorted_c[:k].sum() / sorted_c.sum())


def power_law_slope(capitals: np.ndarray, x_min: float = None,
                    n_bins: int = 30) -> tuple[float, float]:
    """对资本分布的 log-log 直方图尾部做线性拟合，返回 (slope, x_min_used)。

    论文 Fig.3 / Fig.7 是对幂律 *尾部* 做拟合，因此默认 x_min 取较高分位数（90%）。
    若手动指定 x_min，则使用指定值。
    """
    c = capitals[capitals > 0]
    if len(c) < 10:
        return float('nan'), x_min if x_min is not None else float('nan')
    if x_min is None:
        # 取 ≥ 初值 C(0)=10 的尾部，并保证至少有 90 分位数那么高
        x_min = max(10.0, float(np.quantile(c, 0.90)))
    c = c[c >= x_min]
    if len(c) < 10:
        return float('nan'), x_min

    log_min = np.log10(c.min())
    log_max = np.log10(c.max())
    edges = np.logspace(log_min, log_max, n_bins + 1)
    counts, edges = np.histogram(c, bins=edges)
    centers = np.sqrt(edges[:-1] * edges[1:])
    widths = edges[1:] - edges[:-1]
    pdf = counts / (counts.sum() * widths)
    mask = (counts > 0)
    if mask.sum() < 4:
        return float('nan'), x_min

    log_x = np.log10(centers[mask])
    log_y = np.log10(pdf[mask])
    slope, _ = np.polyfit(log_x, log_y, 1)
    return float(slope), x_min


def hill_estimator(capitals: np.ndarray, x_min: float = None) -> dict:
    """Hill MLE for power-law tail exponent.

    Returns dict with alpha (PDF exponent), pdf_slope (= -alpha) and
    ccdf_slope (= -(alpha-1)). 论文报告的是 CCDF 斜率（约 -1.33 / -1.27）。
    """
    c = capitals[capitals > 0]
    if x_min is None:
        # 自适应：取 ≥ 4× 初值的样本作为尾部，这样对应论文 Fig.3/Fig.7 的拟合范围
        x_min = max(40.0, float(np.quantile(c, 0.95)))
    c = c[c >= x_min]
    if len(c) < 50:
        return {'alpha': float('nan'), 'pdf_slope': float('nan'),
                'ccdf_slope': float('nan'), 'x_min': x_min, 'n_tail': len(c)}
    alpha = 1.0 + len(c) / np.sum(np.log(c / x_min))
    return {
        'alpha': float(alpha),
        'pdf_slope': float(-alpha),
        'ccdf_slope': float(-(alpha - 1.0)),
        'x_min': float(x_min),
        'n_tail': int(len(c)),
    }


def best_agent_stats(talents: np.ndarray, capitals: np.ndarray) -> dict:
    i = int(np.argmax(capitals))
    return {
        'best_idx': i,
        'best_talent': float(talents[i]),
        'best_capital': float(capitals[i]),
        'max_talent': float(talents.max()),
        'capital_of_max_talent': float(capitals[int(np.argmax(talents))]),
    }


def successful_talented_fraction(talents: np.ndarray, capitals: np.ndarray,
                                 talent_threshold: float = 0.7,
                                 capital_threshold: float = 10.0) -> float:
    """论文 §2.2 / §3 的 PT_0 指标：talent > 阈值 且 final capital > 初值的人占同组比例。"""
    mask = talents > talent_threshold
    if mask.sum() == 0:
        return float('nan')
    return float((capitals[mask] > capital_threshold).sum() / mask.sum())


def aggregate_runs(results) -> dict:
    """从多次 RunResult 聚合统计。"""
    talents_best = np.array([r.talents[int(np.argmax(r.capitals))] for r in results])
    capitals_best = np.array([r.capitals.max() for r in results])
    all_capitals = np.concatenate([r.capitals for r in results])

    pt0_list = [successful_talented_fraction(r.talents, r.capitals) for r in results]

    return {
        'talents_best': talents_best,
        'capitals_best': capitals_best,
        'all_capitals': all_capitals,
        'mean_talent_best': float(np.mean(talents_best)),
        'std_talent_best': float(np.std(talents_best)),
        'frac_high_talent_best': float(np.mean(talents_best > 0.8)),
        'pt0_mean': float(np.nanmean(pt0_list)),
    }
