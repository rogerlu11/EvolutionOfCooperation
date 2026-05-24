"""复现 Talent vs Luck 论文的主入口。

使用方法：
    python main.py single        # E1-E3 单次运行
    python main.py monte         # E4-E5 100 次蒙特卡洛
    python main.py all           # 全跑
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.simulator import SimConfig, simulate_one_run
from src.runner import run_monte_carlo
from src import metrics, plots

RESULTS = Path(__file__).parent / 'results'
RESULTS.mkdir(exist_ok=True)


def run_single():
    print('=' * 60)
    print('E1-E3: Single run reproduction (Fig.3 / Fig.4 / Fig.5)')
    print('=' * 60)
    cfg = SimConfig()
    r = simulate_one_run(cfg, seed=cfg.seed)

    # 数值指标
    share = metrics.pareto_share(r.capitals, 0.20)
    slope, x_min = metrics.power_law_slope(r.capitals)
    bs = metrics.best_agent_stats(r.talents, r.capitals)
    pt0 = metrics.successful_talented_fraction(r.talents, r.capitals)

    hill = metrics.hill_estimator(r.capitals)
    out = {
        'top20_capital_share': share,
        'power_law_slope_loglog_fit': slope,
        'power_law_xmin_loglog_fit': x_min,
        'hill_estimator': hill,
        'best_agent': bs,
        'pt0_fraction_T_gt_0p7_with_C_gt_C0': pt0,
        'mean_lucky': float(r.lucky_counts.mean()),
        'mean_unlucky': float(r.unlucky_counts.mean()),
        'max_lucky': int(r.lucky_counts.max()),
        'max_unlucky': int(r.unlucky_counts.max()),
    }
    print(json.dumps(out, indent=2))
    (RESULTS / 'single_run_metrics.json').write_text(json.dumps(out, indent=2))

    # 画图
    plots.fig3_capital_distribution(
        r.capitals, str(RESULTS / 'fig3_capital_distribution.png'),
        powerlaw_slope=slope)
    plots.fig4_talent_vs_capital(
        r.talents, r.capitals, str(RESULTS / 'fig4_talent_vs_capital.png'))
    plots.fig5_luck_vs_capital(
        r.capitals, r.lucky_counts, r.unlucky_counts,
        str(RESULTS / 'fig5_luck_vs_capital.png'))
    print(f'Saved figures to {RESULTS}')
    return out


def run_monte(n_runs=100):
    print('=' * 60)
    print(f'E4-E5: Monte Carlo {n_runs} runs (Fig.7 / Fig.8)')
    print('=' * 60)
    cfg = SimConfig()
    results = run_monte_carlo(cfg, n_runs=n_runs, base_seed=cfg.seed,
                              parallel=True)
    agg = metrics.aggregate_runs(results)
    slope, x_min = metrics.power_law_slope(agg['all_capitals'])
    hill = metrics.hill_estimator(agg['all_capitals'], x_min=1000.0)

    out = {
        'n_runs': n_runs,
        'mean_talent_best': agg['mean_talent_best'],
        'std_talent_best': agg['std_talent_best'],
        'frac_high_talent_in_best': agg['frac_high_talent_best'],
        'pt0_mean': agg['pt0_mean'],
        'aggregated_loglog_slope': slope,
        'aggregated_loglog_xmin': x_min,
        'hill_estimator_xmin1000': hill,
        'best_capital_top10': sorted(agg['capitals_best'].tolist(), reverse=True)[:10],
    }
    print(json.dumps(out, indent=2))
    (RESULTS / 'monte_metrics.json').write_text(json.dumps(out, indent=2))

    plots.fig7_aggregated_powerlaw(
        agg['all_capitals'], slope, str(RESULTS / 'fig7_aggregated_powerlaw.png'))
    plots.fig8_best_talent_distribution(
        agg['talents_best'], str(RESULTS / 'fig8_best_talent_distribution.png'))
    print(f'Saved figures to {RESULTS}')
    return out


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode in ('single', 'all'):
        run_single()
    if mode in ('monte', 'all'):
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
        run_monte(n)
