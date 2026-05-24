"""多次运行 + 聚合。"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List
import numpy as np

from .simulator import SimConfig, simulate_one_run, RunResult


def _worker(args):
    cfg, seed = args
    return simulate_one_run(cfg, seed=seed)


def run_monte_carlo(cfg: SimConfig, n_runs: int, base_seed: int = 20260504,
                    parallel: bool = True) -> List[RunResult]:
    seeds = [base_seed + i for i in range(n_runs)]
    if not parallel or n_runs == 1:
        return [simulate_one_run(cfg, seed=s) for s in seeds]
    args = [(cfg, s) for s in seeds]
    results = [None] * n_runs
    with ProcessPoolExecutor() as ex:
        futures = {ex.submit(_worker, a): i for i, a in enumerate(args)}
        for fut in as_completed(futures):
            i = futures[fut]
            results[i] = fut.result()
    return results
