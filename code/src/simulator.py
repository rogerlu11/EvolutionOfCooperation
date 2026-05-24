"""
Talent vs Luck (TvL) — single-run simulator.

实现论文 Pluchino, Biondo, Rapisarda (2018) §2 的 3 条规则：
  1. 没有事件相交   → 资本不变
  2. 至少一个好运事件 → 以概率 T_k 让资本翻倍 (rand < T_k 才生效)
  3. 至少一个坏运事件 → 资本折半 (与天赋无关)

约定（PRD §4.2 注 2）：同一时间步若同时被好运和坏运碰到，先结算坏运，再结算好运。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class SimConfig:
    # world
    size: int = 201
    periodic: bool = True
    # population
    N: int = 1000
    talent_mean: float = 0.6
    talent_std: float = 0.1
    talent_clip: tuple = (0.0, 1.0)
    initial_capital: float = 10.0
    # events
    N_E: int = 500
    lucky_ratio: float = 0.5
    step_size: int = 2
    intersect_radius: int = 1
    # simulation
    iterations: int = 80
    # rng
    seed: int = 20260504


@dataclass
class RunResult:
    talents: np.ndarray            # shape (N,)
    capitals: np.ndarray           # shape (N,)
    lucky_counts: np.ndarray       # shape (N,) — 总好运相交次数（不论是否抓住）
    unlucky_counts: np.ndarray     # shape (N,)
    capital_trace: np.ndarray = field(default=None)  # shape (T+1, N) 可选
    event_trace: list = field(default=None)          # 每个 agent 的 (step, kind) 列表


def _truncnorm(mean, std, lo, hi, size, rng):
    """高斯截断采样：用拒绝采样保证落在 [lo, hi]。"""
    out = np.empty(size, dtype=np.float64)
    n = 0
    while n < size:
        chunk = rng.normal(mean, std, size=size * 2)
        chunk = chunk[(chunk >= lo) & (chunk <= hi)]
        take = min(len(chunk), size - n)
        out[n:n + take] = chunk[:take]
        n += take
    return out


def _periodic_dist(a_xy, b_xy, size):
    """计算 a (N,2) 与 b (M,2) 之间的环面欧氏距离矩阵 (N, M)。"""
    diff = np.abs(a_xy[:, None, :] - b_xy[None, :, :])
    diff = np.minimum(diff, size - diff)
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def simulate_one_run(cfg: SimConfig, seed: int = None,
                     record_trace_for: int | None = None) -> RunResult:
    """跑一次完整仿真。

    record_trace_for: 如果不为 None，则记录指定 agent 数量（按 talent 排序后取头/尾）的
                      capital 轨迹与事件序列，用于复现 Fig.6 / Fig.9。MVP 默认 None。
    """
    rng = np.random.default_rng(seed if seed is not None else cfg.seed)

    # --- 初始化 agent ---
    agent_xy = rng.integers(0, cfg.size, size=(cfg.N, 2)).astype(np.int64)
    talents = _truncnorm(cfg.talent_mean, cfg.talent_std,
                         cfg.talent_clip[0], cfg.talent_clip[1],
                         cfg.N, rng)
    capitals = np.full(cfg.N, cfg.initial_capital, dtype=np.float64)

    # --- 初始化事件 ---
    event_xy = rng.integers(0, cfg.size, size=(cfg.N_E, 2)).astype(np.float64)
    n_lucky = int(round(cfg.N_E * cfg.lucky_ratio))
    event_kind = np.zeros(cfg.N_E, dtype=np.int8)  # 1 = lucky, -1 = unlucky
    event_kind[:n_lucky] = 1
    event_kind[n_lucky:] = -1
    rng.shuffle(event_kind)

    lucky_counts = np.zeros(cfg.N, dtype=np.int64)
    unlucky_counts = np.zeros(cfg.N, dtype=np.int64)

    capital_trace = None
    event_trace = None
    if record_trace_for is not None:
        capital_trace = np.zeros((cfg.iterations + 1, cfg.N), dtype=np.float64)
        capital_trace[0] = capitals
        event_trace = [[] for _ in range(cfg.N)]

    R = cfg.intersect_radius

    for step in range(cfg.iterations):
        # --- 事件随机游走：每步走 step_size 个 patch，方向均匀随机 ---
        angles = rng.uniform(0, 2 * np.pi, size=cfg.N_E)
        dx = cfg.step_size * np.cos(angles)
        dy = cfg.step_size * np.sin(angles)
        event_xy[:, 0] = (event_xy[:, 0] + dx) % cfg.size
        event_xy[:, 1] = (event_xy[:, 1] + dy) % cfg.size

        # --- 相遇判定：环面距离 ≤ R ---
        dist = _periodic_dist(agent_xy.astype(np.float64), event_xy, cfg.size)
        within = dist <= R                       # (N, N_E)

        # 每个 agent 的好运 / 坏运事件数
        lucky_mask = within & (event_kind[None, :] == 1)
        unlucky_mask = within & (event_kind[None, :] == -1)
        n_lucky_per_agent = lucky_mask.sum(axis=1)
        n_unlucky_per_agent = unlucky_mask.sum(axis=1)

        # 计数（不管是否抓住，与论文 Fig.5 panel a 一致）
        lucky_counts += n_lucky_per_agent
        unlucky_counts += n_unlucky_per_agent

        # --- 资本更新（先坏运，再好运）---
        unlucky_hit = n_unlucky_per_agent > 0
        capitals[unlucky_hit] *= 0.5

        lucky_hit = n_lucky_per_agent > 0
        # 抓住概率 = T_k；与论文一致，仅在"被碰到"时才掷骰子
        seize = rng.random(cfg.N) < talents
        doubled = lucky_hit & seize
        capitals[doubled] *= 2.0

        if capital_trace is not None:
            capital_trace[step + 1] = capitals
            for i in np.where(unlucky_hit)[0]:
                event_trace[i].append((step, 'unlucky'))
            for i in np.where(lucky_hit)[0]:
                event_trace[i].append((step, 'lucky_seized' if seize[i] else 'lucky_missed'))

    return RunResult(
        talents=talents,
        capitals=capitals,
        lucky_counts=lucky_counts,
        unlucky_counts=unlucky_counts,
        capital_trace=capital_trace,
        event_trace=event_trace,
    )


if __name__ == '__main__':
    cfg = SimConfig()
    r = simulate_one_run(cfg)
    print(f"N={cfg.N}, iterations={cfg.iterations}")
    print(f"min C = {r.capitals.min():.4g}, max C = {r.capitals.max():.4g}")
    i_best = int(np.argmax(r.capitals))
    print(f"best agent: talent={r.talents[i_best]:.3f}, capital={r.capitals[i_best]:.1f}")
    print(f"top 1% talent mean = {np.mean(r.talents[r.talents > np.quantile(r.talents, 0.99)]):.3f}")
