"""复现论文 Fig.3 / Fig.4 / Fig.5 / Fig.7 / Fig.8 的画图工具。"""
from __future__ import annotations
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def fig3_capital_distribution(capitals: np.ndarray, save: str,
                              powerlaw_slope: float = None) -> None:
    """Fig.3 — 单次资本分布的 log-lin 与 log-log。"""
    c = capitals.copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # (a) log-lin：直方图
    bins_a = np.linspace(0, max(10, c.max()), 40)
    axes[0].hist(c, bins=bins_a, color='steelblue', edgecolor='k')
    axes[0].set_yscale('log')
    axes[0].set_xlabel('Final capital C')
    axes[0].set_ylabel('Number of agents (log)')
    axes[0].set_title('(a) Final capital — log-lin')

    # (b) log-log：幂律尾部
    pos = c[c > 0]
    bins_b = np.logspace(np.log10(pos.min()), np.log10(pos.max()), 30)
    counts, edges = np.histogram(pos, bins=bins_b)
    centers = np.sqrt(edges[:-1] * edges[1:])
    widths = edges[1:] - edges[:-1]
    pdf = counts / (counts.sum() * widths)
    axes[1].loglog(centers[counts > 0], pdf[counts > 0],
                   'o', color='steelblue')
    if powerlaw_slope is not None:
        x = centers[counts > 0]
        y = pdf[counts > 0]
        # 用一个穿过中位点的参考线
        x_ref = np.array([x.min(), x.max()])
        ref_y = y[len(y) // 2] * (x_ref / x[len(x) // 2]) ** powerlaw_slope
        axes[1].loglog(x_ref, ref_y, '--', color='crimson',
                       label=f'slope ≈ {powerlaw_slope:.2f}')
        axes[1].legend()
    axes[1].set_xlabel('Final capital C (log)')
    axes[1].set_ylabel('PDF (log)')
    axes[1].set_title('(b) Final capital — log-log')

    fig.suptitle('Fig.3 reproduction — Final capital distribution', y=1.02)
    fig.tight_layout()
    fig.savefig(save, dpi=130, bbox_inches='tight')
    plt.close(fig)


def fig4_talent_vs_capital(talents: np.ndarray, capitals: np.ndarray,
                           save: str) -> None:
    """Fig.4 — talent vs capital 双子图。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    pos = capitals.copy()
    pos[pos <= 0] = 1e-12

    axes[0].scatter(np.log10(pos), talents, s=10, alpha=0.5, color='steelblue')
    i_best = int(np.argmax(capitals))
    axes[0].scatter([np.log10(pos[i_best])], [talents[i_best]],
                    s=80, color='crimson', label=f'best (T={talents[i_best]:.2f})')
    axes[0].set_xlabel('log10(C)')
    axes[0].set_ylabel('Talent T')
    axes[0].set_title('(a) talent as f(capital)')
    axes[0].axhline(0.6, ls='--', color='gray')
    axes[0].legend()

    axes[1].scatter(talents, np.log10(pos), s=10, alpha=0.5, color='steelblue')
    axes[1].scatter([talents[i_best]], [np.log10(pos[i_best])],
                    s=80, color='crimson', label=f'best')
    i_max_t = int(np.argmax(talents))
    axes[1].scatter([talents[i_max_t]], [np.log10(pos[i_max_t])],
                    s=80, color='orange',
                    label=f'most talented (T={talents[i_max_t]:.2f})')
    axes[1].set_xlabel('Talent T')
    axes[1].set_ylabel('log10(C)')
    axes[1].set_title('(b) capital as f(talent)')
    axes[1].axvline(0.6, ls='--', color='gray')
    axes[1].legend()

    fig.suptitle('Fig.4 reproduction — Talent vs Capital', y=1.02)
    fig.tight_layout()
    fig.savefig(save, dpi=130, bbox_inches='tight')
    plt.close(fig)


def fig5_luck_vs_capital(capitals, lucky, unlucky, save: str) -> None:
    """Fig.5 — 好运/坏运次数 vs 资本 + 频次直方图。"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    pos = capitals.copy()
    pos[pos <= 0] = 1e-12

    axes[0, 0].scatter(np.log10(pos), lucky, s=10, alpha=0.5, color='seagreen')
    axes[0, 0].set_xlabel('log10(C)')
    axes[0, 0].set_ylabel('# lucky encounters')
    axes[0, 0].set_title('(a) lucky count vs capital')

    axes[0, 1].scatter(np.log10(pos), unlucky, s=10, alpha=0.5, color='crimson')
    axes[0, 1].set_xlabel('log10(C)')
    axes[0, 1].set_ylabel('# unlucky encounters')
    axes[0, 1].set_title('(b) unlucky count vs capital')

    bins = np.arange(0, max(lucky.max(), unlucky.max()) + 2)
    h_l, _ = np.histogram(lucky, bins=bins)
    h_u, _ = np.histogram(unlucky, bins=bins)
    centers = bins[:-1]

    axes[1, 0].bar(centers, h_l, color='seagreen', edgecolor='k')
    axes[1, 0].set_yscale('log')
    axes[1, 0].set_xlabel('# lucky events')
    axes[1, 0].set_ylabel('Count (log)')
    axes[1, 0].set_title('(c) lucky frequency')

    axes[1, 1].bar(centers, h_u, color='crimson', edgecolor='k')
    axes[1, 1].set_yscale('log')
    axes[1, 1].set_xlabel('# unlucky events')
    axes[1, 1].set_ylabel('Count (log)')
    axes[1, 1].set_title('(d) unlucky frequency')

    fig.suptitle('Fig.5 reproduction — Luck counts vs capital', y=1.0)
    fig.tight_layout()
    fig.savefig(save, dpi=130, bbox_inches='tight')
    plt.close(fig)


def fig7_aggregated_powerlaw(all_capitals: np.ndarray, slope: float,
                             save: str) -> None:
    pos = all_capitals[all_capitals > 0]
    bins = np.logspace(np.log10(pos.min()), np.log10(pos.max()), 40)
    counts, edges = np.histogram(pos, bins=bins)
    centers = np.sqrt(edges[:-1] * edges[1:])
    widths = edges[1:] - edges[:-1]
    pdf = counts / (counts.sum() * widths)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(centers[counts > 0], pdf[counts > 0], 'o', color='steelblue')

    x = centers[counts > 0]
    y = pdf[counts > 0]
    x_ref = np.array([x.min(), x.max()])
    ref_y = y[len(y) // 2] * (x_ref / x[len(x) // 2]) ** slope
    ax.loglog(x_ref, ref_y, '--', color='crimson', label=f'slope ≈ {slope:.2f}')
    ax.set_xlabel('Final capital C (log)')
    ax.set_ylabel('PDF (log)')
    ax.set_title('Fig.7 reproduction — aggregated capital distribution (100 runs)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(save, dpi=130, bbox_inches='tight')
    plt.close(fig)


def fig8_best_talent_distribution(talents_best: np.ndarray, save: str,
                                  m_T: float = 0.6, sigma_T: float = 0.1) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    bins = np.linspace(0, 1, 25)
    ax.hist(talents_best, bins=bins, density=True,
            color='steelblue', edgecolor='k', alpha=0.85,
            label=f'best performers (n={len(talents_best)})')

    # 高斯拟合
    mu = float(np.mean(talents_best))
    sigma = float(np.std(talents_best))
    xs = np.linspace(0, 1, 200)
    pdf = (1.0 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-(xs - mu) ** 2 / (2 * sigma ** 2))
    ax.plot(xs, pdf, color='crimson', lw=2,
            label=f'Gaussian fit μ={mu:.3f}, σ={sigma:.3f}')

    ax.axvline(m_T, ls='--', color='gray', label=f'population mean = {m_T}')
    ax.axvline(m_T + sigma_T, ls=':', color='gray')
    ax.axvline(m_T - sigma_T, ls=':', color='gray')

    ax.set_xlabel('Talent of the best performer per run')
    ax.set_ylabel('PDF')
    ax.set_title('Fig.8 reproduction — Talent distribution of best performers')
    ax.legend()
    fig.tight_layout()
    fig.savefig(save, dpi=130, bbox_inches='tight')
    plt.close(fig)
