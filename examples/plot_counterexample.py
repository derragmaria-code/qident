"""Rebuild the README graph from Section 6 using deterministic simulation.

Run from the repository root with qident and matplotlib installed.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

import qident as qi
from counterexample import representation


def main():
    rng = np.random.default_rng(2026)
    size = 400_000
    s = rng.random((size, 2))
    changed = np.arange(size) % 2
    sp = s.copy()
    sp[np.arange(size), changed] = rng.random(size)
    powers = 2 ** np.arange(1, 11)
    values = []
    for exponent in powers:
        n = int(exponent)
        report = qi.pairs(representation(s, n), representation(sp, n), changed)
        values.append([report.epsilon, report.B_star])
    epsilon, cost = np.array(values).T
    fig, ax = plt.subplots(figsize=(9, 4.25))
    ink, teal, rust = '#152D44', '#067E79', '#BC4D22'
    fig.subplots_adjust(left=.085, right=.835, bottom=.19, top=.83)
    fig.text(.085, .91, 'Sparse changes can hide assignment error',
             color=ink, fontsize=17, fontweight='bold')
    ax.set_xscale('log', base=2)
    ax.set_xticks(powers, labels=powers)
    ax.set_ylim(-.02, .555)
    ax.set_xlim(2, 1024)
    ax.grid(axis='y', color='#DFE6EA')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=ink)
    ax.set_xlabel('Exponent n', color=ink, labelpad=8)
    ax.axhline(.5, color=ink, linewidth=1.6, linestyle='--')
    ax.text(1024, .529, r'Exact $E_*=0.5$', ha='right', va='center', color=ink)
    for y, label, color, marker in [(epsilon, r'$\varepsilon$', teal, 'o'),
                                    (cost, r'$B_*$', rust, 's')]:
        ax.plot(powers, y, color=color, marker=marker, linewidth=2.3, clip_on=False)
        ax.annotate(f'{label}  {y[-1]:.4f}', xy=(1024, y[-1]), xytext=(10, 0),
                    textcoords='offset points', va='center', color=color, fontsize=12)
    fig.text(.085, .022, '400,000 simulated pairs per exponent  ·  Shared draws, seed 2026',
             fontsize=9, color='#50657B')
    path = Path(__file__).resolve().parents[1] / 'docs' / 'counterexample.png'
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
