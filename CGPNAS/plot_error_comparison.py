"""
Plots the CIFAR-10 test error after 100 epochs of strategies B, C and D as grouped bars (mean over 3 runs with its
standard deviation), one figure for NSGA-II and one for MOEA/D. The NSGA-II figure also includes the original
CGP-NASV2 paper results for the two architectures it reports. Figures go to figures/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROLES = ["boundary heavy", "knee", "boundary light"]                    # architecture roles, left to right
ROLE_LABELS = ["Boundary heavy", "Knee", "Boundary light"]              # x tick labels
STRATEGIES = ["B", "C", "D"]                                            # strategies compared in each figure
COLORS = {"B": "#257de0", "C": "#f47230", "D": "#00b894", "Paper": "#8c8c8c"}   # one color per bar series
PAPER = {"boundary heavy": (4.07, 0.17), "knee": (5.59, 0.50)}          # paper test error (mean, std) per role
BAR_W = 0.2                                                             # width of one bar


def load_runs(folder):
    """Return the final summaries of the 3 runs of a results folder as one DataFrame."""
    return pd.concat([pd.read_csv(f"{folder}/seed_{s}/final_summary.csv") for s in (1, 2, 3)], ignore_index=True)


def plot(suffix, title, out_path, with_paper):
    """
    Draw one figure.

    Args:
        suffix: "" for the NSGA-II results folders, "_moead" for the MOEA/D ones.
        title: Figure title.
        out_path: Where the PNG is saved.
        with_paper: If True, add the original paper bars where it reports a result.
    """
    runs = {s: load_runs(f"results_strategy_{s.lower()}{suffix}") for s in STRATEGIES}   # runs of each strategy
    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    used = set()                                                        # series that appear, for the legend
    for i, role in enumerate(ROLES):
        bars = []                                                       # (series name, mean, std) of this group
        for s in STRATEGIES:
            g = runs[s][runs[s].role == role].test_err_100ep            # test error of the 3 runs
            bars.append((s, g.mean(), g.std(ddof=1)))
        if with_paper and role in PAPER:
            bars.append(("Paper", *PAPER[role]))
        for k, (name, mean, std) in enumerate(bars):
            x = i + (k - (len(bars) - 1) / 2) * BAR_W * 1.1             # bars centered on the group tick
            ax.bar(x, mean, BAR_W, color=COLORS[name], yerr=std, capsize=4,
                   error_kw={"elinewidth": 1.3, "ecolor": "#333333"}, label=None if name in used else name)
            used.add(name)

    ax.set_ylim(0, 12.6)                                                # same scale in both figures; room for the largest std bar
    ax.set_yticks(range(0, 13, 2))
    ax.set_xticks(range(len(ROLES)))
    ax.set_xticklabels(ROLE_LABELS, fontsize=11)
    ax.set_ylabel("Error de prueba tras 100 épocas (%)", fontsize=11)
    ax.set_title(title, fontsize=14, fontweight="bold", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    names = {"B": "Estrategia B", "C": "Estrategia C", "D": "Estrategia D", "Paper": "Paper original"}
    ax.legend(handles, [names[l] for l in labels], frameon=False, fontsize=10, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    plot("", "Error en CIFAR-10 con NSGA-II", "figures/error_comparison_nsga2.png", with_paper=True)
    plot("_moead", "Error en CIFAR-10 con MOEA/D", "figures/error_comparison_moead.png", with_paper=False)
