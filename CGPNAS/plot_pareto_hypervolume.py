"""
Draws, for strategies B, C and D run with NSGA-II and with MOEA/D, the two search figures of the CGP-NAS paper from the saved
search archives:
the Pareto fronts of the independent runs (error vs MACs, log scale) and a boxplot of the normalized
hypervolume per generation across runs. Only proxy evaluations at 10 epochs are used, the only comparable ones.
A third figure places the architectures selected in each run after their 100-epoch training (test error).
Run folders without results yet are skipped. Run from the CGPNAS folder; the PNGs are written to figures/.
"""
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
import numpy as np
import pandas as pd

STRATEGIES = {
    "B": {"root": Path("results_strategy_b"), "err": "err_e1", "proxy": "10 epochs, 15k-image subset", "label": "B"},
    "B_moead": {"root": Path("results_strategy_b_moead"), "err": "err_e1", "proxy": "10 epochs, 15k-image subset",
                "label": "B with MOEA/D"},
    "C": {"root": Path("results_strategy_c"), "err": "err_e3", "proxy": "10 epochs, stage E3", "label": "C"},
    "D": {"root": Path("results_strategy_d"), "err": "err_e3", "proxy": "10 epochs, stage E3 with threshold",
          "label": "D"},
    "C_moead": {"root": Path("results_strategy_c_moead"), "err": "err_e3", "proxy": "10 epochs, stage E3",
                "label": "C with MOEA/D"},
    "D_moead": {"root": Path("results_strategy_d_moead"), "err": "err_e3",
                "proxy": "10 epochs, stage E3 with threshold", "label": "D with MOEA/D"},
}
GENERATIONS = 10        # planned generations of every search; later ones (a resumed run) are left out
OUT_DIR = Path("figures")
SEED_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]   # same categorical slots as the notebooks
ROLE_MARKERS = {"boundary heavy": "o", "knee": "s", "boundary light": "^"}   # as the notebooks' final figure

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b5b4ae", "axes.labelcolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.grid": True, "grid.color": "#e8e7e3", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
})


def seed_dirs(strategy, filename):
    """Run folders (seed_*) of a strategy that already hold the given result file."""
    return [d for d in sorted(STRATEGIES[strategy]["root"].glob("seed_*")) if (d / filename).exists()]


def load_runs(strategy):
    """
    Last-stage (10-epoch) evaluations of every run of a strategy.

    Args:
        strategy: Key of STRATEGIES.

    Returns:
        DataFrame with seed, gen, err (validation error %) and macs (millions) of each evaluated architecture,
        or None if no run of the strategy has finished its search.
    """
    cfg = STRATEGIES[strategy]
    runs = []                                                       # one DataFrame per seed
    for run_dir in seed_dirs(strategy, "search_archive.csv"):
        df = pd.read_csv(run_dir / "search_archive.csv")
        df = df[~df.failed.astype(bool) & df[cfg["err"]].notna() & (df.gen <= GENERATIONS)]   # valid, 10 epochs
        runs.append(pd.DataFrame({"seed": int(run_dir.name.split("_")[1]), "gen": df.gen,
                                  "err": df[cfg["err"]].round(2), "macs": df.macs}))   # rounding removes float noise
    return pd.concat(runs, ignore_index=True) if runs else None


def load_finals(strategy):
    """Architectures selected in every finished run of a strategy, with their 100-epoch test error and MACs."""
    finals = []                                                     # one DataFrame per seed
    for run_dir in seed_dirs(strategy, "final_summary.csv"):
        df = pd.read_csv(run_dir / "final_summary.csv")
        finals.append(pd.DataFrame({"seed": int(run_dir.name.split("_")[1]), "role": df.role,
                                    "err": df.test_err_100ep.round(2), "macs": df.MACs_M}))
    return pd.concat(finals, ignore_index=True) if finals else None


def pareto_front(F):
    """Non-dominated rows of F (both objectives minimized), sorted by the first objective."""
    F = F[np.lexsort((F[:, 1], F[:, 0]))]            # by first objective, ties by the second
    keep, best = [], np.inf                          # rows on the front and lowest second objective so far
    for x, y in F:
        if y < best:
            keep.append((x, y))
            best = y
    return np.array(keep)


def hypervolume_2d(F, ref):
    """Area dominated by the rows of F (both objectives minimized) inside the box bounded by ref."""
    front = pareto_front(F[np.all(F < ref, axis=1)])
    if len(front) == 0:
        return 0.0
    ceilings = np.r_[ref[1], front[:-1, 1]]          # upper bound of the second objective for each front point
    return float(np.sum((ref[0] - front[:, 0]) * (ceilings - front[:, 1])))


def log_macs_axis(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="minor", axis="y", color="#f1f0ed", linewidth=0.6)
    ax.set_ylabel("MACs (millions, log scale)")


def plot_pareto(strategy, runs):
    n_gen = runs.gen.max()                                          # generations of the search
    fig, ax = plt.subplots(figsize=(7, 6.5))
    handles = []                                                    # legend entries, one per seed
    for k, (seed, run) in enumerate(runs.groupby("seed")):
        alpha = 0.15 + 0.85 * (run.gen - 1) / max(n_gen - 1, 1)     # early generations faded, as in the paper
        colors = [to_rgba(SEED_COLORS[k], a) for a in alpha]        # one RGBA per point
        ax.scatter(run.err, run.macs, s=28, c=colors, edgecolor="none", zorder=2)
        front = pareto_front(run[["err", "macs"]].to_numpy())       # front of all generations of this run
        ax.step(front[:, 0], front[:, 1], where="post", linestyle="--", linewidth=1.5, color=SEED_COLORS[k], zorder=3)
        ax.scatter(front[:, 0], front[:, 1], marker="*", s=170, color=SEED_COLORS[k], edgecolor="white",
                   linewidth=0.8, zorder=4)
        handles.append(Line2D([], [], color=SEED_COLORS[k], marker="*", markersize=13, linestyle="--",
                              linewidth=1.5, label=f"Seed {seed} ({len(front)} on the front)"))
    handles.append(Line2D([], [], color="#8a8984", marker="o", markersize=6, linestyle="", alpha=0.3,
                          label="faded dot = earlier generation"))
    log_macs_axis(ax)
    ax.set_xlabel(f"% Validation error of the proxy ({STRATEGIES[strategy]['proxy']})")
    ax.set_title(f"Strategy {STRATEGIES[strategy]['label']}: CIFAR-10 Pareto fronts of {runs.seed.nunique()} runs")
    ax.legend(handles=handles, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"strategy_{strategy.lower()}_pareto_front.png")
    plt.close(fig)


def plot_final(strategy, finals, xlim, ylim):
    fig, ax = plt.subplots(figsize=(7, 6.5))
    for k, (seed, run) in enumerate(finals.groupby("seed")):
        front = pareto_front(run[["err", "macs"]].to_numpy())       # non-dominated selected architectures
        ax.step(front[:, 0], front[:, 1], where="post", linestyle="--", linewidth=1.5, color=SEED_COLORS[k], zorder=2)
        for _, row in run.iterrows():
            ax.scatter(row.err, row.macs, marker=ROLE_MARKERS[row.role], s=110, color=SEED_COLORS[k],
                       edgecolor="white", linewidth=1.2, zorder=3)
    handles = [Line2D([], [], color=SEED_COLORS[k], linestyle="--", linewidth=1.5, label=f"Seed {seed}")
               for k, seed in enumerate(finals.seed.unique())]
    handles += [Line2D([], [], color="#8a8984", marker=m, markersize=9, linestyle="", label=role)
                for role, m in ROLE_MARKERS.items()]
    log_macs_axis(ax)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("% Test error after 100 epochs (all 50k training images, 10k test images)")
    ax.set_title(textwrap.fill(f"Strategy {STRATEGIES[strategy]['label']}: selected architectures after the final "
                               "training", 60))                     # long strategy names take two lines
    ax.legend(handles=handles, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"strategy_{strategy.lower()}_final_100ep.png")
    plt.close(fig)


def hypervolume_table(runs):
    """
    Normalized hypervolume of the front accumulated up to each generation, for every run.

    Args:
        runs: Output of load_runs for one strategy.

    Returns:
        DataFrame (rows = generation, columns = seed). Both objectives are min-max scaled with the ideal and
        nadir points of all the runs of the strategy, and the nadir (1, 1) is the reference point, so the
        same scale applies to every seed and 1 would be a single architecture with the lowest error and MACs.
    """
    F = runs[["err", "macs"]].to_numpy()
    ideal, nadir = F.min(axis=0), F.max(axis=0)                     # common to all the seeds of the strategy
    scaled = runs.assign(err=(runs.err - ideal[0]) / (nadir[0] - ideal[0]),
                         macs=(runs.macs - ideal[1]) / (nadir[1] - ideal[1]))
    return pd.DataFrame({seed: {g: hypervolume_2d(run.loc[run.gen <= g, ["err", "macs"]].to_numpy(), np.ones(2))
                                for g in range(1, runs.gen.max() + 1)}
                         for seed, run in scaled.groupby("seed")}).rename_axis("gen")


def plot_hypervolume(strategy, hv, ylim):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(hv.to_numpy().T, positions=hv.index, widths=0.5, boxprops={"color": "#52514e"}, whiskerprops={"color": "#52514e"},
               capprops={"color": "#52514e"}, medianprops={"color": "#0b0b0b", "linewidth": 2.5},
               flierprops={"marker": "o", "markerfacecolor": "none"})
    offsets = np.linspace(-0.12, 0.12, hv.shape[1])               # small horizontal shift per seed
    for k, seed in enumerate(hv.columns):
        ax.scatter(hv.index + offsets[k], hv[seed], s=22, color=SEED_COLORS[k], edgecolor="white", linewidth=0.6,
                   zorder=3, label=f"Seed {seed}")
    ax.plot([], [], color="#0b0b0b", linewidth=2.5, label="median of the runs")
    ax.set_ylim(*ylim)
    ax.set_xlabel("Generations")
    ax.set_ylabel("Normalized hypervolume")
    ax.set_title(f"Strategy {STRATEGIES[strategy]['label']}: hypervolume of the Pareto front per generation "
                 f"({hv.shape[1]} runs)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"strategy_{strategy.lower()}_hypervolume_boxplot.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    all_runs = {s: r for s in STRATEGIES if (r := load_runs(s)) is not None}   # strategy -> 10-epoch evaluations
    for s in STRATEGIES.keys() - all_runs.keys():
        print(f"Strategy {s}: no finished search in {STRATEGIES[s]['root']}, skipped")
    all_hv = {s: hypervolume_table(runs) for s, runs in all_runs.items()}   # strategy -> hypervolume table
    low = min(hv.to_numpy().min() for hv in all_hv.values())               # lowest hypervolume of any strategy
    ylim = (np.floor(low * 10) / 10, 1.0)                                   # same y-range for every strategy
    for strategy, runs in all_runs.items():
        hv = all_hv[strategy]
        plot_pareto(strategy, runs)
        hv.to_csv(OUT_DIR / f"strategy_{strategy.lower()}_hypervolume.csv")
        plot_hypervolume(strategy, hv, ylim)
        print(f"Strategy {strategy}: {len(runs)} architectures at 10 epochs from {runs.seed.nunique()} runs")
        print(hv.round(3).T.to_string(), "\n")

    all_finals = {s: f for s in STRATEGIES if (f := load_finals(s)) is not None}   # strategy -> 100-epoch results
    both = pd.concat(all_finals.values())                                   # every strategy shares the same axes
    xlim = (np.floor(both.err.min()) - 0.5, np.ceil(both.err.max()) + 0.5)
    ylim = (both.macs.min() / 1.4, both.macs.max() * 1.4)
    for strategy, finals in all_finals.items():
        plot_final(strategy, finals, xlim, ylim)
        print(f"Strategy {strategy}, 100 epochs:")
        print(finals.to_string(index=False), "\n")
