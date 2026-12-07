"""
Compares the search cost of the original CGP-NASV2 paper and of strategies B, C and D (NSGA-II and MOEA/D), where
cost = individuals x generations x epochs per network. Epochs per network are read from each run's search_archive.csv.
Writes a LaTeX table (report_tables_epochs.tex) and a grouped bar figure (figures/epochs_comparison.png).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SEARCH_IMAGES = 40000                                                   # images of the search set (80 % of 50 000)
# Paper CGP-NASV2 (Table 3 and Section 5): population 24, 30 generations, 36 epochs per network, 40 000 images
PAPER = {"pop": 24, "gens": 30, "epochs": 36.0, "images": 40000}
POP, GENS = 12, 10                                                      # population and generations of our searches
IMAGES_PER_EPOCH = {"B": 15000, "C": 40000, "D": 40000}                 # images used in each training epoch
COLORS = {"B": "#257de0", "C": "#f47230", "D": "#00b894", "Paper": "#8c8c8c"}
NAMES = {"B": "Estrategia B", "C": "Estrategia C", "D": "Estrategia D", "Paper": "Paper original"}


def epochs_per_network(folder):
    """Mean epochs per evaluated network in each of the 3 runs of a results folder."""
    return pd.Series([pd.read_csv(f"{folder}/seed_{s}/search_archive.csv").epochs.mean() for s in (1, 2, 3)])


# rows[(algorithm, method)] = dict with pop, gens, epochs (mean, std), cost (mean, std), eq (mean, std), images
rows = {}
rows[("NSGA-II", "Paper")] = {"pop": PAPER["pop"], "gens": PAPER["gens"], "epochs": (PAPER["epochs"], None),
                              "images": PAPER["images"]}
for algo, suffix in (("NSGA-II", ""), ("MOEA/D", "_moead")):
    for strat in ("B", "C", "D"):
        e = epochs_per_network(f"results_strategy_{strat.lower()}{suffix}")   # mean epochs of each run
        std = e.std(ddof=1)                                             # B and C are fixed by design (std = 0)
        rows[(algo, strat)] = {"pop": POP, "gens": GENS, "epochs": (e.mean(), std if std > 1e-9 else None),
                               "images": IMAGES_PER_EPOCH[strat]}

for r in rows.values():                                                 # cost = individuals x generations x epochs
    n = r["pop"] * r["gens"]                                            # networks trained in one search
    mean, std = r["epochs"]
    k = r["images"] / SEARCH_IMAGES                                     # epochs -> passes over the 40 000-image set
    r["cost"] = (n * mean, None if std is None else n * std)
    r["eq"] = (n * mean * k, None if std is None else n * std * k)


def fmt(pair, decimals=0):
    mean, std = pair
    return f"{mean:,.{decimals}f}".replace(",", "\\,") if std is None else \
        f"{mean:,.{decimals}f}".replace(",", "\\,") + f" $\\pm$ {std:,.{decimals}f}".replace(",", "\\,")


# ---------------------------------------------------------------- LaTeX table
EOL = " \\\\"                                                           # LaTeX row terminator
lines = []                                                              # body rows of the table
for algo in ("NSGA-II", "MOEA/D"):
    first = True                                                        # print the algorithm name once per block
    for strat in ("Paper", "B", "C", "D"):
        if (algo, strat) not in rows:
            continue
        r = rows[(algo, strat)]
        cells = [algo if first else "", NAMES[strat], str(r["pop"]), str(r["gens"]), fmt(r["epochs"], 2),
                 fmt(r["cost"]), fmt(r["eq"])]
        lines.append(" & ".join(cells) + EOL)
        first = False
    if algo == "NSGA-II":
        lines.append("\\midrule")

caption = ("Costo de la búsqueda, calculado como individuos $\\times$ generaciones $\\times$ épocas por red. "
           "En las estrategias proxy, las épocas por red son el promedio de cada corrida, y se muestra la media "
           "$\\pm$ desviación estándar de las 3 corridas; sin desviación, el valor es fijo por diseño. "
           "El costo equivalente expresa las épocas como pasadas completas sobre 40\\,000 imágenes "
           "(la estrategia B usa 15\\,000 imágenes por época).")
table = "\n".join([
    "\\begin{table}[t]",
    "\\caption{" + caption + "}",
    "\\label{tab:cost}",
    "\\small",
    "\\begin{tabular}{@{}llcccrr@{}}",
    "\\toprule",
    "Algoritmo & Método & \\makecell{Individuos} & \\makecell{Genera-\\\\ciones} & \\makecell{Épocas\\\\por red} & "
    "\\makecell{Costo\\\\(épocas)} & \\makecell{Costo\\\\equivalente}" + EOL,
    "\\midrule",
    *lines,
    "\\bottomrule",
    "\\end{tabular}",
    "\\end{table}",
])
head = "\n".join([
    "% Search cost (individuals x generations x epochs per network) of the original paper and strategies B, C and D.",
    "% Epochs from results_strategy_*/seed_*/search_archive.csv; paper: population 24, 30 generations, 36 epochs.",
    "\\documentclass{article}",
    "\\usepackage[T1]{fontenc}",
    "\\usepackage[spanish, es-tabla, es-nodecimaldot]{babel}",
    "\\usepackage{charter}",
    "\\usepackage{booktabs}",
    "\\usepackage{makecell}",
    "\\usepackage[labelfont=bf, labelsep=newline, justification=raggedright,",
    "            singlelinecheck=false]{caption}",
    "\\begin{document}",
    "",
])
Path("report_tables_epochs.tex").write_text(head + table + "\n\n\\end{document}\n", encoding="utf-8")

# --------------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
ax.set_axisbelow(True)
ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
used = set()                                                            # series already in the legend
for g, algo in enumerate(("NSGA-II", "MOEA/D")):
    members = [s for s in ("Paper", "B", "C", "D") if (algo, s) in rows]   # bars of this group
    for k, strat in enumerate(members):
        mean, std = rows[(algo, strat)]["eq"]
        x = g + (k - (len(members) - 1) / 2) * 0.22                     # bars centered on the group tick
        ax.bar(x, mean, 0.2, color=COLORS[strat], yerr=std, capsize=4,
               error_kw={"elinewidth": 1.3, "ecolor": "#333333"}, label=None if strat in used else NAMES[strat])
        ax.text(x, (mean + (std or 0)) * 1.12, f"{mean:,.0f}".replace(",", " "), ha="center", va="bottom", fontsize=9, color="#333333")
        used.add(strat)
ax.set_xticks([0, 1])
ax.set_xticklabels(["NSGA-II", "MOEA/D"], fontsize=11)
ax.set_yscale("log")                                                    # costs span two orders of magnitude
ax.set_ylim(100, 60000)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
ax.set_ylabel("Costo equivalente (escala logarítmica)", fontsize=10)
ax.set_title("Costo de la búsqueda", fontsize=14, fontweight="bold", loc="left")
ax.legend(frameon=False, fontsize=10, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08))
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/epochs_comparison.png", bbox_inches="tight", facecolor="white")
