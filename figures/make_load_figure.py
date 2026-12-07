"""Figure: power and energy per token under load (load tests).

(a) Mean GPU power vs request rate: measured, and Eq. 3 fitted to each measured curve. (b) Measured GPU energy per output
token of every GPU relative to the most efficient GPU that keeps up with the load: the most efficient GPU changes with
the load.

Input: the pickle written by the Figure 3 cell of WattGPU_plus_server_paper.ipynb (figures/load_predictions.pkl).
    python figures/make_load_figure.py [figures/load_predictions.pkl]
"""
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

OUT = "figures/fig_load"
# Colors and markers as in make_figures.py, ordered by TDP.
STYLE = {"Tesla T4": ("#7f7f7f", "D", "T4"), "L4": ("#008300", "P", "L4"), "A30 PCIe": ("#d98c00", "s", "A30"),
         "Tesla V100 SXM2 32 GB": ("#8c564b", "^", "V100"), "L40S": ("#e87ba4", "v", "L40S"),
         "H100 NVL 94 GB": ("#6250d6", "X", "H100 NVL"), "H200 SXM 141 GB": ("#e34948", "*", "H200")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6, "legend.frameon": False})


def main(path):
    c = pickle.load(open(path, "rb"))
    MEAS, FIT_CURVES, LLMS = c["MEAS"], c["FIT_CURVES"], c["LLMS"]
    fig, axes = plt.subplots(2, len(LLMS), figsize=(7.2, 4.9), sharex=True, gridspec_kw={"hspace": 0.12})
    grid = np.geomspace(0.012, 260, 300)
    for col, llm in enumerate(LLMS):
        name = llm.split("/")[-1].replace("-Instruct", "").replace("-", " ")
        # (a) measured power vs load, and Eq. 3 fitted to it
        ax = axes[0, col]
        for gpu, (color, mk, _) in STYLE.items():
            if (llm, gpu) not in FIT_CURVES:
                continue
            m = MEAS.loc[(llm, gpu)]
            m = m[m.keeps_up]
            ax.plot(*FIT_CURVES[(llm, gpu)], color=color, lw=1.2)
            ax.scatter(m.index, m.P, color=color, marker=mk, s=30 if mk == "*" else 18, lw=0.3, edgecolor="white", zorder=3)
        ax.set(xscale="log", xlim=(0.012, 300), ylim=(0, None))
        ax.set_title(name, fontsize=8.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.5)
        # (b) measured energy per output token relative to the most efficient GPU that keeps up with the load.
        # Measured power is interpolated (linear in power, log in the rate) between the tested rates, as in the
        # evaluation; markers show the tested rates.
        ax = axes[1, col]
        curves = {}
        for gpu in STYLE:
            if (llm, gpu) not in FIT_CURVES:
                continue
            m = MEAS.loc[(llm, gpu)]
            m = m[m.keeps_up]
            x, y = np.log(m.index.to_numpy(float)), m.P.to_numpy()
            P = np.where(grid <= m.index.max(), np.interp(np.log(grid), x, y), np.nan)
            curves[gpu] = (P, m)
        best = np.nanmin(np.vstack([P for P, _ in curves.values()]), axis=0)
        for gpu, (P, m) in curves.items():
            color, mk, lab = STYLE[gpu]
            ax.plot(grid, P / best, color=color, lw=0.9)
            ax.scatter(m.index, m.P / np.interp(np.log(m.index.to_numpy(float)), np.log(grid), best), color=color,
                       marker=mk, s=12, lw=0.3, edgecolor="white", zorder=3)
        ax.set(xscale="log", yscale="log", ylim=(0.93, 12), xlabel="request rate (req/s)")
        ax.set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(color=GRID, lw=0.5)
    for ax in axes.flat:
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.1, 1, 10, 100]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0, 0].set_ylabel("mean GPU power (W)")
    axes[1, 0].set_ylabel("energy per token\nrelative to best GPU")
    for k, lab in enumerate(["(a)", "(b)"]):
        axes[k, 0].text(-0.2, 1.0, lab, transform=axes[k, 0].transAxes, fontsize=8, fontweight="bold")
    h = [plt.Line2D([], [], color=s[0], marker=s[1], ls="-", lw=0.9, ms=4, mec="white", mew=0.3) for s in STYLE.values()]
    l = [s[2] for s in STYLE.values()]
    fig.legend(h, l, loc="lower center", ncol=7, fontsize=6.5, bbox_to_anchor=(0.5, -0.01), columnspacing=0.8,
               handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{OUT}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}.png", bbox_inches="tight", dpi=200)
    print(f"wrote {OUT}.pdf and .png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "figures/load_predictions.pkl")
