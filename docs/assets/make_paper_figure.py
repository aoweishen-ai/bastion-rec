"""Draw the accuracy-versus-latency figure used in the README.

The operating points are copied from Table 9 of the paper (Amazon-Beauty, mean latency per
request on one A100 at batch size 1). They are not outputs of this repository. Run from the
repository root:  python docs/assets/make_paper_figure.py
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

# (mean latency ms, NDCG@10) from Table 9 of the paper.
POINTS = {
    "BASTION": [(8.27, 0.0389), (10.18, 0.0412), (12.09, 0.0427), (14.50, 0.0441), (18.11, 0.0450)],
    "TIGER": [(7.9, 0.0318), (10.5, 0.0347), (14.6, 0.0369), (30.4, 0.0383), (57.2, 0.0388),
              (111.5, 0.0389)],
    "TIGER-SC": [(11.6, 0.0356), (21.6, 0.0374), (42.3, 0.0392), (83.4, 0.0397)],
    "TIGER-TV": [(11.7, 0.0371), (14.5, 0.0388), (16.2, 0.0397), (32.1, 0.0409)],
    "LatentR3": [(18.1, 0.0388), (23.2, 0.0406), (28.3, 0.0412), (33.4, 0.0413)],
}
ORDER = ["BASTION", "TIGER", "TIGER-SC", "TIGER-TV", "LatentR3"]
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2",
              "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030",
             "axis": "#474747",
             "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]},
}
# Direct-label offsets in points, chosen so the five end labels do not collide.
LABEL_OFFSETS = {"BASTION": ((9, 0), "left"), "TIGER": ((0, -13), "center"),
                 "TIGER-SC": ((9, 0), "left"), "TIGER-TV": ((9, -6), "left"),
                 "LatentR3": ((9, 4), "left")}


def draw(theme_name: str, path: str) -> None:
    theme = THEMES[theme_name]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axis = plt.subplots(figsize=(8.4, 4.9), dpi=200)
    figure.patch.set_facecolor(theme["surface"])
    axis.set_facecolor(theme["surface"])

    for name, color in reversed(list(zip(ORDER, theme["series"]))):
        xs, ys = zip(*POINTS[name])
        axis.plot(xs, ys, color=color, linewidth=2.0 if name != "BASTION" else 2.6,
                  solid_capstyle="round", solid_joinstyle="round", marker="o", markersize=6,
                  markeredgecolor=theme["surface"], markeredgewidth=1.6, label=name,
                  zorder=4 if name == "BASTION" else 3)
        offset, align = LABEL_OFFSETS[name]
        axis.annotate(name, (xs[-1], ys[-1]), xytext=offset, ha=align,
                      textcoords="offset points", fontsize=9,
                      color=theme["ink"] if name == "BASTION" else theme["ink2"],
                      fontweight="bold" if name == "BASTION" else "normal", va="center")

    # Headline: the same mean latency, TIGER beam 20 versus BASTION.
    axis.annotate("", xy=(14.5, 0.0438), xytext=(14.5, 0.0372),
                  arrowprops={"arrowstyle": "-|>", "color": theme["ink"], "lw": 1.2,
                              "shrinkA": 0, "shrinkB": 0}, zorder=5)
    axis.annotate("+19.5% NDCG@10", (14.5, 0.0430), xytext=(8, 2), textcoords="offset points",
                  ha="left", va="bottom", fontsize=10, fontweight="bold", color=theme["ink"])
    axis.annotate("at the same mean latency", (14.5, 0.0430), xytext=(8, 0),
                  textcoords="offset points", ha="left", va="top", fontsize=9,
                  color=theme["ink2"])

    axis.set_xscale("log")
    axis.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100]))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} ms"))
    axis.set_xlim(6, 170)
    axis.set_ylim(0.030, 0.0465)
    axis.yaxis.set_major_locator(FixedLocator([0.030, 0.035, 0.040, 0.045]))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}"))
    axis.grid(axis="y", color=theme["grid"], linewidth=0.8)
    axis.grid(axis="x", visible=False)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        axis.spines[side].set_color(theme["axis"])
        axis.spines[side].set_linewidth(0.8)
    axis.tick_params(colors=theme["ink2"], labelsize=9, length=0, pad=6)
    axis.set_xlabel("mean latency per request (log scale)", color=theme["ink2"], fontsize=9,
                    labelpad=8)
    axis.set_ylabel("NDCG@10", color=theme["ink2"], fontsize=9, labelpad=8)

    handles, labels = axis.get_legend_handles_labels()
    ordered = sorted(zip(handles, labels), key=lambda pair: ORDER.index(pair[1]))
    legend = axis.legend([h for h, _ in ordered], [l for _, l in ordered], loc="lower right",
                         frameon=False, fontsize=9, handlelength=2.0, labelcolor=theme["ink2"])
    for handle in legend.legend_handles:
        handle.set_markeredgewidth(0)

    figure.text(0.065, 0.955, "Accuracy versus latency on Amazon-Beauty", fontsize=12.5,
                fontweight="bold", color=theme["ink"], ha="left", va="top")
    figure.text(0.065, 0.905, "Operating points reported in Table 9 of the paper · one A100, "
                "batch size 1 · not produced by this repository", fontsize=9,
                color=theme["ink2"], ha="left", va="top")
    figure.subplots_adjust(left=0.085, right=0.95, top=0.84, bottom=0.13)
    figure.savefig(path, facecolor=theme["surface"])
    plt.close(figure)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for name in THEMES:
        draw(name, os.path.join(here, f"paper_frontier_{name}.png"))
        print(os.path.join(here, f"paper_frontier_{name}.png"))
