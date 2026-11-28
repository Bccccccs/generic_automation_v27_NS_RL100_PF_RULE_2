"""Static Pareto plots for the two force metrics, relative to paired ROM off."""
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def plot(root, summaries, tables):
    figure = Figure(figsize=(10.6, 8.2), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2, sharex=True, sharey=True).ravel()
    training = axes[0]
    training.set_title("Training starts · 32 Pareto frontiers", loc="left")
    for number, (front, _) in enumerate(tables["train"]):
        training.plot(*front.T, color="#166875", alpha=.33, linewidth=1.2,
                      label="Per-start Pareto frontier" if number == 0 else None)
    training.legend(loc="upper right", frameon=False, fontsize=8)

    for axis, case, (front, cloud) in zip(axes[1:], summaries["development"], tables["development"]):
        axis.set_title(f"Development start {case['start_index']}", loc="left")
        axis.scatter(*cloud.T, s=2, linewidths=0, alpha=.16, color="#627d98", rasterized=True)
        axis.plot(*front.T, color="#166875", linewidth=1.7, label="Pareto frontier")
        best = case["representatives"]["best_weighted"]
        axis.scatter(best["mean_change_N"], best["rms_change_N"], marker="D", s=43,
                     facecolors="none", edgecolors="#924c0e", linewidths=1.2, zorder=4,
                     label="Best return")
        for (seed, policy), marker, color in zip(case["policies"].items(), ("o", "^", "s"),
                                                ("#b44442", "#6d48a3", "#3067b0")):
            axis.scatter(policy["mean_change_N"], policy["rms_change_N"], marker=marker,
                         color=color, s=31, zorder=5, label=f"DQN {seed}")
    axes[-1].legend(loc="upper right", frameon=False, fontsize=8)

    for axis in axes:
        axis.axhline(0, color="#445461", linewidth=.7, linestyle="--")
        axis.axvline(0, color="#445461", linewidth=.7, linestyle="--")
        axis.scatter(0, 0, marker="+", color="#172b3a", s=55, linewidths=1.4, zorder=6)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=.17)
    figure.supxlabel("Change in signed mean upward force vs paired ROM all-off (N)")
    figure.supylabel("Change in demeaned RMS vs paired ROM all-off (N)")
    figure.savefig(root / "pareto.png", dpi=200)
    figure.savefig(root / "pareto.pdf")
