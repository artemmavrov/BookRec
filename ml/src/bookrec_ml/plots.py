from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e0"
REFERENCE = "#8a8984"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 22,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.labelcolor": TEXT_SECONDARY,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
    }
)

PERCENT = PercentFormatter(xmax=1.0, decimals=0)
THOUSANDS = FuncFormatter(
    lambda value, _: f"{value / 1000:g}K" if value >= 1000 else f"{value:.0f}"
)


def figure(
    title: str, subtitle: str | None = None, size: tuple[float, float] = (8, 4.5)
) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=size)
    ax.set_title(title)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=TEXT_SECONDARY, fontsize=9)
    return fig, ax


def bars(ax: Axes, x, heights, color: str = SERIES[0], width: float = 0.6, labels=None) -> None:
    ax.bar(x, heights, width=width, color=color, edgecolor=SURFACE, linewidth=1)
    if labels is not None:
        for position, height, label in zip(x, heights, labels, strict=True):
            ax.annotate(
                label,
                (position, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=TEXT_PRIMARY,
                fontsize=9,
            )


def save(fig: Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
