"""Generate vector figures used by nature_submission.tex from recorded data."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "manuscript" / "figures"


def add_box(ax, xy, width, height, text, facecolor="#F5F7FA"):
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        linewidth=0.9,
        edgecolor="#344054",
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=8,
        color="#101828",
    )


def add_arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=0.9,
            color="#475467",
        )
    )


def make_method_figure(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 2.45))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0.35, 3.25)
    ax.axis("off")

    grid_x, grid_y, grid_size = 0.3, 1.15, 1.25
    ax.add_patch(
        Rectangle(
            (grid_x, grid_y),
            grid_size,
            grid_size,
            linewidth=1,
            edgecolor="#344054",
            facecolor="white",
        )
    )
    cell = grid_size / 7
    foreground_cells = {(1, 3), (2, 3), (3, 2), (3, 3), (4, 3), (5, 3)}
    for row in range(7):
        for column in range(7):
            face = "#475467" if (row, column) in foreground_cells else "white"
            ax.add_patch(
                Rectangle(
                    (grid_x + column * cell, grid_y + row * cell),
                    cell,
                    cell,
                    linewidth=0.35,
                    edgecolor="#98A2B3",
                    facecolor=face,
                )
            )
    ax.text(
        grid_x + grid_size / 2,
        2.68,
        "grayscale or RGB image",
        ha="center",
        fontsize=8,
    )

    add_box(ax, (2.15, 2.15), 2.2, 0.75, "image-derived targets\n$m,r,q^+,q^-,D,C$")
    add_box(ax, (2.15, 0.7), 2.2, 0.75, "shared convolutional encoder\ncell features h_p")
    add_box(ax, (5.0, 2.15), 2.0, 0.75, "energy head\nsoftmax -> $\\hat{m}$", "#EEF4FF")
    add_box(ax, (5.0, 0.7), 2.0, 0.75, "orientation head\ntanh -> $\\hat{r}$", "#F4F3FF")
    add_box(ax, (8.35, 1.35), 2.5, 0.9, "per-image objective\nL_E + L_P + L_R", "#ECFDF3")

    add_arrow(ax, (1.6, 2.15), (2.15, 2.52))
    add_arrow(ax, (1.6, 1.4), (2.15, 1.08))
    add_arrow(ax, (4.35, 1.15), (5.0, 2.35))
    add_arrow(ax, (4.35, 1.0), (5.0, 1.05))
    add_arrow(ax, (7.0, 2.52), (8.35, 1.95))
    add_arrow(ax, (7.0, 1.05), (8.35, 1.65))
    add_arrow(ax, (4.35, 2.52), (8.35, 1.75))

    fig.tight_layout(pad=0.2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def read_rows(filename: str) -> list[dict[str, str]]:
    with (RESULTS_DIR / filename).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def make_accuracy_figure(path: Path) -> None:
    rows = read_rows("rgb_multiseed_core_summary.csv")

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55), sharey=True)
    panels = ("MNIST", "Fashion-MNIST", "CIFAR-10")
    all_lows = [
        float(row["accuracy_delta_95ci_low_pp"]) for row in rows
    ]
    all_highs = [
        float(row["accuracy_delta_95ci_high_pp"]) for row in rows
    ]
    y_min = min(-1.0, min(all_lows) - 0.5)
    y_max = max(12.0, max(all_highs) + 0.5)

    for ax, title in zip(axes, panels):
        points = sorted(
            (row for row in rows if row["dataset"] == title),
            key=lambda row: int(row["epochs"]),
        )
        if [int(row["epochs"]) for row in points] != [1, 3, 5]:
            raise ValueError(f"summary CSV has incomplete epoch results for {title}")
        epochs = [int(row["epochs"]) for row in points]
        means = [float(row["accuracy_delta_mean_pp"]) for row in points]
        lower = [
            mean - float(row["accuracy_delta_95ci_low_pp"])
            for mean, row in zip(means, points)
        ]
        upper = [
            float(row["accuracy_delta_95ci_high_pp"]) - mean
            for mean, row in zip(means, points)
        ]
        ax.errorbar(
            epochs,
            means,
            yerr=[lower, upper],
            marker="o",
            linewidth=1.4,
            markersize=4,
            capsize=2,
            color="#D55E00",
        )
        ax.axhline(0, color="#667085", linewidth=0.8, linestyle=(0, (3, 2)))
        panel_title = "CIFAR-10 (native RGB)" if title == "CIFAR-10" else title
        ax.set_title(panel_title, fontsize=9)
        ax.set_xticks([1, 3, 5])
        ax.tick_params(axis="y", labelleft=True)
        ax.set_ylim(y_min, y_max)
        ax.grid(axis="y", color="#EAECF0", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    fig.text(0.5, 0.015, "Structural epochs", ha="center", fontsize=8)
    fig.text(
        0.012,
        0.5,
        "Accuracy gain over random features (pp)",
        va="center",
        rotation="vertical",
        fontsize=8,
    )
    fig.tight_layout(rect=(0.075, 0.09, 1, 1), w_pad=0.8)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    make_method_figure(FIGURES_DIR / "nature_method_schematic.pdf")
    make_accuracy_figure(FIGURES_DIR / "nature_probe_accuracy.pdf")
    print("Wrote nature_method_schematic.pdf and nature_probe_accuracy.pdf")


if __name__ == "__main__":
    main()
