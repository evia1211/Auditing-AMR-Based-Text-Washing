import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("experiments/results")
FIGURES = Path("experiments/figures")

FIGURES.mkdir(parents=True, exist_ok=True)

CONFIGS = ["no_wash", "direct", "assisted", "strict"]
ATTACKERS = ["similarity", "model", "likelihood"]

LABELS = {
    "no_wash": "No washing",
    "direct": "Direct",
    "assisted": "Source-assisted",
    "strict": "Strict facts-only",
    "similarity": "Similarity",
    "model": "Model-based",
    "likelihood": "Likelihood",
}

COLORS = {
    "no_wash": "#7F7F7F",
    "direct": "#4C78A8",
    "assisted": "#F28E2B",
    "strict": "#59A14F",
    "similarity": "#4C78A8",
    "model": "#F28E2B",
    "likelihood": "#B279A2",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def read_csv(filename):
    with (RESULTS / filename).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def number(value):
    return float(value) if value not in ("", None) else np.nan


def save(fig, filename):
    fig.tight_layout()

    for extension in ["png", "pdf"]:
        path = FIGURES / f"{filename}.{extension}"

        fig.savefig(
            path,
            bbox_inches="tight",
            facecolor="white",
        )

        print(f"Saved: {path}")

    plt.close(fig)


def figure_1(rows):
    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(CONFIGS))
    width = 0.24

    for i, attacker in enumerate(ATTACKERS):
        values = [
            number(rows[c][f"{attacker}_accuracy"])
            for c in CONFIGS
        ]

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=LABELS[attacker],
            color=COLORS[attacker],
        )

        for bar, value in zip(bars, values):
            if np.isfinite(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 1.5,
                    f"{value:.1f}",
                    ha="center",
                    fontsize=8,
                )

    ax.axhline(
        50, color="black", linestyle="--",
        linewidth=1, label="Random guessing"
    )

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[c] for c in CONFIGS])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Source identification accuracy (%)")
    ax.set_title("Source Identification Across Attackers")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    ax.grid(axis="y", alpha=0.2)

    save(fig, "figure_1_attacker_accuracy")


def figure_2():
    rows = read_csv("final_bootstrap_accuracy.csv")

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4.8), sharey=True
    )

    for ax, attacker in zip(axes, ATTACKERS):
        subset = {
            row["configuration"]: row
            for row in rows
            if row["attacker"] == attacker
        }

        ax.axvline(
            50, color="black",
            linestyle="--", linewidth=1
        )

        for i, config in enumerate(CONFIGS):
            if config not in subset:
                continue

            row = subset[config]

            estimate = float(row["accuracy_percent"])
            lower = float(row["ci_lower"])
            upper = float(row["ci_upper"])

            ax.errorbar(
                estimate,
                i,
                xerr=[
                    [max(0, estimate - lower)],
                    [max(0, upper - estimate)],
                ],
                fmt="o",
                color=COLORS[config],
                capsize=4,
                markersize=7,
            )

        if not subset:
            ax.text(
                0.5, 0.5, "Pending",
                transform=ax.transAxes,
                ha="center",
            )

        ax.set_title(LABELS[attacker])
        ax.set_xlim(0, 105)
        ax.set_xlabel("Accuracy (%)")
        ax.grid(axis="x", alpha=0.2)

    axes[0].set_yticks(range(len(CONFIGS)))
    axes[0].set_yticklabels([LABELS[c] for c in CONFIGS])
    axes[0].invert_yaxis()

    fig.suptitle("Attacker Accuracy with 95% Bootstrap Intervals")

    save(fig, "figure_2_bootstrap_intervals")


def figure_3(rows):
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for config in CONFIGS:
        row = rows[config]

        leakage = number(row["max_advantage_pp"])
        preservation = number(row["semantic_preservation"])

        available = int(row["attackers_available"])

        label = LABELS[config]

        if available < 3:
            label += f" ({available}/3 attackers)"

        ax.scatter(
            leakage,
            preservation,
            s=110,
            color=COLORS[config],
            label=label,
            zorder=3,
        )

    ax.set_xlim(-2, 53)
    ax.set_ylim(88, 102)
    ax.set_xlabel("Maximum observed attacker advantage (pp)")
    ax.set_ylabel("NLI semantic preservation (%)")
    ax.set_title("Privacy-Preservation Trade-off")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")

    ax.annotate(
        "Preferred direction",
        xy=(1, 100),
        xytext=(15, 98.5),
        arrowprops={"arrowstyle": "->"},
        fontsize=10,
    )

    save(fig, "figure_3_privacy_preservation")


def figure_4(session_rows):
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4.8), sharey=True
    )

    sizes = [1, 2, 4, 8, 16]

    for ax, attacker in zip(axes, ATTACKERS):
        has_data = False

        for config in CONFIGS:
            subset = {
                int(row["session_size"]): row
                for row in session_rows
                if row["configuration"] == config
            }

            values = [
                number(subset[s][f"{attacker}_accuracy"])
                if s in subset else np.nan
                for s in sizes
            ]

            if np.any(np.isfinite(values)):
                has_data = True

                ax.plot(
                    sizes,
                    values,
                    marker="o",
                    linewidth=2,
                    color=COLORS[config],
                    label=LABELS[config],
                )

        if not has_data:
            ax.text(
                0.5, 0.5, "Pending",
                transform=ax.transAxes,
                ha="center",
            )

        ax.axhline(
            50, color="black",
            linestyle="--", linewidth=1
        )

        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes)
        ax.set_xticklabels(sizes)
        ax.set_ylim(0, 105)
        ax.set_title(LABELS[attacker])
        ax.set_xlabel("Texts per session")
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Source identification accuracy (%)")

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="lower center", ncol=4
    )

    fig.suptitle("Source Identification Across Multiple Releases")
    fig.subplots_adjust(bottom=0.22)

    save(fig, "figure_4_session_accuracy")


def figure_5(session_rows):
    fig, ax = plt.subplots(figsize=(8, 5))

    sizes = [1, 2, 4, 8, 16]

    for config in CONFIGS:
        subset = {
            int(row["session_size"]): row
            for row in session_rows
            if row["configuration"] == config
        }

        values = [
            number(subset[s]["all_equivalent_percent"])
            if s in subset else np.nan
            for s in sizes
        ]

        ax.plot(
            sizes,
            values,
            marker="o",
            linewidth=2,
            color=COLORS[config],
            label=LABELS[config],
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels(sizes)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Texts per session")
    ax.set_ylabel("Fully equivalent sessions (%)")
    ax.set_title("Semantic Preservation Across Multiple Releases")
    ax.grid(alpha=0.2)
    ax.legend()

    save(fig, "figure_5_session_preservation")


def figure_6():
    rows = [
        row for row in read_csv("final_category_analysis.csv")
        if row["attacker"] == "similarity"
        and row["configuration"] != "no_wash"
    ]

    categories = sorted({row["category"] for row in rows})

    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = np.arange(len(categories))
    width = 0.25

    for i, config in enumerate(CONFIGS[1:]):
        subset = {
            row["category"]: row
            for row in rows
            if row["configuration"] == config
        }

        values = [
            100 - float(subset[c]["semantic_preservation"])
            if c in subset else np.nan
            for c in categories
        ]

        ax.bar(
            x + (i - 1) * width,
            values,
            width,
            color=COLORS[config],
            label=LABELS[config],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [c.capitalize() for c in categories],
        rotation=35,
        ha="right",
    )

    ax.set_ylabel("NLI-flagged failure rate (%)")
    ax.set_title("Semantic Failure Rates by Category")
    ax.set_ylim(0, 35)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()

    save(fig, "figure_6_category_failures")


def main():
    source_rows = {
        row["configuration"]: row
        for row in read_csv("combined_source_choice.csv")
        if row["dataset"] == "final"
    }

    session_rows = [
        row for row in read_csv("combined_source_session.csv")
        if row["dataset"] == "final"
    ]

    print("Generating figures:\n")

    figure_1(source_rows)
    figure_2()
    figure_3(source_rows)
    figure_4(session_rows)
    figure_5(session_rows)
    figure_6()

    print("\nFigure generation complete.")
    print(f"Output directory: {FIGURES}")


if __name__ == "__main__":
    main()
