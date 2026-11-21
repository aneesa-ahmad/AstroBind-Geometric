"""Figures for the paper, in the style of the submitted manuscript.

Fonts, sizes, colours, marker styles, panel arrangement and legend placement
follow the original plotting code; only the data differ.
"""

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import AutoMinorLocator, FixedLocator
from scipy.stats import gaussian_kde

from .evaluation import K_PER_KCAL
from .models import SEED
from .targets import RADICALS

SPECIES_LATEX = {
    "ch3oh": r"CH$_3$OH",
    "h2o": r"H$_2$O",
    "co": "CO",
    "hco": "HCO",
    "oh": "OH",
    "co2": r"CO$_2$",
    "ch2o": r"H$_2$CO",
    "ch3o": r"CH$_3$O",
    "ch2oh": r"CH$_2$OH",
    "hcooh": "HCOOH",
    "ch4": r"CH$_4$",
    "c2h2": r"C$_2$H$_2$",
    "ch3": r"CH$_3$",
}

CATEGORY_COLOURS = {
    "Geometric": "#6495ED",
    "H-bonding": "#F4A582",
    "Water density": "#B2ABD2",
    "Dangling OH": "#E6AB02",
    "Centre of mass": "#92C5DE",
    "Indicator": "#BDBDBD",
    "Species identity": "#66C2A5",
}

# The two series of the withholding, distribution and desorption figures.
RADICAL_COLOUR = "#57A8A4"
ML_COLOUR = "#4D9995"
# The distributions figure pairs the DFT series with an amber, which is far
# enough from the teal in hue that the two overlapping histograms never blend.
DFT_COLOUR = "#E3A857"
# The curves and the mean lines are too thin to read in the fill colours, so each
# takes a darker version of its own series colour.
DFT_LINE = "#9A6B1E"
ML_LINE = "#1E5B5A"

# Font sizes of the submitted distribution figure.
FS = 15
AXIS_FS = 18

# Panel and legend order of the submitted figures.
DISPLAY_ORDER = [
    "ch3oh",
    "h2o",
    "co",
    "hco",
    "oh",
    "co2",
    "ch2o",
    "ch3o",
    "ch2oh",
    "hcooh",
    "ch4",
    "c2h2",
    "ch3",
]
NON_RADICAL_COLOUR = "#C9E0E9"


def apply_style():
    sns.set_style("whitegrid")
    plt.rcParams.update(
        {
            "figure.figsize": (12, 6),
            "font.size": 12,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def input_labels(definitions_path):
    """Readable label and category for every model input, from the definitions file."""
    table = pd.read_csv(definitions_path).set_index("column")
    labels, categories = {}, {}
    for column, row in table.iterrows():
        if column.startswith("adsorbate_"):
            labels[column] = f"Identity: {SPECIES_LATEX[column.split('adsorbate_')[1]]}"
        else:
            name = row["name"].replace("Angstrom", r"$\AA$").replace("H-bond", "H-bond")
            labels[column] = name
        categories[column] = row["category"]
    return labels, categories


def _frame(ax):
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)


def _ticks(ax, axis="x", labelsize=13):
    # The whitegrid style switches tick marks off, so they are turned back on here.
    side = {"x": {"bottom": True, "top": False}, "y": {"left": True, "right": False}}[
        axis
    ]
    getattr(ax, f"{axis}axis").set_minor_locator(AutoMinorLocator(5))
    ax.tick_params(
        axis=axis,
        which="major",
        direction="out",
        length=7,
        width=1.1,
        color="black",
        labelsize=labelsize,
        **side,
    )
    ax.tick_params(
        axis=axis,
        which="minor",
        direction="out",
        length=3.5,
        width=0.8,
        color="black",
        **side,
    )


def kelvin(values):
    """Binding energies in kelvin, positive for a bound structure."""
    return -np.asarray(values) * K_PER_KCAL


def figure_cross_validated_scatter(predictions, path, r2, rmse, mae):
    """Cross-validated predictions against DFT, coloured by species."""
    colours = matplotlib.cm.tab20(np.linspace(0, 1, len(DISPLAY_ORDER)))
    species_colour = {s: colours[i] for i, s in enumerate(DISPLAY_ORDER)}
    fig, ax = plt.subplots(figsize=(8, 8))
    actual = kelvin(predictions.target_kcal.values)
    predicted = kelvin(predictions.predicted_kcal.values)
    for species in DISPLAY_ORDER:
        mask = (predictions.species == species).values
        if mask.sum() == 0:
            continue
        tag = " *" if species in RADICALS else ""
        ax.scatter(
            actual[mask],
            predicted[mask],
            c=[species_colour[species]],
            s=60,
            alpha=0.7,
            edgecolors="k",
            linewidth=0.3,
            label=f"{SPECIES_LATEX[species]}{tag} (n={mask.sum()})",
        )
    low, high = 0, max(actual.max(), predicted.max()) * 1.05
    ax.plot([low, high], [low, high], "k--", lw=1.5, alpha=0.6, label="y = x")
    ax.text(
        0.03,
        0.97,
        f"$R^2$ = {r2:.3f}\nRMSE = {rmse:.0f} K\nMAE = {mae:.0f} K",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=13,
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )
    ax.set_xlabel("DFT Binding Energy / K", fontsize=13)
    ax.set_ylabel("ML-predicted Binding Energy / K", fontsize=13)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=10, loc="lower right", ncol=2, framealpha=0.9)
    _frame(ax)
    _ticks(ax, "x")
    _ticks(ax, "y")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_per_species_and_withholding(per_species_table, withholding, path):
    """Panel (a) per-species accuracy, panel (b) the cost of withholding the radicals."""
    panel_a = per_species_table.copy()
    panel_a["label"] = [SPECIES_LATEX[s] for s in panel_a.index]
    panel_a["is_radical"] = [s in RADICALS for s in panel_a.index]
    panel_a = panel_a.sort_values("R2")
    colours = [RADICAL_COLOUR if r else NON_RADICAL_COLOUR for r in panel_a.is_radical]

    panel_b = withholding.sort_values("MAE_K_full")
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.3, 1]}
    )

    bars = ax_a.barh(
        panel_a.label, panel_a.R2, color=colours, edgecolor="black", lw=0.5, height=0.7
    )
    for bar, value in zip(bars, panel_a.R2):
        ax_a.text(
            max(value + 0.02, 0.05),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            fontsize=AXIS_FS + 2,
        )
    ax_a.set_xlabel(r"$R^2$ (pooled LOCO)", fontsize=AXIS_FS + 2)
    ax_a.set_xlim(-0.05, 1.0)
    ax_a.legend(
        handles=[
            Patch(facecolor=RADICAL_COLOUR, edgecolor="black", lw=0.5, label="Radical"),
            Patch(
                facecolor=NON_RADICAL_COLOUR,
                edgecolor="black",
                lw=0.5,
                label="Non-radical",
            ),
        ],
        fontsize=FS,
        loc="lower right",
        framealpha=0.9,
    )
    ax_a.set_title("(a)", fontsize=AXIS_FS, loc="left", fontweight="bold")
    _frame(ax_a)
    _ticks(ax_a, "x", labelsize=AXIS_FS)
    ax_a.tick_params(axis="y", which="major", labelsize=AXIS_FS)

    positions = np.arange(len(panel_b))
    height = 0.35
    full = ax_b.barh(
        positions - height / 2,
        panel_b.MAE_K_full,
        height,
        label="Full model (all species)",
        color=NON_RADICAL_COLOUR,
        edgecolor="black",
        lw=0.5,
    )
    withheld = ax_b.barh(
        positions + height / 2,
        panel_b.MAE_K_withheld,
        height,
        label="Radicals withheld from training",
        color=RADICAL_COLOUR,
        edgecolor="black",
        lw=0.5,
    )
    for bar, value in zip(full, panel_b.MAE_K_full):
        ax_b.text(
            value + 5,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.0f} K",
            va="center",
            fontsize=AXIS_FS + 2,
        )
    for bar, value in zip(withheld, panel_b.MAE_K_withheld):
        ax_b.text(
            value + 5,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.0f} K",
            va="center",
            fontsize=AXIS_FS + 2,
        )
    ax_b.set_yticks(positions)
    ax_b.set_yticklabels([SPECIES_LATEX[s] for s in panel_b.index], fontsize=AXIS_FS)
    ax_b.set_xlabel("MAE (K)", fontsize=AXIS_FS + 2)
    # Leave clear space on the right so the legend does not sit over the bars.
    ax_b.set_xlim(0, max(panel_b.MAE_K_full.max(), panel_b.MAE_K_withheld.max()) * 1.45)
    ax_b.legend(fontsize=FS, loc="lower right", framealpha=0.9)
    ax_b.set_title("(b)", fontsize=AXIS_FS, loc="left", fontweight="bold")
    _frame(ax_b)
    _ticks(ax_b, "x", labelsize=AXIS_FS)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_distributions(predictions, path):
    """Predicted and DFT binding-energy distributions, one panel per species.

    Font sizes, annotations and tick styling follow the submitted figure.
    """
    present = [s for s in DISPLAY_ORDER if (predictions.species == s).sum() > 0]
    ncols = 3
    nrows = int(np.ceil(len(present) / ncols))
    with plt.rc_context(
        {
            "font.size": FS,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    ):
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 5.0 * nrows))
        flat = axes.flatten()
        for index, species in enumerate(present):
            part = predictions[predictions.species == species]
            actual = kelvin(part.target_kcal.values)
            predicted = kelvin(part.predicted_kcal.values)
            ax = flat[index]
            bins = np.linspace(
                min(actual.min(), predicted.min()) - 100,
                max(actual.max(), predicted.max()) + 100,
                20,
            )
            ax.hist(
                actual,
                bins=bins,
                alpha=0.55,
                color=DFT_COLOUR,
                edgecolor="black",
                lw=0.5,
                label="DFT",
            )
            ax.hist(
                predicted,
                bins=bins,
                alpha=0.55,
                color=ML_COLOUR,
                edgecolor="black",
                lw=0.5,
                label="ML",
            )
            if len(actual) > 3:
                grid = np.linspace(bins[0], bins[-1], 200)
                scale = len(actual) * (bins[1] - bins[0])
                ax.plot(
                    grid, gaussian_kde(actual)(grid) * scale, color=DFT_LINE, lw=2.5
                )
                ax.plot(
                    grid,
                    gaussian_kde(predicted)(grid) * scale,
                    color=ML_LINE,
                    lw=2.5,
                )
            ax.axvline(actual.mean(), color=DFT_LINE, ls="--", lw=2.5)
            ax.axvline(predicted.mean(), color=ML_LINE, ls="--", lw=2.5)

            ax.set_title(
                SPECIES_LATEX[species],
                fontweight="bold",
                fontsize=AXIS_FS,
                color="black",
            )
            ax.set_xlabel("Binding Energy (K)", fontsize=AXIS_FS + 4)
            ax.set_ylabel("Frequency count", fontsize=AXIS_FS + 4)
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(
                axis="both",
                which="major",
                direction="out",
                length=7,
                width=1.1,
                color="black",
                labelsize=AXIS_FS,
                bottom=True,
                left=True,
                top=False,
                right=False,
            )
            ax.tick_params(
                axis="both",
                which="minor",
                direction="out",
                length=3.5,
                width=0.8,
                color="black",
                bottom=True,
                left=True,
                top=False,
                right=False,
            )
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("0.25")
                spine.set_linewidth(1.3)
            # Black text with a colour key, so the numbers stay readable whatever
            # the series colours are. The statistics sit flush with the panel
            # edges, left for DFT and right for ML.
            # sigma is the sample standard deviation (ddof=1), the convention of
            # Table 1, so the panels and the table quote the same numbers.
            ax.add_patch(
                Rectangle(
                    (0.03, 0.905),
                    0.075,
                    0.065,
                    transform=ax.transAxes,
                    facecolor=DFT_COLOUR,
                    edgecolor="black",
                    lw=0.8,
                    zorder=5,
                )
            )
            ax.text(
                0.125,
                0.975,
                "DFT",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=FS + 3,
                color="black",
                fontweight="bold",
                zorder=5,
            )
            ax.text(
                0.03,
                0.885,
                f"$\\mu$={actual.mean():.0f} K\n$\\sigma$={actual.std(ddof=1):.0f} K",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=FS + 3,
                color="black",
                fontweight="bold",
                zorder=5,
            )
            ax.add_patch(
                Rectangle(
                    (0.895, 0.905),
                    0.075,
                    0.065,
                    transform=ax.transAxes,
                    facecolor=ML_COLOUR,
                    edgecolor="black",
                    lw=0.8,
                    zorder=5,
                )
            )
            ax.text(
                0.87,
                0.975,
                "ML",
                transform=ax.transAxes,
                va="top",
                ha="right",
                fontsize=FS + 3,
                color="black",
                fontweight="bold",
                zorder=5,
            )
            ax.text(
                0.97,
                0.885,
                f"$\\mu$={predicted.mean():.0f} K\n$\\sigma$={predicted.std(ddof=1):.0f} K",
                transform=ax.transAxes,
                va="top",
                ha="right",
                fontsize=FS + 3,
                color="black",
                fontweight="bold",
                zorder=5,
            )

        # No legend: each panel is already labelled DFT and ML in the annotations.
        for index in range(len(present), len(flat)):
            flat[index].axis("off")

        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def figure_shap(shap_values_K, scaled_inputs, labels, path):
    """SHAP summary over the geometric inputs, positive meaning a higher binding energy."""
    import shap

    fig, _ = plt.subplots(figsize=(10, 8))
    # The beeswarm spreads overlapping points with a random offset, so the
    # generator is given a fixed seed and the figure is reproducible.
    shap.summary_plot(
        shap_values_K,
        scaled_inputs,
        feature_names=[labels.get(c, c) for c in scaled_inputs.columns],
        max_display=27,
        show=False,
        rng=SEED,
    )
    plt.xlabel("SHAP value (K)")
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def figure_importance(importance, labels, categories, path):
    """Gain importance for every input, on a logarithmic axis."""
    frame = importance.to_frame("importance")
    frame["label"] = [labels.get(c, c) for c in frame.index]
    frame["category"] = [categories.get(c, "Geometric") for c in frame.index]
    colours = [CATEGORY_COLOURS.get(c, "#bdc3c7") for c in frame.category]
    fig, ax = plt.subplots(figsize=(12, 14))
    positions = range(len(frame))
    ax.barh(
        positions,
        frame.importance.values,
        color=colours,
        edgecolor="black",
        lw=0.3,
        height=0.7,
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(frame.label.values, fontsize=12)
    ax.invert_yaxis()
    ax.set_ylim(len(frame) - 0.5, -0.5)
    ax.set_xlabel("Gain importance (log scale)", fontsize=13)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1.0)
    ax.grid(axis="x", alpha=0.3, lw=0.5, color="grey", linestyle="--")
    ax.set_axisbelow(True)
    ax.tick_params(
        axis="x",
        which="major",
        direction="out",
        length=6,
        width=0.7,
        labelsize=12,
        bottom=True,
        top=False,
        color="0.3",
    )
    ax.tick_params(
        axis="y", which="major", direction="out", length=4, width=0.6, color="0.3"
    )
    ax.xaxis.set_minor_locator(
        FixedLocator([v * 10**e for e in range(-4, 1) for v in (2, 3, 5, 7)])
    )
    ax.tick_params(
        axis="x",
        which="minor",
        direction="out",
        length=3,
        width=0.5,
        bottom=True,
        top=False,
        color="0.4",
    )
    ax.tick_params(axis="y", which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
    present = list(dict.fromkeys(frame.category))
    ax.legend(
        handles=[
            Patch(
                facecolor=CATEGORY_COLOURS.get(c, "#bdc3c7"),
                edgecolor="black",
                lw=0.3,
                label=c,
            )
            for c in present
        ],
        fontsize=13,
        loc="lower right",
        framealpha=0.9,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_correlation(table, columns, labels, path):
    """Pearson correlation matrix of the continuous inputs."""
    corr = table[columns].corr()
    display = [labels.get(c, c) for c in columns]
    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=0)
    sns.heatmap(
        corr,
        mask=mask,
        xticklabels=display,
        yticklabels=display,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"label": "Pearson r", "shrink": 0.7},
        ax=ax,
    )
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return corr


def figure_tpd(curves, path):
    """Simulated desorption spectra under two pre-exponential factors.

    ``curves`` maps a panel title to (temperature, DFT rate, ML rate).
    """
    with plt.rc_context(
        {"figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight"}
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for ax, (title, (temperature, dft, ml, dft_peak, ml_peak)) in zip(
            axes, curves.items()
        ):
            ax.plot(
                temperature,
                dft,
                "-",
                color=NON_RADICAL_COLOUR,
                lw=2.5,
                label=f"DFT (T$_{{peak}}$ = {dft_peak:.0f} K)",
            )
            ax.plot(
                temperature,
                ml,
                "-",
                color=RADICAL_COLOUR,
                lw=2.5,
                label=f"ML  (T$_{{peak}}$ = {ml_peak:.0f} K)",
            )
            ax.set_xlabel("Temperature (K)", fontsize=12)
            ax.set_title(title, fontsize=12)
            ax.legend(fontsize=10, framealpha=0.9)
            ax.grid(False)
            # Five subdivisions puts a minor tick every 10 K between the labels.
            ax.xaxis.set_minor_locator(AutoMinorLocator(5))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            # The whitegrid style switches tick marks off, so they are asked for
            # explicitly here.
            ax.tick_params(
                axis="both",
                which="major",
                direction="out",
                length=6,
                width=1.0,
                color="black",
                labelsize=12,
                bottom=True,
                left=True,
                top=False,
                right=False,
            )
            ax.tick_params(
                axis="both",
                which="minor",
                direction="out",
                length=3.5,
                width=0.8,
                color="black",
                bottom=True,
                left=True,
                top=False,
                right=False,
            )
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
        axes[0].set_ylabel("Desorption Rate", fontsize=12)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
